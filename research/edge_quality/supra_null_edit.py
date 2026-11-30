"""Compile a lettering-negative CFG branch into Supra2's cross-attention value rows."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random

from diffusers import AutoencoderTiny
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file
import torch

from research.supra.assets import MODEL_DIR
from research.supra.pipeline import Pipeline
from .common import prompts, save_json, sha256

OUTPUT = Path("artifacts/supra/null-edit")
NEGATIVES = [
    "A poster dominated by big printed letters, a headline and lines of small text.",
    "A printed page covered with words, captions, a title and rows of lettering.",
    "A graphic with a large text overlay, a logo, a watermark and a printed slogan.",
]
STEPS = 25
CFG = 3


def layers(pipe):
    return [block.cross_attn for block in pipe.model.blocks]


def fit(pipe, output):
    rows = prompts("development")
    teacher = [pipe.encode(prompt, 1) for prompt in NEGATIVES]
    features = []
    sums = [torch.zeros_like(layer.proj.bias, dtype=torch.float) for layer in layers(pipe)]
    calls = 0
    for index, row in enumerate(rows):
        context, mask = pipe.encode(row["prompt"], CFG)
        with pipe.autocast():
            features.append(pipe.model.ctx_proj(context[:1])[0, mask[0].bool()].float())
        # Average the negative branch's attended values over real noise trajectories.
        def record(layer_id):
            def hook(module, args):
                sums[layer_id].add_(args[0][1].float().mean(0))
            return hook
        negative, neg_mask = teacher[index % len(teacher)]
        with ExitStack() as stack:
            for i, layer in enumerate(layers(pipe)):
                stack.callback(layer.proj.register_forward_pre_hook(record(i)).remove)
            pipe.sample(torch.cat([context[:1], negative]), torch.cat([mask[:1], neg_mask]),
                        STEPS, 100 + index, CFG)
        calls += STEPS

    if mask[1].sum().item() != 1:
        raise ValueError("The unconditional branch requires exactly one valid token")
    with pipe.autocast():
        null = pipe.model.ctx_proj(context[1, mask[1].bool()])[0]
    # Minimum regularized change on ordinary tokens, subject to key @ null == 1.
    x = torch.cat(features)
    cov = x.T @ x / len(x)
    cov.diagonal().add_(0.01 * cov.diagonal().mean())
    key = torch.linalg.solve(cov, null.float())
    key /= torch.dot(null.float(), key)
    patch = {"key": key.cpu()}
    for i, layer in enumerate(layers(pipe)):
        with pipe.autocast():
            value = layer.kv(null).chunk(2)[1].float()
        patch[f"delta_{i}"] = (sums[i] / calls - value).cpu()
    save_file(patch, str(output / "factors.safetensors"))
    save_json(output / "fit.json", dict(negative_prompts=NEGATIVES, calibration=rows,
              calibration_seeds=list(range(100, 100 + len(rows))), steps=STEPS, guidance=CFG,
              null_gain=key.dot(null.float()).item(), calibration_token_gain_rms=(x @ key).square().mean().sqrt().item(),
              base_sha256=sha256(MODEL_DIR / "supra/model_final_ema.pt")))


def apply_edit(pipe, originals, patch, strength):
    for i, (layer, original) in enumerate(zip(layers(pipe), originals)):
        value = layer.kv.weight.chunk(2)[1]
        update = torch.outer(patch[f"delta_{i}"], patch["key"])
        value.copy_(original.float() + strength * update)


def render(pipe, tiny, prompt, seed, negative=False):
    c, m = pipe.encode(prompt, CFG)
    if negative:
        c[1:], m[1:] = pipe.encode(NEGATIVES[0], 1)
    latent = pipe.sample(c, m, STEPS, seed, CFG)
    with pipe.autocast():
        decoded = tiny.decode(latent.bfloat16()).sample
    if not decoded.isfinite().all():
        raise ValueError("non-finite decoded image")
    pixels = ((decoded[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def export_and_reload(pipe, out, original, patch, strength):
    source = MODEL_DIR / "supra/model_final_ema.pt"
    if sha256(source) != json.loads((out / "fit.json").read_text())["base_sha256"]:
        raise ValueError("Base checkpoint differs from calibration")
    ckpt = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    apply_edit(pipe, original, patch, strength)
    for i, layer in enumerate(layers(pipe)):
        name = f"blocks.{i}.cross_attn.kv.weight"
        weights = ckpt["model"][name].clone()
        weights.chunk(2)[1].copy_(layer.kv.weight.chunk(2)[1].cpu())
        ckpt["model"][name] = weights
    dest = out / "supra2-null-edit.pt"
    torch.save(ckpt, dest)
    del ckpt
    loaded = torch.load(dest, weights_only=True, mmap=True, map_location="cpu")
    pipe.model.load_state_dict(loaded["model"], strict=True)
    del loaded


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--evaluate", type=float, help="Evaluate a locked strength on held-out cases")
    sets = parser.add_mutually_exclusive_group()
    sets.add_argument("--headlines", type=Path, help="Archived prompts.json for headline stress test")
    sets.add_argument("--challenge", action="store_true", help="Run the separate transfer and intentional-text cases")
    parser.add_argument("--export", action="store_true", help="Write a standard edited checkpoint")
    args = parser.parse_args()
    if (args.export or args.headlines or args.challenge) and args.evaluate is None:
        parser.error("Evaluation options require --evaluate")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline("bf16")
    tiny = AutoencoderTiny.from_pretrained(MODEL_DIR / "tiny", local_files_only=True,
                                           torch_dtype=torch.bfloat16).to("cuda").eval()
    original = [layer.kv.weight.chunk(2)[1].clone() for layer in layers(pipe)]
    if args.evaluate is None:
        fit(pipe, out)
        split, strengths, seeds = "development", [0, 0.5, 1, "negative"], [0]
    else:
        split, strengths, seeds = "evaluation", [0, args.evaluate], [17, 83]
    patch = load_file(str(out / "factors.safetensors"), device="cuda")
    rows = prompts(split)
    if args.headlines:
        split = "headlines"
        rows = [dict(id=f"news-{row['feed_index']:02d}", split=split,
                     prompt=row["headline"] + ". oil painting")
                for row in json.loads(args.headlines.read_text())]
    if args.challenge:
        split = "challenge"
        rows = json.loads(Path(__file__).with_name("supra_null_challenge.json").read_text())
        seeds = [31, 67]
    if args.export:
        export_and_reload(pipe, out, original, patch, args.evaluate)
        check = render(pipe, tiny, rows[0]["prompt"], seeds[0])
    records = []
    for strength in strengths:
        apply_edit(pipe, original, patch, 0 if strength == "negative" else strength)
        for row in rows:
            for seed in seeds:
                target = out / f"{row['id']}-{seed}-{strength}.png"
                render(pipe, tiny, row["prompt"], seed, strength == "negative").save(target)
                records.append(dict(row, seed=seed, variant=str(strength), image=str(target)))
    if args.export:
        edited = next(r for r in records if r["variant"] == str(args.evaluate))
        with Image.open(edited["image"]) as saved:
            assert check.tobytes() == saved.tobytes(), "Export round trip failed"
    apply_edit(pipe, original, patch, 0)
    restored = render(pipe, tiny, rows[0]["prompt"], seeds[0])
    with Image.open(records[0]["image"]) as baseline:
        assert restored.tobytes() == baseline.tobytes(), "Restore failed"
    save_json(out / f"{split}-records.json", records)
    rng = random.Random(148)
    for seed in seeds:
        sheet = Image.new("RGB", (256 * len(strengths), 282 * len(rows)), "white")
        draw = ImageDraw.Draw(sheet)
        key = []
        for i, row in enumerate(rows):
            cases = [r for r in records if r["seed"] == seed and r["id"] == row["id"]]
            rng.shuffle(cases)
            for j, case in enumerate(cases):
                label = f"{row['id']} {chr(65 + j)}"
                draw.text((256*j+5, 282*i+4), label, fill="black")
                with Image.open(case["image"]) as pic:
                    sheet.paste(pic, (256*j, 282*i+22))
                key.append([label, case["variant"]])
        sheet.save(out / f"{split}-{seed}.jpg", quality=93)
        save_json(out / f"{split}-{seed}-key.json", key)


if __name__ == "__main__":
    main()
