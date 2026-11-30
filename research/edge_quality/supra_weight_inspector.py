"""Build the offline coordinate inspector from the original and edited Supra2 checkpoints."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from research.supra.assets import MODEL_DIR, ROOT
from .common import sha256


def summarize(delta):
    peak = np.unravel_index(np.abs(delta).argmax(), delta.shape)
    return dict(changed=int(np.count_nonzero(delta)), up=int((delta > 0).sum()),
                down=int((delta < 0).sum()), peak=list(map(int, peak)), max=float(abs(delta[peak])))


def thumbnail(magnitude, limit):
    fraction = (magnitude / limit).clip(0, 1)[..., None]
    colors = np.array([248, 245, 231]) * (1 - fraction) + np.array([129, 54, 12]) * fraction
    buffer = io.BytesIO()
    Image.fromarray(np.rint(colors).astype(np.uint8)).save(buffer, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def build(original, edited, output):
    paths = (original, edited)
    if output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Choose an HTML output separate from the checkpoints")
    base, new = [torch.load(p, weights_only=True, mmap=True, map_location='cpu')['model'] for p in paths]
    names = [f'blocks.{i}.cross_attn.kv.weight' for i in range(14)]
    if base.keys() != new.keys() or len(base) != 237 or sum(t.numel() for t in base.values()) != 104094736:
        raise ValueError("Expected the matched Supra2 DiT checkpoint layouts")
    inventory = []
    for name, weight in base.items():
        target = new[name]
        if weight.shape != target.shape or weight.dtype != target.dtype:
            raise ValueError(f"Incompatible tensor {name}")
        changes = int((weight != target).sum())
        if bool(changes) != (name in names):
            raise ValueError(f"Unexpected tensor change pattern for the Supra2 lettering edit: {name}")
        inventory.append(dict(name=name, shape=list(weight.shape), size=weight.numel(), stored=changes))

    scopes = ('runtime', 'stored')
    deltas = {scope: [] for scope in scopes}
    blocks = []
    for i, name in enumerate(names):
        key, value = base[name].chunk(2)
        target_key, target = new[name].chunk(2)
        if (value.shape != (576, 576) or value.dtype != torch.float32 or
                not torch.equal(key, target_key) or not torch.equal(target, target.bfloat16().float())):
            raise ValueError(f"Expected preserved keys and bf16-representable edited values in {name}")
        row = {'block': i}
        for scope, before in zip(scopes, (value.bfloat16().float(), value)):
            delta = (target.double() - before.double()).numpy()
            row[scope] = summarize(delta)
            deltas[scope].append(delta.astype(np.float32))
        blocks.append(row)

    summary = dict(blocks=blocks, inventory=inventory, base=sha256(original), edited=sha256(edited))
    for scope in scopes:
        magnitude = np.abs(np.stack(deltas.pop(scope)))
        tiles = magnitude.reshape(14, 48, 12, 48, 12).mean(axis=(2, 4))
        cap = float(np.quantile(tiles.astype(np.float64), .99))
        if cap == 0:
            raise ValueError("Expected a nonzero overview color scale for this edit")
        summary[scope] = dict(tileCap=cap, limit=float(np.quantile(magnitude.astype(np.float64), .99)))
        for row, tile in zip(blocks, tiles):
            row[scope]['thumb'] = thumbnail(tile, cap)

    template = Path(__file__).with_suffix('.html.in').read_text()
    start, end = template.split('@@DATA@@')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w') as html:
        html.write(start)
        for i, name in enumerate(names):
            values = new[name][576:].bfloat16().view(torch.uint16).numpy()
            payload = base[name].numpy().astype('<f4').tobytes() + values.astype('<u2').tobytes()
            html.write(f'<script type="application/octet-stream" id="b{i}">')
            html.write(base64.b64encode(payload).decode('ascii'))
            html.write('</script>\n')
        html.write(end.replace('@@SUMMARY@@', json.dumps(summary, separators=(',', ':'))))


if __name__ == '__main__':
    local = ROOT / 'artifacts/supra/null-edit'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=MODEL_DIR / 'supra/model_final_ema.pt')
    parser.add_argument('--edited', type=Path, default=local / 'supra2-null-edit.pt')
    parser.add_argument('--output', type=Path, default=local / 'weight-inspector.html')
    args = parser.parse_args()
    torch.set_num_threads(4)
    build(args.original, args.edited, args.output)
