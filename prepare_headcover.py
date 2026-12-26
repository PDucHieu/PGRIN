import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from dataloader.head_masks import generate_head_mask, style_of


def prepare(images, eyeglasses, split_dir, output, mask_dir):
    images, eyeglasses = Path(images).resolve(), Path(eyeglasses).resolve()
    split_dir, output = Path(split_dir), Path(output)
    mask_dir = Path(mask_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    splits = {s: np.load(split_dir / f'{s}_names.npy', allow_pickle=False).tolist()
              for s in ('train', 'val', 'test')}
    names = [name for rows in splits.values() for name in rows]
    if len(names) != len(set(names)):
        raise ValueError('Image names overlap across splits')

    def build(name):
        with Image.open(eyeglasses / name) as eye_mask:
            mask = generate_head_mask(name, eye_mask)
        mask.save(mask_dir / name)
        pixels = np.asarray(mask)
        coverage = float((pixels > 0).mean())
        if not 0 < coverage < 0.85:
            raise ValueError(f'Invalid coverage {coverage:.3f}: {name}')
        return coverage, style_of(name), hashlib.sha256(pixels.tobytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(build, names))

    coverage, styles, digests = zip(*results)
    for split, rows in splits.items():
        with (output / f'{split}_headcover.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=['image_id', 'image_path', 'mask_path', 'mask_type'])
            writer.writeheader()
            for name in rows:
                writer.writerow({'image_id': name, 'image_path': str(images / name),
                                 'mask_path': str(mask_dir / name), 'mask_type': 'headcover'})
    report = {'pairs': len(names),
              'splits': {s: len(rows) for s, rows in splits.items()},
              'styles': dict(Counter(styles)),
              'coverage_quantiles': np.quantile(coverage, [0, .25, .5, .75, 1]).tolist(),
              'mask_digest': hashlib.sha256(''.join(digests).encode()).hexdigest()}
    (output / 'headcover_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('--images', '--eyeglasses', '--splits', '--output', '--masks'):
        parser.add_argument(arg, required=True)
    args = parser.parse_args()
    prepare(args.images, args.eyeglasses, args.splits, args.output, args.masks)
