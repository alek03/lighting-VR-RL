"""Extract pooled YOLOE feature maps for every image in one or more sweeps.

Run from the repository root, for example:
    .venv/bin/python -m vision.features --sweep outputs/sweep_common_2026-11-10

Each output row follows the corresponding sweep.csv row order. No masks or
ground-truth boxes are used.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLOE

from unreal_bridge import CONFIG, object_catalog
from vision.yoloe import prompt

REPO = Path(__file__).resolve().parents[1]


def load_sweep_objects(sweep_path):
    settings_path = sweep_path / 'settings.json'
    if settings_path.is_file():
        settings = json.loads(settings_path.read_text())
        if settings.get('objects'):
            return settings['objects']
        return object_catalog(settings.get('collection', 'common'))
    return object_catalog('common')


def image_features(model, image_path, feature_map, pool, device):
    feature_map.clear()
    with Image.open(image_path) as image:
        model.predict(image.convert('RGB'), device=device, verbose=False)

    fmap = feature_map.get('value')
    if not isinstance(fmap, torch.Tensor) or fmap.ndim != 4:
        shape = tuple(fmap.shape) if isinstance(fmap, torch.Tensor) else type(fmap).__name__
        raise RuntimeError('Expected a 4D tensor from the hooked layer; got %s' % (shape,))

    pooled = F.adaptive_avg_pool2d(fmap, (pool, pool))
    return pooled.permute(0, 2, 3, 1).reshape(fmap.shape[0], -1)[0].float().cpu().numpy()


def extract_sweep(model, hook_data, sweep_path, output_dir, layer, pool, device):
    csv_path = sweep_path / 'sweep.csv'
    if not csv_path.is_file():
        raise FileNotFoundError('Missing sweep CSV: %s' % csv_path)

    objects = load_sweep_objects(sweep_path)
    model.set_classes([prompt(name) for name in objects])
    with csv_path.open(newline='') as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError('Sweep CSV contains no image rows: %s' % csv_path)

    vectors = []
    for index, row in enumerate(rows):
        frame_path = Path(row['frame'])
        if not frame_path.is_absolute():
            frame_path = sweep_path / frame_path
        vectors.append(image_features(model, frame_path, hook_data, pool, device))
        if index % 600 == 0:
            print('%s: %d/%d' % (sweep_path.name, index + 1, len(rows)), flush=True)

    features = np.stack(vectors)
    output_path = output_dir / ('%s_layer%d_grid%d.npy' % (sweep_path.name, layer, pool))
    np.save(output_path, features)
    print('saved %s %s' % (output_path.relative_to(REPO), features.shape), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sweep', action='append', required=True,
                        help='sweep folder containing sweep.csv; repeat for multiple sweeps')
    parser.add_argument('--out', type=Path, default=REPO / 'outputs' / 'image_features',
                        help='feature output folder (default: outputs/image_features)')
    parser.add_argument('--layer', type=int, default=19, help='YOLOE model layer to hook (default: 19)')
    parser.add_argument('--pool', type=int, default=2, help='adaptive pooling grid size (default: 2)')
    parser.add_argument('--device', help='inference device (default: config GPU, or CPU if CUDA is unavailable)')
    args = parser.parse_args()
    if args.layer < 0:
        parser.error('--layer must be nonnegative')
    if args.pool < 1:
        parser.error('--pool must be positive')

    device = args.device or (
        'cuda:%d' % CONFIG['gpu'] if torch.cuda.is_available() else 'cpu'
    )
    model = YOLOE(str(REPO / CONFIG['vision']['model']))
    model.model.eval()

    feature_map = {}

    def save_feature_map(_module, _inputs, output):
        feature_map['value'] = output

    try:
        model.model.model[args.layer].register_forward_hook(save_feature_map)
    except IndexError as error:
        raise ValueError('YOLOE model has no layer %d' % args.layer) from error

    output_dir = args.out if args.out.is_absolute() else REPO / args.out
    output_dir.mkdir(parents=True, exist_ok=True)
    for sweep in args.sweep:
        sweep_path = Path(sweep)
        if not sweep_path.is_absolute():
            sweep_path = REPO / sweep_path
        extract_sweep(
            model, feature_map, sweep_path, output_dir,
            args.layer, args.pool, device
        )


if __name__ == '__main__':
    main()