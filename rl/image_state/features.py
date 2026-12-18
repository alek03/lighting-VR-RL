"""Layer-19 YOLOE features, max-pooled to a 4x4 grid: one 12288-vector per sweep image.

Uses the image only (no ground-truth mask). Run from the repo root (GPU 2 here,
so it stays off Namra's GPU):
    CUDA_VISIBLE_DEVICES=2 /opt/Unrealprojects/lighting-VR-RL/.venv/bin/python -m rl.image_state.features

Output rows are in the same order as the sweep's sweep.csv, so row i of the .npy
is the image in row i of the CSV.
"""
import csv
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLOE

OUTPUTS = "/opt/Unrealprojects/lighting-VR-RL/outputs"
CATALOGS = "/opt/Unrealprojects/tufaelz_frozen_npg5522@AD.PSU.EDU/Config"
SWEEPS = [  # (sweep folder, the object catalog its scores were computed with)
    ("sweep_common_2026-11-10", "objectlab_objects.json"),
    ("sweep_fab_2026-11-10", "objectlab_objects2.json"),
]
LAYER = 19        # feature map: 768 channels x 40 x 40
POOL = 4          # max-pool the 40x40 grid down to POOL x POOL (each cell = a 10x10 block)
OUT_DIR = "outputs/image_state/features"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

saved = {}   # the hook writes the feature map here


def to_prompt(name):
    return re.sub(r'(?<!^)(?=[A-Z])', ' ', name).lower()   # "AcousticGuitar" -> "acoustic guitar"


def load_model(catalog):
    # load YOLOE, set the same classes the sweep was scored with, hook LAYER
    model = YOLOE("models/yoloe-26x-seg.pt")
    names = json.load(open(catalog))
    model.set_classes([to_prompt(n) for n in names])

    def save_map(module, inputs, output):
        saved["map"] = output

    model.model.model[LAYER].register_forward_hook(save_map)
    return model

def permute(img, angle, dx, dy):
    # rotate by `angle` degrees, move dx px right / dy px down; the gaps repeat the image's edge pixels
    big = Image.fromarray(np.pad(np.asarray(img), ((80, 80), (80, 80), (0, 0)), mode="edge"))  # 640x640 -> 800x800, edge-copied border
    big = big.rotate(angle, resample=Image.BILINEAR)                                            # corners now come from the border, not grey
    return big.crop((80 - dx, 80 - dy, 80 - dx + 640, 80 - dy + 640))                           # cut a 640x640 window, offset by dx, dy

def image_features(model, img):
    # run the image, grab the feature map, keep the max of each grid cell -> (768 * 4 * 4,) = (12288,)
    model.predict(img, device=DEVICE, verbose=False)
    return pool(saved["map"][0])


def pool(fmap):
    # fmap: (768, 40, 40) feature map
    pooled = F.adaptive_max_pool2d(fmap, POOL)       # (768, 4, 4)
    pooled = pooled.permute(1, 2, 0)                 # (4, 4, 768): one 768-list per grid cell
    return pooled.flatten().float().cpu().numpy()    # (12288,): 16 cells, row by row from the top-left


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for sweep_name, catalog in SWEEPS:
        sweep = f"{OUTPUTS}/{sweep_name}"
        model = load_model(f"{CATALOGS}/{catalog}")
        rows = list(csv.DictReader(open(f"{sweep}/sweep.csv")))

        vectors = []
        for i, row in enumerate(rows):
            vectors.append(image_features(model, Image.open(f"{sweep}/{row['frame']}")))
            if i % 600 == 0:
                print(f"{sweep_name}: {i}/{len(rows)}", flush=True)

        features = np.stack(vectors)    # (rows, 12288)
        out = f"{OUT_DIR}/{sweep_name}_layer{LAYER}_grid{POOL}_max.npy"
        np.save(out, features)
        print(f"saved {out} {features.shape}")


if __name__ == "__main__":
    main()
