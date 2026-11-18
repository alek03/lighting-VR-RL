"""Layer-16 YOLOE features, average-pooled to a 2x2 grid: one 1536-vector per sweep image.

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
LAYER = 16        # feature map: 384 channels x 80 x 80
POOL = 2          # pool the 80x80 grid down to POOL x POOL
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


def image_features(model, image_path):
    # run the image, grab the feature map, average each quarter -> (384 * 2 * 2,) = (1536,)
    model.predict(Image.open(image_path), device=DEVICE, verbose=False)
    fmap = saved["map"][0]                           # (384, 80, 80)
    pooled = F.adaptive_avg_pool2d(fmap, POOL)       # (384, 2, 2)
    pooled = pooled.permute(1, 2, 0)                 # (2, 2, 384): one 384-list per quarter
    return pooled.flatten().float().cpu().numpy()    # (1536,): top-left, top-right, bottom-left, bottom-right


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for sweep_name, catalog in SWEEPS:
        sweep = f"{OUTPUTS}/{sweep_name}"
        model = load_model(f"{CATALOGS}/{catalog}")
        rows = list(csv.DictReader(open(f"{sweep}/sweep.csv")))

        vectors = []
        for i, row in enumerate(rows):
            vectors.append(image_features(model, f"{sweep}/{row['frame']}"))
            if i % 600 == 0:
                print(f"{sweep_name}: {i}/{len(rows)}", flush=True)

        features = np.stack(vectors)    # (rows, 1536)
        out = f"{OUT_DIR}/{sweep_name}_layer{LAYER}_grid{POOL}.npy"
        np.save(out, features)
        print(f"saved {out} {features.shape}")


if __name__ == "__main__":
    main()
