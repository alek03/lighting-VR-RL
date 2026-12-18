import csv
import os
import numpy as np

ELEVATIONS = [5, 25, 45, 65, 85]
AZIMUTHS = list(range(0, 360, 30))


def load_sweep(csv_path, features_path):
    rows = list(csv.DictReader(open(csv_path)))
    feats = np.load(features_path)        # (rows, 1536), same order as the CSV
    names = sorted({row["object"] for row in rows})
    scores = np.full((len(names), len(ELEVATIONS), len(AZIMUTHS)), np.nan, dtype=np.float32)
    features = np.zeros((len(names), len(ELEVATIONS), len(AZIMUTHS), feats.shape[1]), dtype=np.float32)
        
    for i, row in enumerate(rows):
        o = names.index(row["object"])                  # which object   e.g. "Mug" → 66
        e = ELEVATIONS.index(int(row["elevation"]))     # which elevation e.g. 45 → 2
        a = AZIMUTHS.index(int(row["azimuth"]))         # which azimuth   e.g. 90 → 3

        features[o, e, a] = feats[i]

        # score = margin: true object's confidence minus the strongest wrong label's
        gt = float(row["gt_conf"])                    # YOLOE's confidence in the true object
        if row["verdict"] == "correct":               # right name AND box on the object
            rival = float(row["top2_conf"])           #   -> strongest wrong label is 2nd
        else:                                         # wrong name, or box off the object
            rival = float(row["top1_conf"])           #   -> score against the top guess
        scores[o, e, a] = gt - rival

    return names, scores, features


def remove_never_correct(scores, *arrays):
    # keep only objects YOLOE gets right under some, but not all, of the 60 lights
    # (removes objects no lighting can fix, and the few that are always right)
    # scores and every other array are indexed by object first, and are filtered the same way
    n_correct = (scores > 0).sum(axis=(1, 2))      # (objects,)
    keep = (n_correct > 0) & (n_correct < 60)       # (objects,) True/False
    return [scores[keep]] + [a[keep] for a in arrays]


def load_objects(sweep, drop_never_correct):
    # everything the env needs for one sweep, each indexed by object first:
    # [scores, image features, YOLOE's top1-top2 gap, YOLOE's top-1 guess, image file path, object name]
    csv_path = f"/opt/Unrealprojects/lighting-VR-RL/outputs/{sweep}/sweep.csv"
    names, scores, features = load_sweep(csv_path, f"outputs/image_state/features/{sweep}_layer19_grid4_max.npy")
    gap, top1, frames = load_detections(csv_path)
    names = np.array(names)                      # array, so it is filtered and split like the rest
    if drop_never_correct:
        return remove_never_correct(scores, features, gap, top1, frames, names)
    return [scores, features, gap, top1, frames, names]


def load_detections(csv_path):
    # YOLOE's own output at every position, without the true label
    rows = list(csv.DictReader(open(csv_path)))
    names = sorted({row["object"] for row in rows})
    gap = np.zeros((len(names), len(ELEVATIONS), len(AZIMUTHS)), dtype=np.float32)
    top1 = np.empty((len(names), len(ELEVATIONS), len(AZIMUTHS)), dtype=object)
    frames = np.empty((len(names), len(ELEVATIONS), len(AZIMUTHS)), dtype=object)   # image file path at each position

    for row in rows:
        o = names.index(row["object"])
        e = ELEVATIONS.index(int(row["elevation"]))
        a = AZIMUTHS.index(int(row["azimuth"]))
        gap[o, e, a] = float(row["top1_conf"]) - float(row["top2_conf"])   # how decisive YOLOE is
        top1[o, e, a] = row["top1"]                                          # YOLOE's top guess, e.g. "remote control"
        frames[o, e, a] = f"{os.path.dirname(csv_path)}/{row['frame']}"      # e.g. .../frames/Mug/el45_az090.png

    return gap, top1, frames



if __name__ == "__main__":
    sweep = "/opt/Unrealprojects/lighting-VR-RL/outputs/sweep_common_2026-11-10"
    names, scores, features = load_sweep(
        f"{sweep}/sweep.csv",
        "outputs/image_state/features/sweep_common_2026-11-10_layer16_grid2.npy",
    )
    print("objects:", len(names), names[:5])
    print("scores shape:", scores.shape)
    print("features shape:", features.shape)
    print("Mug features at el=45, az=90, first 5:", features[names.index("Mug"), 2, 3, :5])
    print("Mug scores (rows = elevation 5..85, columns = azimuth 0..330):\n", scores[names.index("Mug")].round(2))
    print("any nan left:", np.isnan(scores).any())
    print("score range:", scores.min().round(2), "to", scores.max().round(2))
    print("positions where YOLOE is right (score > 0):", (scores > 0).mean().round(2))

