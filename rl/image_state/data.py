import csv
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

