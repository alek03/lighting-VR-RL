"""Train and evaluate PPO for bounded YOLOE-guided light search."""
import argparse
import csv
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from rl2.light_env import (
    ACTION_NAMES, DEFAULT_EVAL_FEATURES, DEFAULT_EVAL_SWEEP,
    DEFAULT_TRAIN_FEATURES, DEFAULT_TRAIN_SWEEP, LIVE_FEATURE_DIM, LightSearchEnv,
    load_score_table, normalize_score_table, correct_confidence,
)


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "deliverables" / "rl_light_search"


BASE_OBSERVATION_FIELDS = [
    "light_azimuth_sin", "light_azimuth_cos", "light_elevation",
    "top1_conf", "top2_conf", "top3_conf",
    "camera_azimuth_sin", "camera_azimuth_cos", "camera_elevation",
]


class ScalarImageFeatureExtractor(BaseFeaturesExtractor):
    """Encode scalar state and image features in separate branches."""

    def __init__(self, observation_space, image_feature_dim=3072,
                 image_embedding_dim=512, scalar_embedding_dim=32,
                 image_mean=None, image_std=None):
        observation_dim = int(observation_space.shape[0])
        scalar_dim = observation_dim - image_feature_dim
        if scalar_dim != len(BASE_OBSERVATION_FIELDS):
            raise ValueError(
                "expected %d scalar values before image features, got %d"
                % (len(BASE_OBSERVATION_FIELDS), scalar_dim))

        features_dim = scalar_embedding_dim + (image_embedding_dim if image_feature_dim else 0)
        super().__init__(observation_space, features_dim)
        self.image_feature_dim = image_feature_dim
        self.scalar_encoder = nn.Sequential(
            nn.Linear(scalar_dim, scalar_embedding_dim),
            nn.ReLU(),
        )
        if image_feature_dim:
            if image_mean is not None and image_std is not None:
                mean = torch.as_tensor(image_mean, dtype=torch.float32)
                std = torch.as_tensor(image_std, dtype=torch.float32).clamp_min(1e-6)
                if mean.numel() != image_feature_dim or std.numel() != image_feature_dim:
                    raise ValueError("image normalization arrays must match image_feature_dim")
                self.register_buffer("image_mean", mean)
                self.register_buffer("image_std", std)
            else:
                self.register_buffer("image_mean", None)
                self.register_buffer("image_std", None)
            self.image_encoder = nn.Sequential(
                nn.Linear(image_feature_dim, image_embedding_dim),
                nn.ReLU(),
            )

    def forward(self, observations):
        scalar_state = observations[..., :len(BASE_OBSERVATION_FIELDS)]
        scalar_embedding = self.scalar_encoder(scalar_state)
        if not self.image_feature_dim:
            return scalar_embedding
        image_features = observations[..., len(BASE_OBSERVATION_FIELDS):]
        if self.image_mean is not None and self.image_std is not None:
            image_features = (image_features - self.image_mean) / self.image_std
        image_embedding = self.image_encoder(image_features)
        return torch.cat((scalar_embedding, image_embedding), dim=-1)


def image_feature_stats(path, batch_rows=2048):
    """Calculate per-feature mean/std without loading the whole array into RAM."""
    features = np.load(path, mmap_mode="r")
    if features.ndim != 2 or not len(features):
        raise ValueError("image feature array must be nonempty and two-dimensional")
    total = np.zeros(features.shape[1], dtype=np.float64)
    total_squared = np.zeros(features.shape[1], dtype=np.float64)
    for start in range(0, len(features), batch_rows):
        batch = np.asarray(features[start:start + batch_rows], dtype=np.float64)
        total += batch.sum(axis=0)
        total_squared += np.square(batch).sum(axis=0)
    mean = total / len(features)
    variance = np.maximum(total_squared / len(features) - np.square(mean), 1e-12)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


def _sample_evaluation_starts(score_table, episodes, seed):
    by_object = defaultdict(set)
    for object_name, camera_azimuth, camera_elevation, azimuth, elevation in score_table:
        by_object[object_name].add((camera_azimuth, camera_elevation, azimuth, elevation))
    rng = random.Random(seed + 1)
    return [
        (object_name, camera_azimuth, camera_elevation, azimuth, elevation)
        for object_name in sorted(by_object)
        for camera_azimuth, camera_elevation, azimuth, elevation in rng.sample(
            sorted(by_object[object_name]),
            min(episodes, len(by_object[object_name])),
        )
    ]

def _evaluate_search_policy(model, env, starts, seed):
    correct, qualities = [], []
    for episode, (object_name, camera_azimuth, camera_elevation, azimuth, elevation) in enumerate(starts):
        obs, _ = env.reset(seed=seed + episode, options={
            "object_name": object_name,
            "camera_azimuth": camera_azimuth,
            "camera_elevation": camera_elevation,
            "azimuth": azimuth,
            "elevation": elevation,
        })
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
        correct.append(float(info["correct"]))
        qualities.append(float(info["quality"]))
    return {
        "accuracy": float(np.mean(correct)),
        "quality": float(np.mean(qualities)),
    }

class SearchMetricsCallback(BaseCallback):
    """Log detector feedback and completed-episode search success."""

    def __init__(self, eval_env, eval_starts, eval_freq, seed):
        super().__init__()
        if eval_freq < 1:
            raise ValueError("eval_freq must be positive")
        self.eval_env = eval_env
        self.eval_starts = eval_starts
        self.eval_freq = int(eval_freq)
        self.eval_seed = int(seed)
        self.last_eval_timestep = 0
        self.history = []
        self.eval_history = []
        self._episode_metrics = []

    def _on_rollout_start(self):
        self._episode_metrics = []

    def _on_step(self):
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        for done, info, reward in zip(self.locals.get("dones", []), infos, rewards):
            if done:
                metrics = {
                    "search/confidence": float(info["confidence"]),
                    "search/accuracy": float(info["correct"]),
                    "search/reward": float(reward),
                    "search/episode_success": float(info["found_correct"]),
                    "search/best_confidence": float(info["best_confidence"]),
                    "search/optimality_gap": (
                        float(info["global_best_confidence"]) - float(info["confidence"])
                    ),
                }
                for name, value in metrics.items():
                    self.logger.record_mean(name, value)
                self._episode_metrics.append(metrics)
                #### eval metrics changes #####
                if self.num_timesteps - self.last_eval_timestep >= self.eval_freq:
                    eval_metrics = _evaluate_search_policy(
                        self.model, self.eval_env, self.eval_starts, self.eval_seed)
                    self.logger.record("search/eval_accuracy", eval_metrics["accuracy"])
                    self.logger.record("search/eval_quality", eval_metrics["quality"])
                    self.eval_history.append((self.num_timesteps, {
                        "search/eval_accuracy": eval_metrics["accuracy"],
                        "search/eval_quality": eval_metrics["quality"],
                    }))
                    self.last_eval_timestep = self.num_timesteps
        return True

    def _on_rollout_end(self):
        metrics = {}
        if self._episode_metrics:
            for name in self._episode_metrics[0]:
                metrics[name] = float(np.mean([episode[name] for episode in self._episode_metrics]))

        episode_info = self.model.ep_info_buffer
        if episode_info:
            metrics["rollout/ep_rew_mean"] = float(np.mean([episode["r"] for episode in episode_info]))
            metrics["rollout/ep_len_mean"] = float(np.mean([episode["l"] for episode in episode_info]))
        episode_success = self.model.ep_success_buffer
        if episode_success:
            metrics["rollout/success_rate"] = float(np.mean(episode_success))

        if metrics:
            self.history.append((self.num_timesteps, metrics))


def average_run_histories(histories):
    if len(histories) != 5:
        raise ValueError("exactly five run histories are required")
    by_step = [dict(history) for history in histories]
    steps = set(by_step[0])
    if not steps:
        raise ValueError("run histories contain no metric samples")
    if any(set(history) != steps for history in by_step[1:]):
        raise ValueError("run histories do not share the same timesteps")

    averages = {}
    for step in sorted(steps):
        metric_names = set(by_step[0][step])
        if any(set(history[step]) != metric_names for history in by_step[1:]):
            raise ValueError("run histories contain inconsistent metrics at timestep %d" % step)
        averages[step] = {
            name: float(np.mean([history[step][name] for history in by_step]))
            for name in sorted(metric_names)
        }
    return averages


def write_averaged_tensorboard(histories, log_dir, evaluation_histories):
    from torch.utils.tensorboard import SummaryWriter

    averages = average_run_histories(histories)
    evaluation_averages = average_evaluation_histories(evaluation_histories)
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        for step, metrics in averages.items():
            for name, value in metrics.items():
                writer.add_scalar(name, value, global_step=step)
        for step, metrics in evaluation_averages:
            for name, value in metrics.items():
                writer.add_scalar(name, value, global_step=step)
    return averages, evaluation_averages


def average_evaluation_histories(histories):
    if len(histories) != 5:
        raise ValueError("exactly five evaluation histories are required")
    checkpoint_count = min(map(len, histories))
    if checkpoint_count == 0:
        raise ValueError("evaluation histories contain no metric samples")

    averages = []
    for checkpoint in range(checkpoint_count):
        samples = [history[checkpoint] for history in histories]
        metric_names = set(samples[0][1])
        if any(set(metrics) != metric_names for _, metrics in samples[1:]):
            raise ValueError("evaluation histories contain inconsistent metrics")
        step = int(round(np.mean([timestep for timestep, _ in samples])))
        metrics = {
            name: float(np.mean([sample[name] for _, sample in samples]))
            for name in sorted(metric_names)
        }
        averages.append((step, metrics))
    return averages


def write_averaged_test_metrics(run_dirs, output):
    by_object = defaultdict(list)
    fields = None
    for run_dir in run_dirs:
        with (run_dir / "test_metrics.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            for row in reader:
                by_object[row["object_name"]].append(row)

    if not fields or not by_object or any(len(rows) != len(run_dirs) for rows in by_object.values()):
        raise ValueError("five runs must contain matching per-object test metrics")
    mean_fields = [field for field in fields if field != "object_name"]
    path = output / "test_metrics_mean.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["object_name", *mean_fields, "runs"])
        writer.writeheader()
        for object_name in sorted(by_object):
            rows = by_object[object_name]
            writer.writerow({
                "object_name": object_name,
                **{
                    field: round(float(np.mean([float(row[field]) for row in rows])), 4)
                    for field in mean_fields
                },
                "runs": len(rows),
            })
    return path


def write_results(model, env, score_table, output, sweep_dir, eval_episodes, seed):
    score_table = normalize_score_table(score_table)
    by_object = defaultdict(list)
    for name, camera_azimuth, camera_elevation, azimuth, elevation in score_table:
        by_object[name].append((camera_azimuth, camera_elevation, azimuth, elevation))
    rows = []
    examples = []
    test_metric_rows = []
    rng = random.Random(seed + 1)
    for object_name in sorted(by_object):
        positions = sorted(set(by_object[object_name]))
        starts = rng.sample(positions, min(eval_episodes, len(positions)))
        best_seen, final_conf, starts_conf = [], [], []
        start_correct, final_correct, episode_success = [], [], []
        best_start = (*starts[0], 0.0)
        best_result = None
        for episode, (camera_azimuth, camera_elevation, azimuth, elevation) in enumerate(starts):
            obs, info = env.reset(seed=seed + episode, options={
                "object_name": object_name,
                "camera_azimuth": camera_azimuth,
                "camera_elevation": camera_elevation,
                "azimuth": azimuth,
                "elevation": elevation,
            })
            start_conf = info["confidence"]
            episode_best = ((start_conf, camera_azimuth, camera_elevation, azimuth, elevation) if info["correct"] else None)
            start_correct.append(info["correct"])
            starts_conf.append(start_conf)
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(int(action))
                candidate = (info["confidence"], info["camera_azimuth"], info["camera_elevation"], info["azimuth"], info["elevation"])
                if info["correct"] and (episode_best is None or candidate[0] > episode_best[0]):
                    episode_best = candidate
            best_seen.append(episode_best[0] if episode_best else 0.0)
            episode_success.append(episode_best is not None)
            final_correct.append(info["correct"])
            final_conf.append(info["confidence"])
            if episode_best is not None and (best_result is None or episode_best[0] > best_result[0]):
                best_result = episode_best
                best_start = (camera_azimuth, camera_elevation, azimuth, elevation, start_conf)

        valid_positions = [position for position in positions
                           if score_table[(object_name, *position)]["verdict"] == "correct"]
        status = ("correct_detection_found" if best_result else
                  "policy_missed_valid_position" if valid_positions else
                  "no_correct_detection_in_sweep")
        (best_confidence, best_camera_azimuth, best_camera_elevation,
         best_azimuth, best_elevation) = best_result or (0.0, "", "", "", "")
        source = score_table[(object_name, best_camera_azimuth, best_camera_elevation,
                              best_azimuth, best_elevation)] if best_result else {}
        oracle = max((correct_confidence(score_table[(object_name, *position)])
                      for position in valid_positions), default=0.0)
        row = {
            "object": object_name,
            "tag": score_table[(object_name, *positions[0])]["tag"],
            "status": status,
            "sweep_correct_positions": len(valid_positions),
            "sweep_wrong_positions": sum(score_table[(object_name, *position)]["verdict"] == "wrong" for position in positions),
            "sweep_no_detection_positions": sum(score_table[(object_name, *position)]["verdict"] == "none" for position in positions),
            "start_detection_rate": float(np.mean(start_correct)),
            "final_detection_rate": float(np.mean(final_correct)),
            "episode_success_rate": float(np.mean(episode_success)),
            "evaluation_starts": len(starts),
            "mean_start_confidence": round(float(np.mean(starts_conf)), 4),
            "mean_final_confidence": round(float(np.mean(final_conf)), 4),
            "mean_best_seen_confidence": round(float(np.mean(best_seen)), 4),
            "best_policy_confidence": round(float(best_confidence), 4),
            "best_policy_azimuth": best_azimuth,
            "best_policy_elevation": best_elevation,
            "best_policy_camera_azimuth": best_camera_azimuth,
            "best_policy_camera_elevation": best_camera_elevation,
            "light_x_cm": source.get("light_x", ""),
            "light_y_cm": source.get("light_y", ""),
            "light_z_cm": source.get("light_z", ""),
            "best_frame": source.get("frame", ""),
            "best_verdict": source.get("verdict", ""),
            "sweep_oracle_confidence": round(float(oracle), 4),
            "policy_vs_start": round(float(best_confidence - np.mean(starts_conf)), 4),
            "best_evaluation_start_azimuth": best_start[2],
            "best_evaluation_start_elevation": best_start[3],
            "best_evaluation_start_camera_azimuth": best_start[0],
            "best_evaluation_start_camera_elevation": best_start[1],
            "start_frame": score_table[(object_name, *best_start[:4])]["frame"],
        }
        rows.append(row)
        examples.append((row, best_start))
        if object_name in env.global_best_confidence:
            accurate_final_confidences = [
                confidence for confidence, correct in zip(final_conf, final_correct)
                if correct
            ]
            test_metric_rows.append({
                "object_name": object_name,
                "global_best_confidence": round(
                    float(env.global_best_confidence[object_name]), 4),
                "avg_accuracy": round(float(np.mean(final_correct)), 4),
                "avg_confidence": round(float(np.mean(final_conf)), 4),
                "best_seen_final_confidence": round(
                    max(accurate_final_confidences, default=0.0), 4),
            })

    csv_path = output / "policy_results.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics_path = output / "test_metrics.csv"
    metric_fields = [
        "object_name", "global_best_confidence", "avg_accuracy",
        "avg_confidence", "best_seen_final_confidence",
    ]
    with metrics_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerows(test_metric_rows)

    summary = {
        "objects": len(rows),
        "objective": "correct_detection_then_confidence",
        "unsuccessful_episode_penalty": 0.0,
        "objects_with_correct_detection": sum(r["status"] == "correct_detection_found" for r in rows),
        "objects_policy_missed": sum(r["status"] == "policy_missed_valid_position" for r in rows),
        "objects_without_correct_sweep_position": sum(r["status"] == "no_correct_detection_in_sweep" for r in rows),
        "start_detection_rate": float(np.mean([r["start_detection_rate"] for r in rows])),
        "final_detection_rate": float(np.mean([r["final_detection_rate"] for r in rows])),
        "episode_success_rate": float(np.mean([r["episode_success_rate"] for r in rows])),
        "evaluation_episodes_per_object": eval_episodes,
        "mean_start_confidence": round(float(np.mean([r["mean_start_confidence"] for r in rows])), 4),
        "mean_final_confidence": round(float(np.mean([r["mean_final_confidence"] for r in rows])), 4),
        "mean_best_seen_confidence": round(float(np.mean([r["mean_best_seen_confidence"] for r in rows])), 4),
        "mean_sweep_oracle_confidence": round(float(np.mean([r["sweep_oracle_confidence"] for r in rows])), 4),
        "mean_policy_improvement_over_start": round(float(np.mean([r["policy_vs_start"] for r in rows])), 4),
        "action_names": list(ACTION_NAMES),
        "camera_azimuths": list(env.camera_azimuths),
        "camera_elevations": list(env.camera_elevations),
        "light_azimuths": list(env.light_azimuths),
        "light_elevations": list(env.light_elevations),
        "max_steps": env.max_steps,
        "move_penalty": env.move_penalty,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _plot_results(rows, output / "confidence_summary.png")
    _example_contact_sheet(examples, sweep_dir, output / "example_frames.png")
    return summary


def _plot_results(rows, path):
    means = [
        np.mean([row["mean_start_confidence"] for row in rows]),
        np.mean([row["mean_final_confidence"] for row in rows]),
        np.mean([row["mean_best_seen_confidence"] for row in rows]),
        np.mean([row["sweep_oracle_confidence"] for row in rows]),
    ]
    labels = ["Start", "Final", "Best valid visited", "Valid sweep max"]
    colors = ["#77818a", "#3f80a5", "#3b986d", "#d0a13d"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor="#f7f7f3")
    ax.set_facecolor("#f7f7f3")
    bars = ax.bar(labels, means, color=colors, width=0.62)
    ax.set_ylim(0, max(0.1, max(means) * 1.2))
    ax.set_ylabel("Correct-detection confidence (failures = 0)")
    ax.set_title("Bounded RL camera/light search across %d objects" % len(rows), loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01,
                "%.3f" % value, ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _example_contact_sheet(examples, sweep_dir, path):
    preferred = {"Mug", "Apple", "Chair", "Phone", "Sunglasses", "Teapot"}
    selected = [item for item in examples if item[0]["object"] in preferred]
    if not selected:
        selected = examples[:6]
    tile_w, tile_h = 256, 286
    sheet = Image.new("RGB", (tile_w * 2, tile_h * len(selected)), "#f7f7f3")
    draw = ImageDraw.Draw(sheet)
    for index, (row, start) in enumerate(selected):
        object_name = row["object"]
        if row["status"] != "correct_detection_found":
            draw.text((8, index * tile_h + 6), object_name + ": " + row["status"], fill="#20262b")
            continue
        frames = (
            ("Start %.3f (cam %d°/%d°, light %d°/%d°)"
             % (start[4], start[0], start[1], start[2], start[3]), row["start_frame"]),
            ("Best %.3f (cam %d°/%d°, light %d°/%d°)"
             % (row["best_policy_confidence"], row["best_policy_camera_azimuth"],
                row["best_policy_camera_elevation"], row["best_policy_azimuth"],
                row["best_policy_elevation"]), row["best_frame"]),
        )
        y = index * tile_h
        draw.text((8, y + 6), object_name, fill="#20262b")
        for column, (caption, frame) in enumerate(frames):
            source = sweep_dir / frame
            if not source.is_file():
                continue
            with Image.open(source) as image:
                image = image.convert("RGB")
                image.thumbnail((tile_w - 16, tile_h - 38))
                x = column * tile_w + (tile_w - image.width) // 2
                sheet.paste(image, (x, y + 26))
            draw.text((column * tile_w + 8, y + tile_h - 16), caption, fill="#343c41")
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_csv_path", type=Path, default=DEFAULT_TRAIN_SWEEP, help="vision.sweep score output (sweep.csv) for training")
    parser.add_argument("--eval_csv_path", type=Path, default=DEFAULT_EVAL_SWEEP, help="vision.sweep score output (sweep.csv) for eval")
    parser.add_argument("--train_features_path", type=Path, default=DEFAULT_TRAIN_FEATURES,
                        help="precomputed layer-19 features aligned with the training sweep CSV")
    parser.add_argument("--eval_features_path", type=Path, default=DEFAULT_EVAL_FEATURES,
                        help="precomputed layer-19 features aligned with the evaluation sweep CSV")
    parser.add_argument("--image-embedding-dim", type=int, default=512,
                        help="image branch width before it is combined with scalar state")
    parser.add_argument("--out", type=Path, default=REPO / "deliverables" / "rl_correct_detection", help="model and result folder")
    parser.add_argument("--timesteps", type=int, default=300000)
    parser.add_argument("--eval-episodes", type=int, default=8, help="starting positions per object")
    parser.add_argument("--max_steps", type=int, default=40)
    parser.add_argument("--move-penalty", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--live", action="store_true",
                        help="measure every training/evaluation step in Unreal with YOLOE")
    parser.add_argument("--tensorboard-log", type=Path, help="default: <out>/tensorboard")
    parser.add_argument("--tb-log-name", default="live_version",
                        help="TensorBoard run-name prefix")
    parser.add_argument("--eval-freq", type=int, default=5000, help="training timesteps between fixed-sweep TensorBoard evaluations")
    parser.add_argument("--average-5-runs", action="store_true", help="train five seeded policies and log mean training metrics separately")
    parser.add_argument("--quality_multiplier", type=float, default=1.0)
    parser.add_argument("--acc_multiplier", type=float, default = 0.0)
    args = parser.parse_args()
    if args.timesteps < 1 or args.eval_episodes < 1 or args.image_embedding_dim < 1:
        parser.error("timesteps, eval-episodes, and image-embedding-dim must be positive")
    args.out.mkdir(parents=True, exist_ok=True)

    ## SETUP: Training and evaluation score tables
    train_settings = json.loads((args.train_csv_path.parent / "settings.json").read_text())
    train_collection = train_settings.get("collection", "common")
    train_score_table = load_score_table(args.train_csv_path)
    train_features_path = args.train_features_path

    eval_settings = json.loads((args.eval_csv_path.parent / "settings.json").read_text())
    eval_collection = eval_settings.get("collection", "new")
    eval_score_table = load_score_table(args.eval_csv_path)
    eval_features_path = args.eval_features_path
    observation_fields = list(BASE_OBSERVATION_FIELDS)
    image_feature_dim = 0
    image_mean = image_std = None
    if args.live:
        image_feature_dim = LIVE_FEATURE_DIM
    elif eval_features_path is not None:
        train_features = np.load(train_features_path, mmap_mode="r")
        eval_features = np.load(eval_features_path, mmap_mode="r")
        if train_features.ndim != 2 or eval_features.ndim != 2:
            parser.error("training and evaluation features must be 2D arrays")
        if train_features.shape[1] != eval_features.shape[1]:
            parser.error("training and evaluation feature widths must match")
        image_feature_dim = train_features.shape[1]
        image_mean, image_std = image_feature_stats(train_features_path)
    evaluation_seed = args.seed
    eval_env = LightSearchEnv(score_table=eval_score_table, sweep_csv=args.eval_csv_path, max_steps=args.max_steps,
                              move_penalty=args.move_penalty, seed=args.seed + 1, live=args.live, collection=eval_collection,
                              acc_multiplier=args.acc_multiplier, quality_multiplier=args.quality_multiplier,
                              image_features_path=None if args.live else eval_features_path)
    tensorboard_root = args.tensorboard_log or args.out / "tensorboard"
    run_count = 5 if args.average_5_runs else 1
    run_histories = []
    eval_histories = []
    run_dirs = []
    run_summaries = []

    #### eval metrics change #####
    eval_starts = _sample_evaluation_starts(eval_score_table, args.eval_episodes, evaluation_seed)
    
    for run_index in range(run_count):
        run_seed = args.seed + run_index
        run_out = (args.out / "runs" / ("seed_%d" % run_seed)
                   if args.average_5_runs else args.out)
        run_out.mkdir(parents=True, exist_ok=True)
        run_dirs.append(run_out)

        train_env = DummyVecEnv([lambda: Monitor(LightSearchEnv(
            score_table=train_score_table, sweep_csv=args.train_csv_path, max_steps=args.max_steps,
            move_penalty=args.move_penalty, seed=run_seed, live=args.live, collection=train_collection,
            acc_multiplier=args.acc_multiplier, quality_multiplier=args.quality_multiplier,
            image_features_path=None if args.live else train_features_path))])
        metrics_eval_env = LightSearchEnv(
            score_table=eval_score_table, sweep_csv=args.eval_csv_path,
            max_steps=args.max_steps, move_penalty=args.move_penalty,
            seed=evaluation_seed + 1, live=args.live, collection=eval_collection,
            image_features_path=None if args.live else eval_features_path)

        model = PPO(
            "MlpPolicy", train_env, learning_rate=3e-4, n_steps=1024,
            batch_size=256, gamma=0.96, gae_lambda=0.92,
            ent_coef=0.025, verbose=1, seed=run_seed, device="cpu",
            policy_kwargs={
                "net_arch": [128, 128],
                "features_extractor_class": ScalarImageFeatureExtractor,
                "features_extractor_kwargs": {
                    "image_feature_dim": image_feature_dim,
                    "image_embedding_dim": args.image_embedding_dim,
                    "image_mean": image_mean,
                    "image_std": image_std,
                },
            },
            tensorboard_log=str(tensorboard_root),
        )
        tb_log_name = ("%s_seed_%d" % (args.tb_log_name, run_seed)
                   if args.average_5_runs else args.tb_log_name)
        search_callback = SearchMetricsCallback(metrics_eval_env, eval_starts, args.eval_freq, evaluation_seed + 2)
        model.learn(total_timesteps=args.timesteps, progress_bar=False,
                    callback=search_callback, tb_log_name=tb_log_name)

        model_path = run_out / "ppo_new_reward_delta"
        model.save(model_path)
        metrics_eval_env.close()
        summary = write_results(
            model, eval_env, eval_score_table, run_out, args.eval_csv_path.parent,
            args.eval_episodes, args.seed)
        summary.update({"algorithm": "PPO", "timesteps": args.timesteps,
                        "seed": run_seed, "model": model_path.with_suffix(".zip").name,
                        "source_sweep": str(args.eval_csv_path.resolve()),
                        "collection": eval_collection,
                        "observation_fields": observation_fields,
                        "image_feature_dim": image_feature_dim,
                        "detector": "vision.yoloe.Detector",
                        "backend": "live" if args.live else "cached_vision_sweep",
                        "tensorboard_log": str(tensorboard_root.resolve())})
        (run_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        train_env.close()
        run_history = dict(search_callback.history)
        run_histories.append(sorted(run_history.items()))
        eval_histories.append(search_callback.eval_history)
        run_summaries.append(summary)

    eval_env.close()
    if args.average_5_runs:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        mean_log_dir = tensorboard_root / (args.tb_log_name + "_mean_5_runs_" + timestamp)
        averaged_metrics, averaged_eval_metrics = write_averaged_tensorboard(
            run_histories, mean_log_dir, eval_histories)
        mean_test_metrics = write_averaged_test_metrics(run_dirs, args.out)
        print(json.dumps({
            "runs": run_count,
            "seeds": [summary["seed"] for summary in run_summaries],
            "averaged_metric_checkpoints": len(averaged_metrics),
            "averaged_eval_checkpoints": len(averaged_eval_metrics),
            "mean_tensorboard_log": str(mean_log_dir.resolve()),
            "mean_test_metrics": str(mean_test_metrics.resolve()),
            "run_summaries": [
                str((args.out / "runs" / ("seed_%d" % summary["seed"]) / "summary.json").resolve())
                for summary in run_summaries
            ],
        }, indent=2))
    else:
        print(json.dumps(run_summaries[0], indent=2))


if __name__ == "__main__":
    main()