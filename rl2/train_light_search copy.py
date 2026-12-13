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
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.light_env import (
    ACTION_NAMES, DEFAULT_EVAL_SWEEP, DEFAULT_TRAIN_SWEEP, LightSearchEnv,
    load_score_table, normalize_score_table, correct_confidence,
)


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "deliverables" / "rl_light_search"


OBSERVATION_FIELDS = [
    "light_azimuth_sin", "light_azimuth_cos", "light_elevation", "quality",
    "camera_azimuth_sin", "camera_azimuth_cos", "camera_elevation",
]


class SearchMetricsCallback(BaseCallback):
    """Log detector feedback and completed-episode search success."""

    def __init__(self):
        super().__init__()
        self.history = []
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


def write_averaged_tensorboard(histories, log_dir):
    from torch.utils.tensorboard import SummaryWriter

    averages = average_run_histories(histories)
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        for step, metrics in averages.items():
            for name, value in metrics.items():
                writer.add_scalar(name, value, global_step=step)
    return averages


def write_results(model, env, score_table, output, sweep_dir, eval_episodes, seed,
                  test_log_interval=10, test_metric_history=None):
    score_table = normalize_score_table(score_table)
    by_object = defaultdict(list)
    for name, camera_azimuth, camera_elevation, azimuth, elevation in score_table:
        by_object[name].append((camera_azimuth, camera_elevation, azimuth, elevation))
    total_test_episodes = sum(
        min(eval_episodes, len(set(positions)))
        for positions in by_object.values()
    )
    rows = []
    examples = []
    eval_accuracy = []
    eval_episode_rewards = []
    eval_confidence = []
    rng = random.Random(seed + 1)
    test_episode_index = 0
    for object_name in sorted(by_object):
        positions = sorted(set(by_object[object_name]))
        starts = rng.sample(positions, min(eval_episodes, len(positions)))
        best_seen, final_conf, starts_conf, episode_rewards = [], [], [], []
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
            episode_reward = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                episode_reward += reward
                candidate = (info["confidence"], info["camera_azimuth"], info["camera_elevation"],
                             info["azimuth"], info["elevation"])
                if info["correct"] and (episode_best is None or candidate[0] > episode_best[0]):
                    episode_best = candidate
            best_seen.append(episode_best[0] if episode_best else 0.0)
            episode_success.append(episode_best is not None)
            final_correct.append(info["correct"])
            final_conf.append(info["confidence"])
            episode_rewards.append(episode_reward)
            eval_accuracy.append(info["correct"])
            eval_episode_rewards.append(episode_reward)
            eval_confidence.append(info["confidence"])
            test_episode_index += 1
            test_metrics = {
                "eval/accuracy": float(info["correct"]),
                "eval/confidence": float(info["confidence"]),
            }
            if (test_episode_index % test_log_interval == 0
                    or test_episode_index == total_test_episodes):
                test_metrics["eval/ep_rew_mean"] = float(np.mean(eval_episode_rewards))
            for name, value in test_metrics.items():
                model.logger.record(name, value)
            test_step = model.num_timesteps + test_episode_index
            model.logger.dump(test_step)
            if test_metric_history is not None:
                test_metric_history.append((test_step, test_metrics))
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
            "sweep_wrong_positions": sum(
                score_table[(object_name, *position)]["verdict"] == "wrong" for position in positions),
            "sweep_no_detection_positions": sum(
                score_table[(object_name, *position)]["verdict"] == "none" for position in positions),
            "start_detection_rate": float(np.mean(start_correct)),
            "final_detection_rate": float(np.mean(final_correct)),
            "episode_success_rate": float(np.mean(episode_success)),
            "evaluation_starts": len(starts),
            "mean_episode_reward": round(float(np.mean(episode_rewards)), 4),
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

    csv_path = output / "policy_results.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "objects": len(rows),
        "objective": "correct_detection_then_confidence",
        "unsuccessful_episode_penalty": 0.0,
        "objects_with_correct_detection": sum(r["status"] == "correct_detection_found" for r in rows),
        "objects_policy_missed": sum(r["status"] == "policy_missed_valid_position" for r in rows),
        "objects_without_correct_sweep_position": sum(r["status"] == "no_correct_detection_in_sweep" for r in rows),
        "start_detection_rate": float(np.mean([r["start_detection_rate"] for r in rows])),
        "final_detection_rate": float(np.mean([r["final_detection_rate"] for r in rows])),
        "eval_accuracy": float(np.mean(eval_accuracy)),
        "eval_ep_rew_mean": round(float(np.mean(eval_episode_rewards)), 4),
        "eval_confidence": round(float(np.mean(eval_confidence)), 4),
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
    parser.add_argument("--out", type=Path, default=REPO / "deliverables" / "rl_correct_detection", help="model and result folder")
    parser.add_argument("--timesteps", type=int, default=300000)
    parser.add_argument("--eval-episodes", type=int, default=8, help="starting positions per object")
    parser.add_argument("--test-log-interval", type=int, default=5, help="test episodes between logging the running eval/ep_rew_mean")
    parser.add_argument("--max_steps", type=int, default=40)
    parser.add_argument("--move-penalty", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--live", action="store_true",
                        help="measure every training/evaluation step in Unreal with YOLOE")
    parser.add_argument("--tensorboard-log", type=Path, help="default: <out>/tensorboard")
    parser.add_argument("--average-5-runs", action="store_true",
                        help="train five seeded policies and log mean training/evaluation metrics separately")
    parser.add_argument("--quality_multiplier", type=float, default=1.0)
    parser.add_argument("--acc_multiplier", type=float, default = 0.0)
    args = parser.parse_args()
    if args.timesteps < 1 or args.eval_episodes < 1 or args.test_log_interval < 1:
        parser.error("timesteps, eval-episodes, and test-log-interval must be positive")
    args.out.mkdir(parents=True, exist_ok=True)

    ## SETUP: Training and evaluation score tables
    train_settings = json.loads((args.train_csv_path.parent / "settings.json").read_text())
    train_collection = train_settings.get("collection", "common")
    train_score_table = load_score_table(args.train_csv_path)
    eval_settings = json.loads((args.eval_csv_path.parent / "settings.json").read_text())
    eval_collection = eval_settings.get("collection", "new")
    eval_score_table = load_score_table(args.eval_csv_path)
    eval_env = LightSearchEnv(score_table=eval_score_table, sweep_csv=args.eval_csv_path, max_steps=args.max_steps,
                              move_penalty=args.move_penalty, seed=args.seed + 1, live=args.live, collection=eval_collection, acc_multiplier=args.acc_multiplier, quality_multiplier=args.quality_multiplier)
    tensorboard_root = args.tensorboard_log or args.out / "tensorboard"
    run_count = 5 if args.average_5_runs else 1
    run_histories = []
    run_summaries = []

    for run_index in range(run_count):
        run_seed = args.seed + run_index
        run_out = (args.out / "runs" / ("seed_%d" % run_seed)
                   if args.average_5_runs else args.out)
        run_out.mkdir(parents=True, exist_ok=True)
        train_env = DummyVecEnv([lambda: Monitor(LightSearchEnv(
            score_table=train_score_table, sweep_csv=args.train_csv_path, max_steps=args.max_steps,
            move_penalty=args.move_penalty, seed=run_seed, live=args.live, collection=train_collection, acc_multiplier=args.acc_multiplier, quality_multiplier=args.quality_multiplier))])

        model = PPO(
            "MlpPolicy", train_env, learning_rate=3e-4, n_steps=1024,
            batch_size=256, gamma=0.96, gae_lambda=0.92,
            ent_coef=0.025, verbose=1, seed=run_seed, device=args.device,
            policy_kwargs={"net_arch": [128, 128]},
            tensorboard_log=str(tensorboard_root),
        )
        tb_log_name = ("PPO_light_search_seed_%d" % run_seed
                       if args.average_5_runs else "PPO_light_search")
        search_callback = SearchMetricsCallback()
        model.learn(total_timesteps=args.timesteps, progress_bar=False,
                    callback=search_callback, tb_log_name=tb_log_name)

        model_path = run_out / "ppo_new_reward_delta"
        model.save(model_path)
        test_metric_history = []
        summary = write_results(
            model, eval_env, eval_score_table, run_out, args.eval_csv_path.parent,
            args.eval_episodes, args.seed, args.test_log_interval, test_metric_history)
        summary.update({"algorithm": "PPO", "timesteps": args.timesteps,
                        "seed": run_seed, "model": model_path.with_suffix(".zip").name,
                        "source_sweep": str(args.eval_csv_path.resolve()),
                        "collection": eval_collection, "observation_fields": OBSERVATION_FIELDS,
                        "detector": "vision.yoloe.Detector",
                        "backend": "live" if args.live else "cached_vision_sweep",
                        "tensorboard_log": str(tensorboard_root.resolve())})
        (run_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        train_env.close()
        run_history = dict(search_callback.history)
        for step, metrics in test_metric_history:
            run_history.setdefault(step, {}).update(metrics)
        run_histories.append(sorted(run_history.items()))
        run_summaries.append(summary)

    eval_env.close()
    if args.average_5_runs:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        mean_log_dir = tensorboard_root / ("PPO_light_search_mean_5_runs_" + timestamp)
        averaged_metrics = write_averaged_tensorboard(run_histories, mean_log_dir)
        print(json.dumps({
            "runs": run_count,
            "seeds": [summary["seed"] for summary in run_summaries],
            "averaged_metric_checkpoints": len(averaged_metrics),
            "mean_tensorboard_log": str(mean_log_dir.resolve()),
            "run_summaries": [
                str((args.out / "runs" / ("seed_%d" % summary["seed"]) / "summary.json").resolve())
                for summary in run_summaries
            ],
        }, indent=2))
    else:
        print(json.dumps(run_summaries[0], indent=2))


if __name__ == "__main__":
    main()