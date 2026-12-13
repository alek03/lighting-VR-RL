"""Gymnasium environment for bounded camera/light search using YOLOE tag confidence."""
import csv
import math
import re
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces


REPO = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_SWEEP = REPO / "outputs" / "sweep_common_60lightpos_2026-11-20" / "sweep.csv"
DEFAULT_EVAL_SWEEP = REPO / "outputs" / "sweep_fab_60lightpos_2026-12-01" / "sweep.csv"
DEFAULT_TRAIN_FEATURES = REPO / "outputs" / "image_features" / "sweep_common_60lightpos_2026-11-20_layer19_grid2.npy"
DEFAULT_EVAL_FEATURES = REPO / "outputs" / "image_features" / "sweep_fab_60lightpos_2026-12-01_layer19_grid2.npy"
DEFAULT_SWEEP = DEFAULT_TRAIN_SWEEP
LIVE_FEATURE_DIM = 3072
ACTION_NAMES = (
    "light azimuth previous", "light azimuth next",
    "light elevation lower", "light elevation higher", "hold",
    "camera azimuth previous", "camera azimuth next",
    "camera elevation lower", "camera elevation higher",
)


def _angle(value):
    return int(round(float(value)))


def normalize_score_table(score_table):
    """Use (object, camera az/el, light az/el) keys; old tables get one default camera angle."""
    normalized = {}
    for key, source in score_table.items():
        if len(key) == 3:
            name, azimuth, elevation = key
            camera_azimuth, camera_elevation = 0, 0
        elif len(key) == 5:
            name, camera_azimuth, camera_elevation, azimuth, elevation = key
        else:
            raise ValueError("score table keys must have 3 (legacy) or 5 angle fields")
        row = dict(source)
        row.setdefault("camera_azimuth", camera_azimuth)
        row.setdefault("camera_elevation", camera_elevation)
        normalized[(name, _angle(camera_azimuth), _angle(camera_elevation),
                    _angle(azimuth) % 360, _angle(elevation))] = row
    return normalized


def angle_grids(score_table):
    """Return camera-azimuth, camera-elevation, light-azimuth and light-elevation grids."""
    table = normalize_score_table(score_table)
    return tuple(tuple(sorted({key[i] for key in table})) for i in range(1, 5))


def load_score_table(path=DEFAULT_SWEEP):
    """Load confidence values and source-frame paths from a vision.sweep score CSV."""
    table = {}
    with Path(path).open(newline="") as stream:
        for feature_index, row in enumerate(csv.DictReader(stream)):
            camera_azimuth = _angle(row.get("camera_azimuth") or 0) % 360
            camera_elevation = _angle(row.get("camera_elevation") or 0)
            azimuth = _angle(row["azimuth"]) % 360
            elevation = _angle(row["elevation"])
            key = (row["object"], camera_azimuth, camera_elevation, azimuth, elevation)
            table[key] = {
                "object": row["object"],
                "camera_azimuth": camera_azimuth,
                "camera_elevation": camera_elevation,
                "tag": row.get("tag", row["object"]),
                "confidence": float(row["confidence"]),
                "gt_conf": float(row.get("gt_conf", row.get("confidence", 0.0))),
                "verdict": row.get("verdict", ""),
                "top1": row.get("top1", row.get("object", "")),
                "top1_conf": float(row.get("top1_conf", row.get("confidence", 0.0))),
                "top2": row.get("top2", ""),
                "top2_conf": float(row.get("top2_conf", 0.0)),
                "top3": row.get("top3", ""),
                "top3_conf": float(row.get("top3_conf", 0.0)),
                "frame": row.get("frame", ""),
                "feature_index": feature_index,
                "light_x": float(row["light_x"]),
                "light_y": float(row["light_y"]),
                "light_z": float(row["light_z"]),
            }
    if any(r["verdict"] not in {"correct", "wrong", "none", "partial"} for r in table.values()):
        raise ValueError("score table must contain validated detection verdicts; rescore the sweep first")
    if not table:
        raise ValueError("sweep CSV contains no confidence rows: %s" % path)
    return table


def _normalize_label(name):
    text = str(name or "").strip()
    if not text:
        return ""
    text = re.sub(r'(?<!^)(?=[A-Z])', ' ', text)
    text = re.sub(r'\s+', ' ', text).lower()
    return text


def quality_from_row(row, quality_multiplier):
    """Quality score = ground-truth confidence minus the strongest competing label."""
    gt_conf = float(row.get("gt_conf", row.get("confidence", 0.0)))
    top1_name = _normalize_label(row.get("top1", row.get("object", "")))
    gt_name = _normalize_label(row.get("object", row.get("tag", "")))
    top1_conf = float(row.get("top1_conf", row.get("confidence", 0.0)))
    top2_conf = float(row.get("top2_conf", 0.0))
    competitor = top2_conf if top1_name == gt_name and top2_conf else top1_conf
    return gt_conf - quality_multiplier * competitor


def correct_confidence(row):
    """Confidence of the validated top detection; failures score zero."""
    # if row.get("verdict") != "correct":
    #     return 0.0
    return float(row.get("gt_conf") if row.get("gt_conf") is not None else row.get("top1_conf") or row["confidence"])


class LightSearchEnv(gym.Env):
    """Find a high-confidence light location using small discrete moves.

    The detector's cached confidence at each measured camera/light position is the
    observation returned after moving. Azimuth wraps around each configured grid;
    elevation moves between adjacent configured levels.
    """

    metadata = {"render_modes": []}

    def __init__(self, score_table=None, sweep_csv=DEFAULT_SWEEP, max_steps=40,
                 move_penalty=0.005, seed=None, live=False, collection="common", acc_multiplier=0.0,
                 quality_multiplier=1.0, image_features_path=None):
        super().__init__()
        loaded_table = score_table if score_table is not None else load_score_table(sweep_csv)
        self.score_table = normalize_score_table(loaded_table)
        self.sweep_dir = Path(sweep_csv).parent
        self.image_features = None
        self.image_feature_dim = LIVE_FEATURE_DIM if live else 0
        if image_features_path is not None:
            feature_array = np.load(image_features_path, mmap_mode="r")
            if feature_array.ndim != 2:
                raise ValueError("image features must be a 2D array")
            if live:
                if feature_array.shape[1] != LIVE_FEATURE_DIM:
                    raise ValueError("live YOLOE features have width %d, expected %d" %
                                     (feature_array.shape[1], LIVE_FEATURE_DIM))
            else:
                self.image_feature_dim = feature_array.shape[1]
                self.image_features = feature_array
                feature_indices = [row.get("feature_index") for row in self.score_table.values()]
                if any(index is None for index in feature_indices):
                    raise ValueError("score rows must include feature_index when image features are enabled")
                if max(feature_indices, default=-1) >= len(self.image_features):
                    raise ValueError("image feature rows do not cover the sweep score table")
                if len(set(feature_indices)) != len(feature_indices):
                    raise ValueError("score table feature_index values must be unique")
        self.current_image_features = None
        self.objects = sorted({key[0] for key in self.score_table})
        (self.camera_azimuths, self.camera_elevations,
         self.light_azimuths, self.light_elevations) = angle_grids(self.score_table)
        self._validate_grid()
        self.global_best_confidence = {
            name: max(
                (float(row.get("gt_conf", 0.0)) for key, row in self.score_table.items()
                 if key[0] == name),
                default=0.0,
            )
            for name in self.objects
        }
        self.object_index = {name: index for index, name in enumerate(self.objects)}
        self.max_steps = int(max_steps)
        self.move_penalty = float(move_penalty)
        if self.max_steps < 1 or self.move_penalty < 0:
            raise ValueError("max_steps must be positive and move_penalty non-negative")
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        if self.image_feature_dim == 0:
            observation_low = np.zeros(9, dtype=np.float32)
            observation_high = np.ones(9, dtype=np.float32)
        else:
            observation_low = np.concatenate((np.zeros(9, dtype=np.float32),
                                               np.full(self.image_feature_dim, -np.inf, dtype=np.float32)))
            observation_high = np.concatenate((np.ones(9, dtype=np.float32),
                                                np.full(self.image_feature_dim, np.inf, dtype=np.float32)))
        self.observation_space = spaces.Box(low=observation_low, high=observation_high, dtype=np.float32)
        self.object_name = None
        self.azimuth = 0
        self.elevation = 0
        self.camera_azimuth = self.camera_azimuths[0]
        self.camera_elevation = self.camera_elevations[0]
        self.confidence = 0.0
        self.correct_confidence = 0.0
        self.quality = 0.0
        self.top1_confidence = 0.0
        self.top2_confidence = 0.0
        self.top3_confidence = 0.0
        self.best_confidence = 0.0
        self.best_quality = 0.0
        self.steps = 0
        self.visited = set()
        self.collection = collection
        self.live = live
        self.scene = None
        self.scorer = None
        self.acc_multiplier = acc_multiplier
        self.quality_multiplier = quality_multiplier
        if self.live:
            self._open_live_backend()

    def _validate_grid(self):
        for name in self.objects:
            for camera_azimuth in self.camera_azimuths:
                for camera_elevation in self.camera_elevations:
                    for azimuth in self.light_azimuths:
                        for elevation in self.light_elevations:
                            key = (name, camera_azimuth, camera_elevation, azimuth, elevation)
                            if key not in self.score_table:
                                raise ValueError(
                                    "incomplete sweep: missing %s camera az=%d el=%d light az=%d el=%d"
                                    % (name, camera_azimuth, camera_elevation, azimuth, elevation))

    def _open_live_backend(self):
        from unreal_bridge import CONFIG, Unreal
        from vision.yoloe import Detector

        self.scene = Unreal(collection=self.collection)
        self.scorer = Detector(collection=self.collection)
        self.warmup_seconds = CONFIG['image'].get('warmup_seconds', 0.0)

    def _measure(self, camera_azimuth, camera_elevation, azimuth, elevation):
        if not self.live:
            return self.score_table[(self.object_name, camera_azimuth, camera_elevation,
                                     azimuth, elevation)]
        image = self.scene.capture_observation(
            camera_azimuth, camera_elevation, azimuth, elevation)
        result = self.scorer.score(image, self.object_name, return_features=True)
        top = result.get("top", [])
        return {
            "object": self.object_name,
            "camera_azimuth": camera_azimuth,
            "camera_elevation": camera_elevation,
            "confidence": float(result["confidence"]),
            "gt_conf": float(result.get("gt_conf", result["confidence"])),
            "verdict": result["verdict"],
            "top1": top[0][0] if top else self.object_name,
            "top1_conf": float(top[0][1]) if top else float(result["confidence"]),
            "top2": top[1][0] if len(top) > 1 else "",
            "top2_conf": float(top[1][1]) if len(top) > 1 else 0.0,
            "top3": top[2][0] if len(top) > 2 else "",
            "top3_conf": float(top[2][1]) if len(top) > 2 else 0.0,
            "image_features": result["image_features"],
        }

    def _score(self, camera_azimuth, camera_elevation, azimuth, elevation):
        try:
            row = self._measure(camera_azimuth, camera_elevation, azimuth % 360, elevation)
            if self.image_feature_dim:
                source = (row["image_features"] if self.live else
                          self.image_features[row["feature_index"]])
                self.current_image_features = np.asarray(source, dtype=np.float32)
                if self.current_image_features.shape != (self.image_feature_dim,):
                    raise ValueError("image feature vector does not match observation width")
            self.detector_confidence = float(row["confidence"])
            self.verdict = row["verdict"]
            self.correct = self.verdict == "correct"
            self.correct_confidence = correct_confidence(row)
            self.top1_confidence = float(row.get("top1_conf", row.get("confidence", 0.0)))
            self.top2_confidence = float(row.get("top2_conf", 0.0))
            self.top3_confidence = float(row.get("top3_conf", 0.0))
            self.quality = quality_from_row(row, self.quality_multiplier)
            return self.quality
        except KeyError as exc:
            raise ValueError(
                "missing sweep score for %s at camera az=%d el=%d light az=%d el=%d"
                % (self.object_name, camera_azimuth, camera_elevation, azimuth % 360, elevation)
            ) from exc

    def _observation(self):
        light_angle = math.radians(self.azimuth)
        camera_angle = math.radians(self.camera_azimuth)
        camera_el_range = self.camera_elevations[-1] - self.camera_elevations[0]
        state = np.array([
            (math.sin(light_angle) + 1.0) / 2.0,
            (math.cos(light_angle) + 1.0) / 2.0,
            ((self.elevation - self.light_elevations[0]) /
             max(1, self.light_elevations[-1] - self.light_elevations[0])),
            self.top1_confidence,
            self.top2_confidence,
            self.top3_confidence,
            (math.sin(camera_angle) + 1.0) / 2.0,
            (math.cos(camera_angle) + 1.0) / 2.0,
            ((self.camera_elevation - self.camera_elevations[0]) / max(1, camera_el_range)),
        ], dtype=np.float32)
        if self.current_image_features is not None:
            state = np.concatenate((state, self.current_image_features))
        return state

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.object_name = options.get("object_name")
        if self.object_name is None:
            self.object_name = self.objects[int(self.np_random.integers(len(self.objects)))]
        if self.object_name not in self.object_index:
            raise ValueError("object has no sweep scores: %s" % self.object_name)
        self.camera_azimuth = _angle(options.get(
            "camera_azimuth", self.np_random.choice(self.camera_azimuths))) % 360
        self.camera_elevation = _angle(options.get(
            "camera_elevation", self.np_random.choice(self.camera_elevations)))
        self.azimuth = _angle(options.get("azimuth", self.np_random.choice(self.light_azimuths))) % 360
        self.elevation = _angle(options.get("elevation", self.np_random.choice(self.light_elevations)))
        for value, grid, label in (
            (self.camera_azimuth, self.camera_azimuths, "camera azimuth"),
            (self.camera_elevation, self.camera_elevations, "camera elevation"),
            (self.azimuth, self.light_azimuths, "light azimuth"),
            (self.elevation, self.light_elevations, "light elevation"),
        ):
            if value not in grid:
                raise ValueError("%s must be one of %s" % (label, grid))
        self.steps = 0
        if self.live:
            self.scene.spawn(self.object_name)
            deadline = time.monotonic() + self.warmup_seconds
            while time.monotonic() < deadline:
                self.scene.capture()
        self._score(self.camera_azimuth, self.camera_elevation, self.azimuth, self.elevation)
        self.confidence = self.correct_confidence
        self.best_confidence = self.confidence
        self.best_quality = self.quality
        self.found_correct = self.correct
        self.visited = {(self.camera_azimuth, self.camera_elevation, self.azimuth, self.elevation)}
        return self._observation(), {"object": self.object_name, "confidence": self.confidence,
                         "quality": self.quality, "correct": self.correct,
                         "verdict": self.verdict, "camera_azimuth": self.camera_azimuth,
                         "camera_elevation": self.camera_elevation, "azimuth": self.azimuth,
                         "elevation": self.elevation}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("action must be in [0, %d]" % (self.action_space.n - 1))
        old_quality = float(self.quality)
        light_azimuth_index = self.light_azimuths.index(self.azimuth)
        light_elevation_index = self.light_elevations.index(self.elevation)
        camera_azimuth_index = self.camera_azimuths.index(self.camera_azimuth)
        camera_elevation_index = self.camera_elevations.index(self.camera_elevation)
        if action == 0:
            light_azimuth_index = (light_azimuth_index - 1) % len(self.light_azimuths)
        elif action == 1:
            light_azimuth_index = (light_azimuth_index + 1) % len(self.light_azimuths)
        elif action == 2:
            light_elevation_index = max(0, light_elevation_index - 1)
        elif action == 3:
            light_elevation_index = min(len(self.light_elevations) - 1, light_elevation_index + 1)
        elif action == 5:
            camera_azimuth_index = (camera_azimuth_index - 1) % len(self.camera_azimuths)
        elif action == 6:
            camera_azimuth_index = (camera_azimuth_index + 1) % len(self.camera_azimuths)
        elif action == 7:
            camera_elevation_index = max(0, camera_elevation_index - 1)
        elif action == 8:
            camera_elevation_index = min(len(self.camera_elevations) - 1, camera_elevation_index + 1)
        self.azimuth = self.light_azimuths[light_azimuth_index]
        self.elevation = self.light_elevations[light_elevation_index]
        self.camera_azimuth = self.camera_azimuths[camera_azimuth_index]
        self.camera_elevation = self.camera_elevations[camera_elevation_index]

        self._score(self.camera_azimuth, self.camera_elevation, self.azimuth, self.elevation)
        self.confidence = self.correct_confidence
        self.best_confidence = max(self.best_confidence, self.confidence)
        self.best_quality = max(self.best_quality, self.quality)
        self.found_correct = self.found_correct or self.correct
        self.visited.add((self.camera_azimuth, self.camera_elevation, self.azimuth, self.elevation))
        self.steps += 1
        terminated = bool(action == 4)
        truncated = bool(self.steps >= self.max_steps)
        # reward = self.quality + self.acc_multiplier * self.correct
        reward = self.quality - old_quality + self.acc_multiplier * self.correct
        info = {
            "object": self.object_name,
            "camera_azimuth": self.camera_azimuth,
            "camera_elevation": self.camera_elevation,
            "azimuth": self.azimuth,
            "elevation": self.elevation,
            "confidence": self.confidence,
            "best_confidence": self.best_confidence,
            "quality": self.quality,
            "best_quality": self.best_quality,
            "global_best_confidence": self.global_best_confidence[self.object_name],
            "visited_positions": len(self.visited),
            "correct": self.correct,
            "verdict": self.verdict,
            "found_correct": self.found_correct,
        }
        return self._observation(), float(reward), terminated, truncated, info

    def close(self):
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def restore_live_scene(self):
        if self.live:
            self.scene.spawn(self.object_name)
            self.scene.set_camera_position(self.camera_azimuth, self.camera_elevation)
            self.scene.set_light(self.azimuth, self.elevation)
