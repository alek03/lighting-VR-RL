import numpy as np
import gymnasium as gym
from gymnasium import spaces
from rl.image_state.data import load_objects
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from rl.image_state.extractor import PositionImageExtractor


class lightEnv(gym.Env):

    def __init__(self, scores, features, gap=None, top1=None, use_context=False, use_position=True, use_image=True, pos_repeat=1, live=None):
        # Light grid
        self.elevations = [5, 25, 45, 65, 85]
        self.azimuths = list(range(0, 360, 30))

        # Actions
        self.actions = ["up", "down", "cw", "ccw", "stop"]
        self.action_space = spaces.Discrete(len(self.actions))
        self.max_steps = 32 # max actions per episode

        # Data
        self.scores = scores     # (objects, 5, 12)
        self.features = features # (objects, 5, 12, image features)
        self.gap = gap           # (objects, 5, 12) YOLOE's top1 - top2 confidence
        self.top1 = top1         # (objects, 5, 12) YOLOE's top guess, e.g. "remote control"
        self.live = live         # None: read the arrays above; a LiveScene: render and score in Unreal instead

        # Booleans
        self.use_context = use_context   # add last action, gap and same-guess flag to the observation
        self.use_position = use_position
        self.use_image = use_image
        self.pos_repeat = pos_repeat   # copies of the 3 position numbers

        # Observations
        self.image_dim = features.shape[-1]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3 * self.pos_repeat * self.use_position + 7 * self.use_context + self.image_dim * self.use_image,), # x, y, z + context + image features
            dtype=np.float32,
        )

    def _get_obs(self):
        # Position: unit vector pointing from the object to the light
        el_rad = np.radians(self.elevations[self.el_idx])
        az_rad = np.radians(self.azimuths[self.az_idx])
        position = np.array([
            np.cos(el_rad) * np.cos(az_rad),   # x: towards the camera
            np.cos(el_rad) * np.sin(az_rad),   # y: towards the right of the picture
            np.sin(el_rad),                    # z: up
        ])
        position = np.tile(position, self.pos_repeat)      # [x, y, z, x, y, z, ...]

        # Join pos + context + image (if turned on)
        parts = []
        if self.use_position:
            parts.append(position)
        if self.use_context:
            # last action (one-hot), YOLOE's gap here, and whether its guess is the same as before the move
            last_action = np.zeros(len(self.actions))              # all 0 on the first step
            if self.last_action is not None:
                last_action[self.last_action] = 1
            same_guess = float(self.prev_top1 == self.now["top1"])
            parts.append(np.concatenate([last_action, [self.now["gap"], same_guess]]))
        if self.use_image:
            parts.append(self.now["image"])
        obs = np.concatenate(parts).astype(np.float32)
        return obs


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # start the light at a random grid point
        self.el_idx = self.np_random.integers(len(self.elevations))   # 0..4
        self.az_idx = self.np_random.integers(len(self.azimuths))     # 0..11
        self.obj = self.np_random.integers(len(self.scores))   # random object index
        self.steps = 0
        self.last_action = None   # no move yet
        self.prev_top1 = None     # YOLOE's guess before the last move

        if self.live is not None:   # put the object in the Unreal scene
            self.live.new_episode(self.obj, self.elevations[self.el_idx], self.azimuths[self.az_idx], self.np_random)
        self.now = self._look()

        obs = self._get_obs()
        return obs, {}

    def _look(self):
        # what YOLOE sees with the light here: score, image features, top1-top2 gap, top-1 guess
        if self.live is not None:
            return self.live.look(self.elevations[self.el_idx], self.azimuths[self.az_idx])
        here = (self.obj, self.el_idx, self.az_idx)
        return {"score": self.scores[here], "image": self.features[here], "gap": self.gap[here], "top1": self.top1[here]}

    def step(self, action):
        # Old Score
        old_score = self.now["score"]

        # Move light (remember what YOLOE said before and what we did)
        self.prev_top1 = self.now["top1"]
        self.last_action = int(action)
        name = self.actions[action]                                          # 2 → "cw"
        self.el_idx, self.az_idx = self._move(self.el_idx, self.az_idx, name)
        self.now = self._look()

        # Count
        self.steps += 1
        
        # Episode over
        terminated = (name == "stop")               # the agent chose to stop
        truncated = (self.steps >= self.max_steps)  # ran out of moves

        # Reward
        # score = conf in true obj - conf in next best obj
        # reward = new score - old score
        reward = float(self.now["score"] - old_score)

        
        # Return Observation
        obs = self._get_obs()
        return obs, reward, terminated, truncated, {}



    def _move(self, i, j, action):
        if action == 'up':
            if i == len(self.elevations) - 1:
                return i, j
            i = i + 1
        elif action == 'down':
            if i == 0:
                return i, j
            i = i - 1
        elif action == 'cw':
            if j == len(self.azimuths) - 1:
                j = 0
                return i, j
            j = j + 1
        elif action == 'ccw':
            if j == 0:
                j = len(self.azimuths) - 1
                return i, j
            j = j - 1

        return i, j

if __name__ == "__main__":

    # Settings
    drop_never_correct = True   # True: remove objects YOLOE never recognises under any light
    test_on_fab = False          # True: train on Blender, test on fab; False: hold out a random 30% of Blender objects for testing
    learned_position = False    # True: learned position embedding added to each cell; False: concatenated
    detector_context = True     # True: also observe last action, YOLOE's top1-top2 gap, and whether its guess changed
    live = True                 # True: render each light position in Unreal and score it with YOLOE (start Unreal first)
    run_name = "Dec10_live_speed" # name in TensorBoard and of the saved model

    # Load data: [scores, image features, YOLOE's gap, YOLOE's top-1 guess, image path, name] per object
    blender = load_objects("sweep_common_2026-11-10", drop_never_correct)
    if test_on_fab:
        # Train on all Blender objects, test on the fab objects
        train, test = blender, load_objects("sweep_fab_2026-11-10", drop_never_correct)
    else:
        # Hold out a random 30% of Blender objects (same split every run)
        n = len(blender[0])
        is_test = np.random.default_rng(0).permutation(n) < round(0.3 * n)   # (objects,) True/False
        train = [x[~is_test] for x in blender]
        test = [x[is_test] for x in blender]
    train_scores, train_features, train_gap, train_top1, train_frames, train_names = train
    test_scores, test_features, test_gap, test_top1, test_frames, test_names = test

    # Standardise each image feature using training-set statistics
    mean = train_features.mean(axis=(0, 1, 2))   # (12288,)
    std = train_features.std(axis=(0, 1, 2))     # (12288,)
    train_features = np.clip((train_features - mean) / (std + 1e-8), -5, 5)
    test_features = np.clip((test_features - mean) / (std + 1e-8), -5, 5)

    # Live: the training env renders in Unreal. Evaluation stays on the sweep (one Unreal shows one object at a time).
    scene = None
    if live:
        from rl.image_state.live import LiveScene
        scene = LiveScene(train_names, mean, std)

    # Environments
    train_env = lightEnv(train_scores, train_features, train_gap, train_top1, use_context=detector_context, live=scene)
    eval_env = lightEnv(test_scores, test_features, test_gap, test_top1, use_context=detector_context)
    eval_callback = EvalCallback(eval_env, eval_freq=10_000, n_eval_episodes=100, deterministic = False)

    # Position: concatenated or learned embedding added to each cell
    policy_kwargs = {}
    if learned_position:
        policy_kwargs = dict(features_extractor_class=PositionImageExtractor)

    model = PPO("MlpPolicy", train_env, policy_kwargs=policy_kwargs, device = "cpu", verbose = 1, tensorboard_log="outputs/image_state/tensorboard")
    model.learn(total_timesteps=10_000, tb_log_name=run_name, callback=eval_callback)
    model.save(f"outputs/image_state/{run_name}")