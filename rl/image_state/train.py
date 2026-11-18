import numpy as np
import gymnasium as gym
from gymnasium import spaces
from rl.image_state.data import load_sweep
from stable_baselines3 import PPO


class lightEnv(gym.Env):

    def __init__(self, scores, features):
        # Light grid
        self.elevations = [5, 25, 45, 65, 85]
        self.azimuths = list(range(0, 360, 30))

        # Actions
        self.actions = ["up", "down", "cw", "ccw", "stop"]
        self.action_space = spaces.Discrete(len(self.actions))
        self.max_steps = 32 # max actions per episode

        # Data
        self.scores = scores     # (objects, 5, 12)
        self.features = features # (objects, 5, 12, 1536)

        # Observations
        self.image_dim = features.shape[-1] # placeholder: size of the image representation
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3 + self.image_dim,), # elevation, sin(az), cos(az) + image features
            dtype=np.float32,
        )

    def _get_obs(self):
        # Position
        elevation = self.elevations[self.el_idx]  
        az_rad = np.radians(self.azimuths[self.az_idx])
        position = np.array([elevation, np.sin(az_rad), np.cos(az_rad)])

        # Image
        image = self.features[self.obj, self.el_idx, self.az_idx]

        # Join Image + Position
        obs = np.concatenate([position, image]).astype(np.float32)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # start the light at a random grid point
        self.el_idx = self.np_random.integers(len(self.elevations))   # 0..4
        self.az_idx = self.np_random.integers(len(self.azimuths))     # 0..11
        self.obj = self.np_random.integers(len(self.scores))   # random object index
        self.steps = 0

        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        # Old Score
        old_score = self.scores[self.obj, self.el_idx, self.az_idx]

        # Move light
        name = self.actions[action]                                          # 2 → "cw"
        self.el_idx, self.az_idx = self._move(self.el_idx, self.az_idx, name)
        
        # Count
        self.steps += 1
        
        # Episode over
        terminated = (name == "stop")               # the agent chose to stop
        truncated = (self.steps >= self.max_steps)  # ran out of moves

        # Reward
        reward = float(self.scores[self.obj, self.el_idx, self.az_idx] - old_score)

        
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
    names, scores, features = load_sweep(
        "/opt/Unrealprojects/lighting-VR-RL/outputs/sweep_common_2026-11-10/sweep.csv",
        "outputs/image_state/features/sweep_common_2026-11-10_layer16_grid2.npy",
    )
    env = lightEnv(scores, features)
    model = PPO("MlpPolicy", env, device = "cpu", verbose = 1, tensorboard_log="outputs/image_state/tensorboard")
    model.learn(total_timesteps=1_000_000, tb_log_name="ppo_layer16_grid2")
    model.save("outputs/image_state/ppo_light")

    obs, info = env.reset(seed=0)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        print(env.steps, env.actions[action], (int(env.el_idx), int(env.az_idx)), reward)
        done = terminated or truncated