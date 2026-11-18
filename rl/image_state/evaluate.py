"""How good is the light position the trained agent stops at?

For every object, the agent is run from all 60 start positions (deterministic).
The final position is ranked among that object's 60 positions by score:
rank 1 = the best spot, 60 = the worst (ties share the better rank).

Run from the repo root:
    /opt/Unrealprojects/lighting-VR-RL/.venv/bin/python -m rl.image_state.evaluate
"""
import numpy as np
from stable_baselines3 import PPO

from rl.image_state.data import load_sweep
from rl.image_state.train import lightEnv

MODEL = "outputs/image_state/ppo_light"
SWEEPS = "/opt/Unrealprojects/lighting-VR-RL/outputs"
FEATURES = "outputs/image_state/features"
SETS = [  # (label, sweep folder)
    ("train", "sweep_common_2026-11-10"),
    ("test", "sweep_fab_2026-11-10"),
]


def rank(grid, score):
    # 1 + how many positions score higher than this one
    return 1 + int((grid > score).sum())


def run_episode(model, env, obj, el_idx, az_idx):
    # start the agent at a chosen object and light position, run until it stops
    env.reset()
    env.obj, env.el_idx, env.az_idx = obj, el_idx, az_idx
    obs = env._get_obs()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
    return env.scores[obj, env.el_idx, env.az_idx]   # score where it stopped


def evaluate(model, label, sweep):
    names, scores, features = load_sweep(f"{SWEEPS}/{sweep}/sweep.csv",
                                         f"{FEATURES}/{sweep}_layer16_grid2.npy")
    env = lightEnv(scores, features)

    object_ranks = []
    for obj, name in enumerate(names):
        ranks = []
        for el_idx in range(len(env.elevations)):
            for az_idx in range(len(env.azimuths)):
                final_score = run_episode(model, env, obj, el_idx, az_idx)
                ranks.append(rank(scores[obj], final_score))
        object_ranks.append(np.mean(ranks))
        print(f"  {label:5s} {name:25s} average rank {np.mean(ranks):5.1f}")

    print(f"{label}: average rank over {len(names)} objects = {np.mean(object_ranks):.1f}  "
          f"(random spot ~ {np.mean([np.mean([rank(g, s) for s in g.ravel()]) for g in scores]):.1f})\n")
    return np.mean(object_ranks)


def main():
    model = PPO.load(MODEL, device="cpu")
    results = {label: evaluate(model, label, sweep) for label, sweep in SETS}
    print("summary:", "  ".join(f"{k} {v:.1f}" for k, v in results.items()))


if __name__ == "__main__":
    main()
