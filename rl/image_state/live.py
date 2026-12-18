"""Live mode: render each light position in Unreal and score it with YOLOE, instead of reading the sweep.

Start Unreal first (unreal_bridge/start.sh), and check the gpu and port in config.json.
"""
import numpy as np

from rl.image_state import features
from unreal_bridge import Unreal
from vision.yoloe import Detector


class LiveScene:

    def __init__(self, names, mean, std):
        self.names = names                  # object names, in the env's object order
        self.mean, self.std = mean, std     # standardise features with the training set's statistics
        self.unreal = Unreal()
        self.detector = Detector()
        # save layer 19 during the detector's own pass, so each step runs YOLOE once
        layer = self.detector.model.predictor.model.model.model[features.LAYER]
        layer.register_forward_hook(lambda module, inputs, output: features.saved.update(map=output))

    def new_episode(self, obj, el, az, rng):
        # put the object on the table, nudge it, set the first light, wait until the picture is still
        self.name = self.names[obj]
        self.unreal.spawn(self.name)
        self.unreal.nudge(dx=rng.uniform(-0.5, 0.5), dy=rng.uniform(-0.5, 0.5), yaw=rng.uniform(-10, 10))
        self.unreal.set_light(azimuth=az, elevation=el)
        self.unreal.wait_until_still()

    def look(self, el, az):
        # move the light, take a screenshot, run YOLOE: the same numbers data.py reads from the sweep
        self.unreal.set_light(azimuth=az, elevation=el)
        result = self.detector.score(self.unreal.capture(), self.name)
        (top1, top1_conf), (_, top2_conf) = result["top"][:2]     # YOLOE's two best guesses

        # score = true object's confidence minus the strongest wrong label's (as in data.py)
        rival = top2_conf if result["verdict"] == "correct" else top1_conf
        score = result["gt_conf"] - rival

        image = features.pool(features.saved["map"][0])                  # (12288,)
        image = np.clip((image - self.mean) / (self.std + 1e-8), -5, 5)
        return {"score": score, "image": image, "gap": top1_conf - top2_conf, "top1": top1}
