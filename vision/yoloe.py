# """YOLOE-26: which of the table objects is in a picture, and how sure is it?

#     from vision.yoloe import Detector

#     det = Detector()                                  # loads the model and all object names once
#     result = det.score(image, "Mug", true_box=box)    # image: numpy RGB array or a file path

# The model is prompted with every object's name, so it has to choose between all of them.
# """
# import json
# import os
# import re
# from pathlib import Path

# os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')    # GPU numbers as in nvidia-smi
# import numpy as np                                          # noqa: E402
# from PIL import Image                                       # noqa: E402
# from ultralytics import YOLOE                               # noqa: E402
# from ultralytics.models.yolo.segment import SegmentationPredictor  # noqa: E402
# from unreal_bridge import object_catalog                 # noqa: E402

# REPO = Path(__file__).resolve().parents[1]
# CONFIG = json.loads((REPO / 'config.json').read_text())


# def prompt(name):
#     """Catalog name -> words for the model: "AcousticGuitar" -> "acoustic guitar"."""
#     fixes = CONFIG['vision']['name_fixes']
#     return fixes.get(name) or re.sub(r'(?<!^)(?=[A-Z])', ' ', name).lower()


# def box_overlap(box, truth):
#     """How YOLO's box [x0, y0, x1, y1] relates to the true object box."""
#     ix = max(0.0, min(box[2], truth[2]) - max(box[0], truth[0]))
#     iy = max(0.0, min(box[3], truth[3]) - max(box[1], truth[1]))
#     inter = ix * iy
#     area = lambda b: max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
#     return {'iou': inter / (area(box) + area(truth) - inter),
#             'object_fraction': inter / area(box)}      # low = YOLO's box is mostly not the object


# def rank_class_scores(class_scores, names, target):
#     ranked = sorted(enumerate(class_scores), key=lambda item: item[1], reverse=True)
#     return {'confidence': round(float(ranked[0][1]), 4),
#             'gt_conf': round(float(class_scores[target]), 4),
#             'top': [(names[index], round(float(conf), 4)) for index, conf in ranked[:3]]}


# class ClassScorePredictor(SegmentationPredictor):
#     def postprocess(self, preds, img, orig_imgs, **kwargs):
#         raw = preds[1] if isinstance(preds, (tuple, list)) and len(preds) > 1 else None
#         raw = raw.get('one2one', raw) if isinstance(raw, dict) else None
#         scores = raw.get('scores') if raw else None
#         class_scores = None
#         if scores is not None:
#             scores = scores.sigmoid()
#             best_box = scores.max(dim=1).values.argmax(dim=1)
#             class_scores = [scores[i, :, best_box[i]].detach().cpu().tolist() for i in range(len(scores))]

#         results = super().postprocess(preds, img, orig_imgs, **kwargs)
#         if class_scores is not None:
#             for result, scores_for_box in zip(results, class_scores):
#                 result.class_scores = scores_for_box
#         return results


# class Detector:
#     def __init__(self, objects=None, collection='common'):
#         if objects is None:
#             objects = object_catalog(collection)
#         self.prompts = {name: prompt(name) for name in objects}
#         self.names = list(self.prompts.values())
#         self.model = YOLOE(str(REPO / CONFIG['vision']['model']))
#         self.model.set_classes(self.names)
#         self.device = 'cuda:%d' % CONFIG['gpu']
#         self.model.predictor = ClassScorePredictor(
#             overrides={'task': self.model.task, 'mode': 'predict', 'device': self.device, 'verbose': False},
#             _callbacks=self.model.callbacks)
#         self.model.predictor.setup_model(model=self.model.model, verbose=False)

#     def score(self, image, object_name, true_box=None):
#         """
#         verdict     'correct' when the top class is this object, 'wrong' for another
#                 top class, or 'none' when the model returns no box
#         gt_conf     ground-truth class score on the highest-scoring box
#         top         up to 3 (name, confidence) class scores on that same box
#         box         the highest-scoring box; with true_box also iou and object_fraction
#                 as localization diagnostics (they do not affect verdict)
#         """
#         if isinstance(image, np.ndarray):
#             image = Image.fromarray(image)       # Ultralytics reads numpy arrays as BGR, PIL as RGB
#         prediction = self.model.predict(image, conf=0.0, device=self.device, verbose=False)[0]
#         target = self.names.index(self.prompts[object_name])
#         ranked = rank_class_scores(prediction.class_scores, self.names, target)
#         result = {'verdict': 'none', **ranked, 'box': None}
#         if not len(prediction.boxes):
#             return result
#         result['box'] = [round(float(v), 1) for v in prediction.boxes.xyxy[0]]
#         if true_box is not None:
#             result.update({k: round(v, 3) for k, v in box_overlap(result['box'], true_box).items()})
#         right_name = result['top'][0][0] == self.prompts[object_name]
#         result['verdict'] = 'correct' if right_name else 'wrong'
#         return result




"""YOLOE-26 object recognition with nearby candidate selection."""

import json
import os
import re
from pathlib import Path

os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLOE
from ultralytics.models.yolo.segment import SegmentationPredictor
from ultralytics.utils import ops
from unreal_bridge import mask_box, object_catalog


REPO = Path(__file__).resolve().parents[1]
CONFIG = json.loads((REPO / 'config.json').read_text())
FEATURE_LAYER = 19
FEATURE_POOL = 2
FEATURE_LAYER = 19
FEATURE_POOL = 2


def prompt(name):
    """Catalog name -> words for the model."""
    fixes = CONFIG['vision']['name_fixes']
    return fixes.get(name) or re.sub(
        r'(?<!^)(?=[A-Z])', ' ', name
    ).lower()


def box_overlap(box, truth):
    """How YOLO's box relates to the true object box."""
    ix = max(0.0, min(box[2], truth[2]) - max(box[0], truth[0]))
    iy = max(0.0, min(box[3], truth[3]) - max(box[1], truth[1]))
    inter = ix * iy

    area = lambda b: max(
        1e-9, (b[2] - b[0]) * (b[3] - b[1])
    )

    return {
        'iou': inter / (area(box) + area(truth) - inter),
        'object_fraction': inter / area(box)
    }


def rank_class_scores(class_scores, names, target):
    ranked = sorted(
        enumerate(class_scores),
        key=lambda item: item[1],
        reverse=True
    )

    return {
        'confidence': round(float(ranked[0][1]), 4),
        'gt_conf': round(float(class_scores[target]), 4),
        'top': [
            (names[index], round(float(conf), 4))
            for index, conf in ranked[:3]
        ]
    }


class ClassScorePredictor(SegmentationPredictor):
    def postprocess(self, preds, img, orig_imgs, **kwargs):
        raw = preds[1]
        head = self.model.model.model[-1]

        if 'one2one' in raw:
            raw = raw['one2one' if head.end2end else 'one2many']

        # Retain scores and coordinates of every candidate.
        scores = raw['scores'].sigmoid()
        boxes = head._inference(raw)[:, :4, :].transpose(1, 2).clone()

        if not head.end2end and not getattr(head, 'xyxy', False):
            boxes = ops.xywh2xyxy(boxes)

        results = super().postprocess(preds, img, orig_imgs, **kwargs)

        for i, result in enumerate(results):
            result.class_scores = (
                scores[i].T.detach().float().cpu().numpy()
            )

            result.candidate_boxes = ops.scale_boxes(
                img.shape[2:], boxes[i], result.orig_shape
            ).detach().float().cpu().numpy()

        return results


class Detector:
    def __init__(self, objects=None, collection='new'):
        if objects is None:
            objects = object_catalog(collection)

        self.prompts = {name: prompt(name) for name in objects}
        self.names = list(self.prompts.values())

        self.model = YOLOE(str(REPO / CONFIG['vision']['model']))
        self.model.set_classes(self.names)
        feature_state = {'map': None, 'enabled': False}
        self._feature_state = feature_state

        def capture_feature_map(_module, _inputs, output):
            if feature_state['enabled']:
                feature_state['map'] = output

        self._feature_hook = self.model.model.model[FEATURE_LAYER].register_forward_hook(
            capture_feature_map)

        self.device = 'cuda:%d' % CONFIG['gpu']

        self.model.predictor = ClassScorePredictor(
            overrides={
                'task': self.model.task,
                'mode': 'predict',
                'device': self.device,
                'verbose': False
            },
            _callbacks=self.model.callbacks
        )

        self.model.predictor.setup_model(
            model=self.model.model, verbose=False
        )

    def _image_features(self):
        fmap = self._feature_state['map']
        if not isinstance(fmap, torch.Tensor) or fmap.ndim != 4:
            raise RuntimeError('YOLOE layer %d did not return a 4D feature map' % FEATURE_LAYER)
        pooled = F.adaptive_avg_pool2d(fmap, (FEATURE_POOL, FEATURE_POOL))
        features = pooled.permute(0, 2, 3, 1).reshape(fmap.shape[0], -1)[0].float().cpu().numpy()
        self._feature_state['map'] = None
        return features

    def score(self, image, object_name, true_box=None, return_features=False):
        """
        Select the highest-confidence valid candidate without ground-truth
        guidance. Report target-class scores for that candidate; true_box, if
        supplied, is used only for overlap diagnostics.
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        self._feature_state['map'] = None
        self._feature_state['enabled'] = return_features
        prediction = self.model.predict(
            image, conf=0.0, device=self.device, verbose=False
        )[0]
        self._feature_state['enabled'] = False
        image_features = self._image_features() if return_features else None

        target = self.names.index(self.prompts[object_name])
        scores = prediction.class_scores
        boxes = prediction.candidate_boxes

        top_classes = scores.argmax(axis=1)
        top_conf = scores.max(axis=1)

        valid = (
            (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        nearby = np.flatnonzero(valid)

        if not len(nearby):
            result = {
                'verdict': 'none',
                'confidence': 0.0,
                'gt_conf': 0.0,
                'top': [],
                'box': None,
            }
            if image_features is not None:
                result['image_features'] = image_features
            return result

        best = nearby[top_conf[nearby].argmax()]
        ranked = rank_class_scores(scores[best], self.names, target)

        verdict = (
            'correct' if top_classes[best] == target
            else 'wrong'
        )

        result = {
            'verdict': verdict,
            **ranked,
            'box': [round(float(v), 1) for v in boxes[best]],
        }
        if image_features is not None:
            result['image_features'] = image_features

        if true_box is not None:
            result.update({
                k: round(v, 3)
                for k, v in box_overlap(boxes[best], true_box).items()
            })

        return result


def camera_mask_box(image, object_name=None):
    """Load a ground-truth box for a frame from a camera-specific sweep mask.

    Supports frames named like:
        cam_el30_az000__light_el05_az000.png
    and masks named like:
        mask_cam_el30_az000.png

    The legacy mask.png layout remains supported by the caller when true_box
    is provided explicitly.
    """
    frame = Path(image)
    if not frame.is_absolute():
        frame = REPO / frame

    match = re.search(r'cam_el(\d+)_az(\d+)__', frame.name)
    if match is None:
        return None

    camera_el = int(match.group(1))
    camera_az = int(match.group(2))
    object_dir = frame.parent

    mask_name = 'mask_cam_el%02d_az%03d.png' % (camera_el, camera_az)
    mask_path = object_dir / mask_name
    if not mask_path.is_file():
        legacy_mask_path = object_dir / 'mask.png'
        if legacy_mask_path.is_file():
            mask_path = legacy_mask_path
        else:
            return None

    mask = np.asarray(Image.open(mask_path).convert('RGB')).max(axis=2) > 0
    return mask_box(mask)
