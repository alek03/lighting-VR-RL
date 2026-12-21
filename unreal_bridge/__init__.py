"""Control the Unreal scene from Python. Unreal must be running: unreal_bridge/start.sh.

    from unreal_bridge import Unreal

    with Unreal() as ue:
        ue.spawn("Mug")
        ue.set_light(azimuth=90, elevation=45)
        image = ue.capture()        # numpy RGB array
        box = ue.true_box()         # [x0, y0, x1, y1] around the object

Light angles are relative to the camera: azimuth 0 = on the camera's side of the object,
90 = the camera's right, 180 = behind the object; elevation 0 = level with the object's
centre, 90 = straight above it. Positions are Unreal centimetres (Z up).
"""
import json
import math
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

CONFIG = json.loads((Path(__file__).resolve().parents[1] / 'config.json').read_text())


def object_catalog(collection='common', config=CONFIG):
    """Object names for the selected tabletop spawner."""
    if collection not in ('common', 'new'):
        raise ValueError('collection must be common or new')
    filename = 'objectlab_objects2.json' if collection == 'new' else 'objectlab_objects.json'
    catalog = Path(config['unreal']['project']).parent / 'Config' / filename
    return json.loads(catalog.read_text())


def look_at(src, dst):
    """[pitch, yaw, roll] that points from src towards dst."""
    d = np.subtract(dst, src)
    return [math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))), math.degrees(math.atan2(d[1], d[0])), 0.0]


def light_position(centre, camera_location, azimuth, elevation, radius):
    """Point on the dome of `radius` around `centre`, angles relative to the camera (see top)."""
    centre = np.asarray(centre, float)
    to_camera = np.asarray(camera_location, float) - centre
    to_camera[2] = 0
    to_camera /= np.linalg.norm(to_camera)
    right = np.array([to_camera[1], -to_camera[0], 0.0])
    az, el = math.radians(azimuth), math.radians(elevation)
    direction = math.cos(el) * (math.cos(az) * to_camera + math.sin(az) * right) + [0, 0, math.sin(el)]
    return (centre + radius * direction).tolist()


def camera_position(centre, base_location, azimuth, elevation):
    """Orbit around an object at the configured camera distance and return its location."""
    centre = np.asarray(centre, dtype=float)
    offset = np.asarray(base_location, dtype=float) - centre
    radius = np.linalg.norm(offset)
    if radius <= 1e-9:
        raise ValueError('camera location must differ from the object centre')

    toward_base = offset.copy()
    toward_base[2] = 0.0
    horizontal_radius = np.linalg.norm(toward_base)
    if horizontal_radius <= 1e-9:
        raise ValueError('configured camera must have a horizontal offset from the object')
    toward_base /= horizontal_radius
    right = np.array([toward_base[1], -toward_base[0], 0.0])

    azimuth_radians = math.radians(azimuth)
    elevation_radians = math.radians(elevation)
    horizontal = (math.cos(azimuth_radians) * toward_base
                  + math.sin(azimuth_radians) * right)
    direction = (math.cos(elevation_radians) * horizontal
                 + np.array([0.0, 0.0, math.sin(elevation_radians)]))
    return (centre + radius * direction).tolist()


def mask_box(mask):
    """[x0, y0, x1, y1] box around the True pixels of a mask (None if there are none)."""
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


class Unreal:
    def __init__(self, config=CONFIG, collection='common'):
        if collection not in ('common', 'new'):
            raise ValueError('collection must be common or new')
        self.collection = collection
        self.config = config
        self.sock = socket.create_connection(('127.0.0.1', config['unreal']['port']), timeout=120)
        self.buffer = b''
        self.tmp = tempfile.mkdtemp(prefix='lighting-rl-', dir='/dev/shm')
        self.centre = None     # centre of the object on the table
        self.camera = None
        self.set_camera()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def call(self, command, **args):
        """Send one command to server.py and return its reply."""
        self.sock.sendall(json.dumps(dict(args, command=command, collection=self.collection)).encode() + b'\n')
        while b'\n' not in self.buffer:
            data = self.sock.recv(65536)
            if not data:
                raise ConnectionError('Unreal closed the connection (did it crash? see logs/editor.log)')
            self.buffer += data
        line, self.buffer = self.buffer.split(b'\n', 1)
        reply = json.loads(line)
        if not reply['ok']:
            raise RuntimeError('Unreal: ' + reply['error'])
        return reply

    def objects(self):
        """Names of the objects that can be put on the table."""
        return object_catalog(self.collection, self.config)

    def spawn(self, name):
        """Spawn an object and use actor bounds for approximate camera-fill framing."""
        result = self.call('spawn', object=name)
        if 'bounds_center' not in result or 'bounds_extent' not in result:
            raise RuntimeError(
                'Unreal bridge is running an older server.py; restart Unreal to load actor-bounds support')
        self.centre = result['centre']
        self.bounds_center = result['bounds_center']
        self.bounds_extent = result['bounds_extent']
        self.set_camera()
        if self.config['camera'].get('fill'):
            self.zoom_to_object(self.config['camera']['fill'])
        return self.centre

    def zoom_to_object(self, fill):
        """Aim at actor bounds and estimate FOV for the requested frame fill."""
        if not hasattr(self, 'bounds_center') or self.bounds_center is None:
            raise RuntimeError('spawn an object before fitting camera fill')
        if not 0.0 < fill <= 1.0:
            raise ValueError('camera fill must be greater than 0 and at most 1')
        camera_location = self.camera['location']
        center = np.asarray(self.bounds_center, dtype=float)
        extent = np.asarray(self.bounds_extent, dtype=float)
        distance = float(np.linalg.norm(center - np.asarray(camera_location, dtype=float)))
        radius = float(np.linalg.norm(extent))
        if distance <= 1e-9:
            raise ValueError('camera location must differ from object bounds center')
        fov = math.degrees(2.0 * math.atan2(radius, distance * fill))
        fov = min(170.0, max(1.0, fov))
        self.set_camera(rotation=look_at(camera_location, self.bounds_center), fov=fov)

    def remove(self):
        self.call('remove')
        self.centre = None
        self.bounds_center = None
        self.bounds_extent = None

    def set_camera(self, location=None, rotation=None, fov=None):
        """Move, turn or zoom the camera. Anything left out keeps its config.json value."""
        c = self.config['camera']
        self.camera = {'location': location or c['location'], 'rotation': rotation or c['rotation'],
                       'fov': fov or c['fov']}
        size = self.config['image']['size'] * self.config['image']['supersample']
        self.call('set_camera', size=size, **self.camera)

    def set_camera_position(self, azimuth, elevation):
        """Orbit around the object and aim the camera at its stored centre."""
        if self.centre is None:
            raise RuntimeError('spawn an object before moving the camera around it')
        base_location = self.config['camera']['location']
        location = camera_position(self.centre, base_location, azimuth, elevation)
        self.set_camera(location=location, rotation=look_at(location, self.centre))

    def set_light(self, azimuth, elevation, radius=None):
        """Put the flashlight on the dome around the object, pointing at it."""
        radius = radius or self.config['light']['radius_cm']
        location = light_position(self.centre, self.camera['location'], azimuth, elevation, radius)
        self.set_light_at(location, self.centre)
        return location

    def set_light_at(self, location, target):
        """Put the flashlight at any point, pointing at `target`."""
        self.call('set_light', location=list(location), target=list(target))

    def capture_observation(self, camera_azimuth, camera_elevation, azimuth, elevation):
        """Set camera and light and capture RGB in one Unreal command."""
        if self.centre is None:
            raise RuntimeError('spawn an object before capturing an observation')
        location = camera_position(
            self.centre, self.config['camera']['location'],
            camera_azimuth, camera_elevation)
        rotation = look_at(location, self.centre)
        fov = self.camera['fov']
        self.camera = {'location': location, 'rotation': rotation, 'fov': fov}
        light = light_position(
            self.centre, location, azimuth, elevation,
            self.config['light']['radius_cm'])
        image_size = self.config['image']['size']
        path = self._render(
            'capture_observation',
            size=image_size * self.config['image']['supersample'],
            camera_location=location,
            camera_rotation=rotation,
            fov=fov,
            light_location=light,
            light_target=list(self.centre),
            settle_frames=self.config['image']['settle_frames'])
        return np.asarray(
            Image.open(path).convert('RGB').resize(
                (image_size, image_size), Image.LANCZOS))

    def capture(self):
        """Picture from the camera, as a numpy RGB array (size x size from config.json)."""
        path = self._render('capture', settle_frames=self.config['image']['settle_frames'])
        size = self.config['image']['size']
        # Rendered larger and shrunk: Unreal's scene captures get no edge smoothing otherwise.
        return np.asarray(Image.open(path).convert('RGB').resize((size, size), Image.LANCZOS))

    def capture_mask(self):
        """True where the object is (rendered alone as depth, so light, shadow and colour don't matter)."""
        path = self._render('capture_mask')
        s = self.config['image']['supersample']
        mask = np.asarray(Image.open(path).convert('RGB')).max(axis=2) > 0
        return mask.reshape(mask.shape[0] // s, s, mask.shape[1] // s, s).any(axis=(1, 3))

    def true_box(self, mask=None):
        """[x0, y0, x1, y1] pixel box around the object (None if it is not in view)."""
        return mask_box(self.capture_mask() if mask is None else mask)

    def _render(self, command, **args):
        capture_format = str(self.config['image'].get('capture_format', 'png')).strip().lower().lstrip('.')
        if capture_format not in ('png', 'bmp'):
            raise ValueError('capture_format must be png or bmp')
        path = os.path.join(self.tmp, '%s.%s' % (command, capture_format))
        if os.path.exists(path):
            os.remove(path)
        self.call(command, path=path, **args)
        for _ in range(600):                       # the file can land just after the reply
            if os.path.exists(path) and os.path.getsize(path) > 0:
                return path
            time.sleep(0.005)
        raise TimeoutError('Unreal did not write ' + path)

    def close(self):
        """Remove the object, camera and light we added, and disconnect."""
        try:
            self.call('cleanup')
        finally:
            self.sock.close()
            shutil.rmtree(self.tmp, ignore_errors=True)
