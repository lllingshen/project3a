"""Frozen DINOv2 ViT-S/14 in an isolated, persistent model-Python worker.

ROS imports no torch. No network/download occurs at runtime. The configured
checkpoint is pinned and checked before loading; only quality-admitted masked
RGB crops are sent. Similarity thresholds belong to TemporalMemory.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import threading


MODEL_ID = 'facebook/dinov2-small'
MODEL_REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
CHECKPOINT_SHA256 = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'


class AppearanceUnavailable(ValueError):
    """Valid sensor input lacks enough visible foreground for a descriptor."""


def foreground_crop(bgr, mask, box):
    """Neutralize background and letterbox the complete admitted object crop."""
    import cv2
    import numpy as np
    if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
            or bgr.dtype != np.uint8 or not all(bgr.shape[:2])
            or not isinstance(mask, np.ndarray) or mask.shape != bgr.shape[:2]
            or not np.isfinite(mask).all()):
        raise ValueError('aligned original RGB and foreground mask required')
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in box)
            or box[2] <= box[0] or box[3] <= box[1]):
        raise ValueError('finite ordered appearance box required')
    x1, y1, x2, y2 = map(int, box)
    h, w = bgr.shape[:2]
    if min(x2-x1, y2-y1) < 24 or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        raise AppearanceUnavailable('clipped or undersized appearance crop')
    crop, selected = bgr[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2].astype(bool)
    if selected.sum() < 128 or selected.mean() < .15:
        raise AppearanceUnavailable('insufficient independently segmented foreground')
    crop[~selected] = 127
    ch, cw = crop.shape[:2]
    scale = 224/max(ch, cw)
    resized = cv2.resize(crop, (max(1, round(cw*scale)), max(1, round(ch*scale))), interpolation=cv2.INTER_AREA)
    output = np.full((224, 224, 3), 127, np.uint8)
    rh, rw = resized.shape[:2]
    output[(224-rh)//2:(224-rh)//2+rh, (224-rw)//2:(224-rw)//2+rw] = resized
    ok, encoded = cv2.imencode('.png', output)
    if not ok:
        raise ValueError('could not encode appearance crop')
    return encoded.tobytes()


class FrozenAppearanceEncoder:
    def __init__(self, python_executable, model_directory, *, device='cpu', timeout_sec=20., cache_size=256):
        self.python_executable = str(python_executable)
        self.model_directory = str(model_directory)
        self.device, self.timeout_sec = device, float(timeout_sec)
        self.cache_size = int(cache_size)
        self.process = None
        self.cache = {}
        self.lock = threading.Lock()

    def _response(self):
        if not select.select([self.process.stdout], [], [], self.timeout_sec)[0]:
            self.close()
            raise TimeoutError('appearance worker exceeded bounded request time')
        line = self.process.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError('appearance worker exited without result')
        result = json.loads(line)
        if result.get('error'):
            raise RuntimeError(result['error'])
        return result

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        # A ROS PYTHONPATH must not shadow the model environment's dependencies.
        environment.pop('PYTHONPATH', None)
        self.process = subprocess.Popen(
            [self.python_executable, '-u', str(Path(__file__).resolve()), '--worker',
             '--model-directory', self.model_directory, '--device', self.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, env=environment)
        if self._response().get('state') != 'ready':
            self.close()
            raise RuntimeError('invalid appearance worker readiness response')

    def encode(self, bgr, mask, box):
        data = foreground_crop(bgr, mask, box)
        key = hashlib.sha256(data).hexdigest()
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            self._start()
            request = dict(request_id=key, image_png=base64.b64encode(data).decode('ascii'))
            self.process.stdin.write(json.dumps(request)+'\n')
            self.process.stdin.flush()
            result = self._response()
            if result.get('request_id') != key or len(result.get('descriptor', [])) != 384:
                raise RuntimeError('invalid appearance result ownership or dimension')
            descriptor = tuple(float(v) for v in result['descriptor'])
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = descriptor
            return descriptor

    def close(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
            self.process = None


def _worker(model_directory, device):
    import io
    import sys
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, Dinov2Model
    root = Path(model_directory)
    path = root/'model.safetensors'
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError('DINOv2 checkpoint hash does not match pinned model')
    torch.set_num_threads(2)
    processor = AutoImageProcessor.from_pretrained(str(root), local_files_only=True, use_fast=False)
    model = Dinov2Model.from_pretrained(str(root), local_files_only=True).eval().to(device)
    model.requires_grad_(False)
    print(json.dumps(dict(state='ready', model=MODEL_ID, revision=MODEL_REVISION, device=device)), flush=True)
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request['request_id']
            raw = base64.b64decode(request['image_png'], validate=True)
            if len(raw) > 1024*1024:
                raise ValueError('appearance request exceeds image budget')
            image = Image.open(io.BytesIO(raw)).convert('RGB')
            if image.size != (224, 224):
                raise ValueError('expected fixed admitted 224x224 crop')
            inputs = processor(images=image, return_tensors='pt', do_resize=False, do_center_crop=False).to(device)
            with torch.inference_mode():
                embedding = model(**inputs).last_hidden_state[:, 0]
                embedding = torch.nn.functional.normalize(embedding, dim=-1)
            print(json.dumps(dict(request_id=request_id, descriptor=embedding[0].cpu().tolist())), flush=True)
        except Exception as exc:
            print(json.dumps(dict(request_id=request_id, error=f'{type(exc).__name__}: {exc}')), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true', required=True)
    parser.add_argument('--model-directory', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    try:
        _worker(args.model_directory, args.device)
    except Exception as exc:
        print(json.dumps(dict(error=f'{type(exc).__name__}: {exc}')), flush=True)
