"""Finite RGB-D surface palette; words and model confidence are never inputs.

This is an engineering color verifier, not a calibrated probability model.
Only pixels connected to the measured depth surface inside an eroded box are
admitted. Unsupported/poorly observed surfaces remain UNKNOWN.
"""
from dataclasses import dataclass, asdict
import hashlib
import math

import cv2
import numpy as np


PALETTE = ('white', 'black', 'purple', 'green', 'blue', 'red', 'yellow')


@dataclass(frozen=True)
class PaletteConfig:
    min_pixels: int = 64
    min_box_coverage: float = .10
    dominant_fraction: float = .60
    second_margin: float = .20
    erosion_px: int = 3
    depth_absolute_m: float = .12
    depth_relative: float = .035
    min_depth_m: float = .20
    max_depth_m: float = 6.0
    # Frozen on earlier development RGB-D frames, before final-profile runs.
    # White means a light neutral surface under this simulator exposure; it is
    # not illumination-invariant reflectance estimation.
    white_min_value: float = .46
    white_max_saturation: float = .22
    black_max_value: float = .23
    chromatic_min_value: float = .18
    chromatic_min_saturation: float = .40
    chromatic_surface_fraction: float = .30
    chromatic_dominance: float = .85
    chromatic_component_fraction: float = .18
    version: str = 'rgbd-palette-v2-dev-20261130'

    def __post_init__(self):
        if (type(self.min_pixels) is not int or self.min_pixels < 1 or
                type(self.erosion_px) is not int or self.erosion_px < 0):
            raise ValueError('invalid palette pixel thresholds')
        for key, value in asdict(self).items():
            if key not in ('min_pixels', 'erosion_px', 'version'):
                if not math.isfinite(value) or value < 0:
                    raise ValueError('invalid palette threshold')
        if not 0 < self.min_depth_m < self.max_depth_m:
            raise ValueError('invalid palette depth limits')


def foreground_mask(bgr, depth, box, geometry, config=PaletteConfig()):
    """Return a bounded connected depth surface, never a rectangular color crop."""
    if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
            or not isinstance(depth, np.ndarray) or depth.shape != bgr.shape[:2]):
        return None, 'unaligned or missing RGB-D'
    if bgr.dtype != np.uint8 or not isinstance(geometry, dict):
        return None, 'invalid color image or geometry'
    h, w = depth.shape
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(
            type(v) in (int, float) and math.isfinite(v) for v in box):
        return None, 'invalid box'
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2-x1 < 8 or y2-y1 < 8:
        return None, 'clipped or too small box'
    if geometry.get('localization_source') != 'aligned_depth':
        return None, 'no aligned-depth localization provenance'
    z = float(geometry.get('depth_m', float('nan')))
    seeds = geometry.get('surface_group', {}).get('pixels', [])
    if not math.isfinite(z) or not seeds:
        return None, 'no measured depth surface seeds'
    tolerance = config.depth_absolute_m + config.depth_relative*z
    valid = (np.isfinite(depth) & (depth >= config.min_depth_m)
             & (depth <= config.max_depth_m) & (abs(depth-z) <= tolerance))
    roi = np.zeros((h, w), np.uint8)
    e = config.erosion_px
    roi[y1+e:y2-e, x1+e:x2-e] = 1
    raw = (valid & (roi != 0)).astype(np.uint8)
    raw = cv2.erode(raw, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    admitted = set()
    for uv in seeds:
        if len(uv) < 2:
            continue
        u, v = int(round(uv[0])), int(round(uv[1]))
        if 0 <= u < w and 0 <= v < h:
            # Erosion may remove the exact sampled edge, but not its interior.
            local = labels[max(0,v-2):min(h,v+3), max(0,u-2):min(w,u+3)]
            admitted.update(int(n) for n in np.unique(local) if n)
    admitted = {n for n in admitted if n < count and stats[n, cv2.CC_STAT_AREA] >= 16}
    mask = np.isin(labels, tuple(admitted)) if admitted else np.zeros((h,w), bool)
    n = int(mask.sum())
    coverage = n / float((x2-x1)*(y2-y1))
    if n < config.min_pixels or coverage < config.min_box_coverage:
        return None, 'insufficient depth-supported surface coverage'
    return mask, ''


def measure_color(bgr, depth, box, geometry, *, observation_id, stamp_ns,
                  epoch, config=PaletteConfig()):
    mask, reason = foreground_mask(bgr, depth, box, geometry, config)
    base = dict(source_kind='rgbd_palette', observation_id=str(observation_id),
                stamp_ns=int(stamp_ns), map_epoch=int(epoch), palette_version=config.version,
                state='UNKNOWN', color=None, reason=reason, fractions={}, usable_pixels=0,
                box=list(box), independent_probability=False)
    if mask is None:
        return base
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[mask].astype(float)
    hue, sat, val = hsv[:,0], hsv[:,1]/255., hsv[:,2]/255.
    chroma = ((sat >= config.chromatic_min_saturation) &
              (val >= config.chromatic_min_value))
    classes = {
        'white': (sat <= config.white_max_saturation) & (val >= config.white_min_value),
        'black': (val <= config.black_max_value) & ~chroma,
        'purple': chroma & (hue >= 125) & (hue < 165),
        'green': chroma & (hue >= 35) & (hue < 90),
        'blue': chroma & (hue >= 95) & (hue < 125),
        'red': chroma & ((hue < 12) | (hue >= 165)),
        'yellow': chroma & (hue >= 20) & (hue < 35),
    }
    fractions = {k: float(v.mean()) for k,v in classes.items()}
    ranked = sorted(fractions, key=lambda k: (-fractions[k], k))
    best, second = ranked[:2]
    whole_surface = fractions[best] >= config.dominant_fraction
    # Tables/chairs can have neutral legs: a substantial connected colored
    # surface may identify their visible color. Small patches, mixed hues,
    # colored background and depth-inconsistent pixels cannot supply a vote.
    chromatic_fraction = float(chroma.mean())
    colored_part, component_fraction = False, 0.
    if best not in ('white', 'black'):
        colored_mask = np.zeros(mask.shape, np.uint8)
        colored_mask[mask] = classes[best].astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(colored_mask, 8)
        component_fraction = (float(stats[1:, cv2.CC_STAT_AREA].max())/int(mask.sum())
                              if count > 1 else 0.)
        colored_part = (fractions[best] >= config.chromatic_surface_fraction and
                        fractions[best]/max(chromatic_fraction, 1e-12) >= config.chromatic_dominance and
                        component_fraction >= config.chromatic_component_fraction)
    certain = ((whole_surface or colored_part) and
               fractions[best]-fractions[second] >= config.second_margin)
    base.update(state='SUPPORTED' if certain else 'UNKNOWN',
                color=best if certain else None, fractions=fractions,
                usable_pixels=int(mask.sum()),
                reason=('dominant measured surface' if whole_surface else
                        'substantial connected colored surface') if certain else 'mixed or unrecognized surface',
                chromatic_fraction=chromatic_fraction,
                largest_color_component_fraction=component_fraction,
                pixel_digest=hashlib.sha256(bgr[mask].tobytes()).hexdigest(),
                config=asdict(config))
    return base


def constraint_state(record, requested):
    if requested not in PALETTE:
        return 'UNKNOWN'
    if (record.get('source_kind') != 'rgbd_palette' or record.get('state') != 'SUPPORTED'
            or record.get('color') not in PALETTE):
        return 'UNKNOWN'
    return 'SUPPORTED' if record['color'] == requested else 'CONTRADICTED'


def aggregate_color(records):
    """Conflicting reliable observations abstain; legacy descriptions never vote."""
    useful = [r for r in records if r.get('source_kind') == 'rgbd_palette'
              and r.get('state') == 'SUPPORTED' and r.get('color') in PALETTE]
    colors = {r['color'] for r in useful}
    if len(colors) != 1:
        return dict(state='UNKNOWN', color=None, source_kind='rgbd_palette',
                    reason='conflicting colors' if colors else 'no reliable measured color',
                    observation_ids=[r['observation_id'] for r in useful])
    return dict(state='SUPPORTED', color=next(iter(colors)), source_kind='rgbd_palette',
                reason='consistent measured surface',
                observation_ids=sorted({r['observation_id'] for r in useful}),
                stamp_ns=max(r['stamp_ns'] for r in useful))
