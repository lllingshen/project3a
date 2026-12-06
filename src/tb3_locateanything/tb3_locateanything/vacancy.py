"""Conservative old-support visibility checks; no simulator or detector inputs.

Support and camera transforms are in one fixed odom epoch. A ray test concerns
the observed surface, not an unobserved whole-object volume. Repetition and
identity association are enforced separately by TemporalMemory.
"""
from dataclasses import dataclass, asdict
from .support_assessment import classify_projected_support
import math


@dataclass(frozen=True)
class VacancyResult:
    state: str
    reason: str
    total: int = 0
    projected: int = 0
    valid: int = 0
    farther: int = 0
    nearer: int = 0
    retained: int = 0
    coverage: float = 0.

    def to_dict(self):
        return asdict(self)


def check_support_rays(support_xyz, depth, intrinsics, odom_to_camera, *,
                       support_epoch, view_epoch, stamp_ns, depth_stamp_ns,
                       pose_reliable=True, min_support=12, min_coverage=.75,
                       depth_tolerance_m=.12, farther_fraction=.85):
    """Project bounded 3-D support and compare measured depth over the declared pose footprint.

    ``depth`` is an HxW array of optical-axis depths in metres; intrinsics is
    (fx, fy, cx, cy), transform is a 4x4 odom-to-optical-camera matrix. Inputs
    with no trustworthy source support never fall back to a centroid.
    """
    if (support_epoch != view_epoch or not pose_reliable or stamp_ns <= 0
            or depth_stamp_ns <= 0 or abs(stamp_ns-depth_stamp_ns) > 5_000_000):
        return VacancyResult('NOT_CHECKED', 'incompatible epoch or unsynchronized/unreliable pose')
    try:
        import numpy as np
        points = np.asarray(support_xyz, dtype=float)
        measured = np.asarray(depth, dtype=float)
        matrix = np.asarray(odom_to_camera, dtype=float)
        fx, fy, cx, cy = map(float, intrinsics)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < min_support
                or len(points) > 64 or measured.ndim != 2 or matrix.shape != (4, 4)
                or not np.isfinite(points).all() or not np.isfinite(matrix).all()
                or not all(math.isfinite(v) for v in (fx, fy, cx, cy))
                or min(fx, fy) <= 0 or not np.allclose(matrix[3], [0, 0, 0, 1])):
            return VacancyResult('NOT_CHECKED', 'insufficient or malformed source support')
        # Reject malformed scale/shear as a pose rather than producing absence.
        if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=.01):
            return VacancyResult('NOT_CHECKED', 'non-rigid camera transform')
        xyz = (matrix @ np.c_[points, np.ones(len(points))].T).T[:, :3]
        h, w = measured.shape
        rays = {}
        for x, y, z in xyz:
            if z <= .1:
                continue
            u, v = int(round(fx*x/z+cx)), int(round(fy*y/z+cy))
            if 1 <= u < w-1 and 1 <= v < h-1:
                # Several support samples on one pixel are one ray, not votes.
                rays.setdefault((u, v), []).append(float(z))
        projected = len(rays)
        counts = dict(valid=0, farther=0, nearer=0, retained=0)
        for (u, v), expected in rays.items():
            states=[classify_projected_support(measured,(u-cx)*z/fx,(v-cy)*z/fy,z,
                fx,fy,cx,cy,tolerance_m=depth_tolerance_m) for z in expected]
            if all(s=='farther' for s in states):state='farther'
            elif all(s=='nearer' for s in states):state='nearer'
            elif 'retained' in states:state='retained'
            else:continue
            counts['valid']+=1
            counts[state]+=1
        coverage = counts['valid'] / len(points)
        common = dict(total=len(points), projected=projected, coverage=coverage, **counts)
        if counts['valid'] < min_support or coverage < min_coverage:
            return VacancyResult('NOT_CHECKED', 'outside FOV or insufficient distinct reliable rays', **common)
        if counts['nearer'] / counts['valid'] >= .15:
            return VacancyResult('OCCLUDED', 'nearer geometry blocks old support', **common)
        if counts['farther'] / counts['valid'] >= farther_fraction and not counts['nearer']:
            return VacancyResult('VACATED', 'old observed support rays reach farther background', **common)
        return VacancyResult('INCONCLUSIVE', 'support remains or only partial surface is cleared', **common)
    except (TypeError, ValueError, IndexError, OverflowError):
        return VacancyResult('NOT_CHECKED', 'invalid depth or projection inputs')
