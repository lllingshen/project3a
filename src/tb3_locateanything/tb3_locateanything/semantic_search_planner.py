"""Task-conditioned observation ranking; never owns motion or confirms objects.

The region term is a calibrated-camera/2D occupancy *proxy*, not a claim of
3D visibility or object absence. Every proposed position still passes the
existing frontier dispatch checks. No simulator labels/poses enter this API.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import re

from .observation_planner import (_framed_heading, _reachable, _visible,
                                  framing_fits, Grid, CameraFraming)


def _integer(value, name):
    if type(value) is not int or not 0 <= value <= 2**63-1:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _identifier(value, name, limit=80, *, observation=False):
    # Memory observation IDs include four comma-separated measured box edges.
    # They remain opaque provenance; task/entity ownership IDs stay stricter.
    alphabet = r"[A-Za-z0-9_.,:-]" if observation else r"[A-Za-z0-9_.:-]"
    if not isinstance(value, str) or not re.fullmatch(alphabet+r"{1,"+str(limit)+r"}", value):
        raise ValueError(f"invalid {name}")
    return value


def _point(value, count):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError("invalid coordinate dimensions")
    if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e6 for v in value):
        raise ValueError("invalid finite coordinates")
    return tuple(float(v) for v in value)


@dataclass(frozen=True)
class SearchContext:
    task_id: str
    task_revision: int
    active: bool
    mode: str
    map_epoch: int
    target_category: str
    target_attributes: tuple
    reference_status: str
    reference_id: str = ""
    reference_xy: tuple = ()
    reference_geometry_version: int = 0
    geometry_version: int = 0
    reference_observations: tuple = ()
    pending_ids: tuple = ()
    search_class: str = ""
    relation: str = ""
    reference_occurrence_id: str = ""
    reference_odom_xy: tuple = ()
    inspection_occurrences: tuple = ()
    evidence_need_keys: tuple = ()

    @classmethod
    def parse(cls, raw):
        if isinstance(raw, str):
            if len(raw) > 16384:
                raise ValueError("search context too large")
            raw = json.loads(raw)
        if not isinstance(raw, dict) or type(raw.get("active")) is not bool:
            raise ValueError("search context must be an object with boolean active")
        task = _identifier(raw.get("task_id"), "task_id")
        revision = _integer(raw.get("task_revision"), "task_revision")
        if not raw["active"]:
            # Cancellation needs ownership only, never a geometry payload.
            return cls(task, revision, False, "semantic", 0, "", (), "NONE")
        epoch = _integer(raw.get("map_epoch"), "map_epoch")
        mode, status = raw.get("mode", "semantic"), raw.get("reference_status", "NONE")
        if mode not in ("semantic", "geometric") or status not in ("SUPPORTED", "UNKNOWN", "AMBIGUOUS", "NONE"):
            raise ValueError("unsupported search mode/reference state")
        target = raw.get("target", {})
        if not isinstance(target, dict):
            raise ValueError("invalid target")
        category, attrs = target.get("category") or "", target.get("attributes", {})
        if (not isinstance(category, str) or len(category) > 80 or not isinstance(attrs, dict)
                or len(attrs) > 8 or any(not isinstance(k, str) or not isinstance(v, str)
                                       or len(k)+len(v) > 160 for k, v in attrs.items())):
            raise ValueError("invalid target constraints")
        reference = raw.get("reference")
        ref_id, xy, version, observations = "", (), 0, ()
        if status == "SUPPORTED":
            if not isinstance(reference, dict):
                raise ValueError("supported reference needs measured geometry")
            ref_id = _identifier(reference.get("object_id"), "reference object_id", 128)
            xy = _point(reference.get("position"), 2)
            version = _integer(reference.get("geometry_version"), "reference geometry_version")
            ids = reference.get("observation_ids")
            if not isinstance(ids, list) or not 1 <= len(ids) <= 128:
                raise ValueError("supported reference needs source observations")
            observations = tuple(_identifier(v, "observation_id", 128, observation=True) for v in ids)
        elif reference is not None:
            raise ValueError("unverified reference cannot supply planning geometry")
        pending = raw.get("pending_ids", [])
        if not isinstance(pending, list) or len(pending) > 32:
            raise ValueError("invalid bounded pending IDs")
        pending = tuple(_identifier(v, "pending_id", 128) for v in pending)
        search_class = raw.get("search_class", category)
        relation = raw.get("relation") or ""
        if not isinstance(search_class, str) or len(search_class) > 80 or relation not in ("", "near", "nearest_to"):
            raise ValueError("invalid search class/relation")
        occurrence=(reference or {}).get('occurrence_id','')
        odom=(reference or {}).get('position_odom')
        if occurrence:_identifier(occurrence,'reference occurrence',128)
        odom=() if odom is None else _point(odom,2)
        inspections=raw.get('inspection_targets',[])
        if not isinstance(inspections,list) or len(inspections)>32:raise ValueError('invalid inspection scope')
        scope=tuple(sorted((_identifier(o.get('entity_id'),'inspection entity',128),
                            _identifier(o.get('occurrence_id'),'inspection occurrence',128)) for o in inspections))
        needs=tuple(sorted((o['evidence_need']['need_id'],o['evidence_need']['source_observation_id'])
            for o in inspections if o.get('evidence_need')))
        if any(o.get('evidence_need') and (o['evidence_need'].get('kind') not in ('vacancy','comparable_view')
                or o['evidence_need'].get('map_epoch')!=epoch) for o in inspections):
            raise ValueError('invalid inspection evidence need')
        return cls(task, revision, raw["active"], mode, epoch, category, tuple(sorted(attrs.items())),
                   status, ref_id, xy, version,
                   _integer(raw.get("geometry_version", 0), "geometry_version"), observations,
                   pending, search_class, relation,occurrence,odom,scope,needs)

    @property
    def key(self):
        return (self.task_id, self.task_revision, self.map_epoch, self.reference_id,
                self.reference_geometry_version, self.geometry_version)

    @property
    def motion_key(self):
        # Evidence versions remain in key for capture/coverage provenance.
        # A repeated supporting view does not withdraw an in-flight goal.
        return (self.task_id,self.task_revision,self.map_epoch,self.reference_id,
                self.reference_occurrence_id,self.reference_odom_xy or self.reference_xy,
                self.inspection_occurrences,self.evidence_need_keys)

    @property
    def track_id(self):
        return f"semantic:{self.task_id}:{self.task_revision}"


@dataclass(frozen=True)
class SearchWeights:
    region: float = 3.
    general: float = 1.
    path: float = 1.
    repeat: float = 2.
    failure: float = 2.
    path_scale_m: float = 8.
    region_radius_m: float = 1.2
    coverage_ttl_sec: float = 90.
    failure_ttl_sec: float = 60.
    frame_max_age_sec: float = 5.
    unknown_visibility_gain: float = .5

    def __post_init__(self):
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
               for v in self.__dict__.values()):
            raise ValueError("search weights must be finite and nonnegative")
        if min(self.path_scale_m, self.region_radius_m, self.coverage_ttl_sec,
               self.failure_ttl_sec, self.frame_max_age_sec) <= 0:
            raise ValueError("search scales/deadlines must be positive")


def local_map_signature(grid, center, radius=2.):
    """Only local occupancy changes invalidate a covered view, not map stamps."""
    if (not isinstance(grid, Grid) or grid.width <= 0 or grid.height <= 0
            or len(grid.data) != grid.width*grid.height or grid.resolution <= 0):
        raise ValueError("invalid map")
    col, row = grid.cell(*center)
    span = math.ceil(radius/grid.resolution)
    cells = [list(grid.data[y*grid.width+max(0, col-span):y*grid.width+min(grid.width, col+span+1)])
             for y in range(max(0, row-span), min(grid.height, row+span+1))]
    return hashlib.sha256(json.dumps((grid.resolution, grid.origin_x, grid.origin_y,
        grid.origin_yaw, tuple(cells)), separators=(",", ":")).encode()).hexdigest()


class InspectedCoverage:
    """Fresh successful perception only; arrival and model errors are not evidence."""
    def __init__(self, weights=None):
        self.weights = weights or SearchWeights()
        self.key = None
        self.views = []
        self.failures = []
        self.seen = set()
        self.started_ns = 0
        self.last_admission_reason = "not_evaluated"

    def bind(self, context, started_ns=None):
        if self.key != context.key:
            self.key = context.key
            self.views, self.failures, self.seen = [], [], set()
            self.started_ns = 0 if started_ns is None else started_ns

    def admit(self, context, event, now_ns, grid):
        self.bind(context)
        try:
            if not isinstance(event, dict) or not context.active:
                raise ValueError("inactive task")
            if (event.get("task_id") != context.task_id or
                    type(event.get("task_revision")) is not int or event["task_revision"] != context.task_revision or
                    type(event.get("map_epoch")) is not int or
                    event.get("map_epoch") != context.map_epoch or
                    event.get("reference_geometry_version", 0) != context.reference_geometry_version or
                    event.get("geometry_version", 0) != context.geometry_version):
                raise ValueError("stale task/geometry")
            stamp = _integer(event.get("stamp_ns"), "stamp_ns")
            if stamp <= 0 or stamp < self.started_ns or not 0 <= now_ns-stamp <= self.weights.frame_max_age_sec*1e9:
                raise ValueError("stale camera evidence")
            obs = _identifier(event.get("observation_id"), "observation_id", 128)
            if obs in self.seen or len(self.seen) >= 512:
                raise ValueError("duplicate input image")
            pose = _point(event.get("pose"), 3)
            if (event.get("camera_usable") is not True or event.get("perception_success") is not True
                    or event.get("occluded") is not False):
                raise ValueError("inconclusive/failed perception")
            signature = local_map_signature(grid, pose[:2])
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.last_admission_reason = str(exc) or type(exc).__name__
            return False
        self.seen.add(obs)
        if any(math.dist(pose[:2], v["pose"][:2]) < .25 and
               abs(math.atan2(math.sin(pose[2]-v["pose"][2]), math.cos(pose[2]-v["pose"][2]))) < math.radians(15)
               for v in self.views):
            self.last_admission_reason = "already_admitted_view_within_0.25m_15deg"
            return False  # New exposure at the same view is not another useful view.
        self.views.append(dict(observation_id=obs, stamp_ns=stamp, pose=pose, map_signature=signature))
        self.views = self.views[-64:]
        self.last_admission_reason = "fresh_usable_distinct_view"
        # Bounded to this task. At the cap, refuse further image IDs; do not
        # evict the replay guard and accept an earlier image a second time.
        return True

    def prune(self, now_ns, grid):
        self.views = [v for v in self.views
                      if 0 <= now_ns-v["stamp_ns"] <= self.weights.coverage_ttl_sec*1e9
                      and v["map_signature"] == local_map_signature(grid, v["pose"][:2])]
        self.failures = [(pose, stamp) for pose, stamp in self.failures
                         if 0 <= now_ns-stamp <= self.weights.failure_ttl_sec*1e9]

    def failed(self, pose, now_ns):
        self.failures.append((_point(pose, 3), now_ns))
        self.failures = self.failures[-32:]

    def repeat_penalty(self, pose):
        return max((math.exp(-math.dist(pose[:2], v["pose"][:2])**2/.36)
                    * max(0., math.cos(pose[2]-v["pose"][2])) for v in self.views), default=0.)

    def failure_penalty(self, pose):
        return max((math.exp(-math.dist(pose[:2], p[:2])**2) for p, _ in self.failures), default=0.)


def expected_sightline(grid,origin,target):
    """SEARCH potential only: unknown is uncertain, occupied blocks sight.
    This function never participates in traversability or negative evidence.
    The last cell is the observed object's occupied endpoint, not an obstacle
    exemption for any intermediate cell or cells close to the camera.
    """
    distance=math.dist(origin,target)
    steps=max(1,math.ceil(distance/(grid.resolution*.5)))
    if steps>4096:return 'blocked'
    seen=set();unknown=False;endpoint=grid.cell(*target)
    for k in range(steps):
        x=origin[0]+(target[0]-origin[0])*k/steps
        y=origin[1]+(target[1]-origin[1])*k/steps
        cell=grid.cell(x,y)
        if not grid.inside(*cell):return 'blocked'
        if cell in seen or cell==endpoint:continue
        seen.add(cell);value=grid.value(x,y)
        if value>0:return 'blocked'
        unknown=unknown or value==-1
    return 'uncertain' if unknown else 'clear'


class SemanticSearchPlanner:
    """Rank a bounded pool with unchanged grid/path and camera guards."""
    def __init__(self, weights=None):
        self.weights = weights or SearchWeights()
        self.coverage = InspectedCoverage(self.weights)

    def rank(self, context, maps, costs, robot, camera, frontiers=(), supplemental=(),
             attempted=(), now_ns=0, start_footprint=()):
        if (not context.active or context.reference_status == "AMBIGUOUS"
                or not isinstance(maps, Grid) or not maps.valid()
                or not isinstance(costs, Grid) or not costs.valid() or not isinstance(camera, CameraFraming)):
            return []
        robot = _point(robot, 2)
        camera.limits()
        self.coverage.bind(context)
        self.coverage.prune(now_ns, maps)
        routes = _reachable(maps, costs, robot, start_footprint)
        if not routes:
            return []
        region = []
        if context.reference_xy:
            x, y = context.reference_xy
            region = [(x, y)] + [(x+self.weights.region_radius_m*math.cos(k*math.tau/8),
                                  y+self.weights.region_radius_m*math.sin(k*math.tau/8)) for k in range(8)]
        raw = []
        for index, pose in enumerate(list(frontiers)[:128]):
            raw.append(dict(kind="frontier", candidate_id=f"frontier-{index}", pose=pose,
                            track_id=context.track_id))
        if context.reference_xy:
            x, y = context.reference_xy
            for radius in (1.2, 1.8, 2.4):
                for k in range(16):
                    point = x+radius*math.cos(k*math.tau/16), y+radius*math.sin(k*math.tau/16)
                    heading = _framed_heading(camera, point, context.reference_xy, [context.reference_xy])
                    if heading is not None:
                        raw.append(dict(kind="reference_ring", candidate_id=f"ring-{radius}-{k}",
                                        pose=(*point, heading), track_id=context.track_id))
        for index, item in enumerate(list(supplemental)[:32]):
            raw.append(dict(item, kind="supplemental", candidate_id=f"supplemental-{index}"))
        if context.pending_ids:
            raw = [item for item in raw if item["kind"] == "supplemental"
                   and item.get("track_id") in context.pending_ids]
        result, seen = [], set()
        for item in raw:
            try:
                pose = _point(item["pose"], 3)
            except (ValueError, TypeError, KeyError):
                continue
            if context.reference_xy and item["kind"] == "frontier":
                heading = _framed_heading(camera, pose[:2], context.reference_xy, [context.reference_xy])
                if heading is not None:
                    pose = (*pose[:2], heading)
            key = tuple(round(v, 3) for v in pose)
            if key in seen or any(math.dist(pose[:2], p[:2]) < .25 and
                (len(p)<3 or abs(math.atan2(math.sin(pose[2]-p[2]),math.cos(pose[2]-p[2])))<math.radians(15)) for p in attempted):
                continue
            seen.add(key)
            if maps.value(*pose[:2]) != 0 or not 0 <= costs.value(*pose[:2]) <= 60:
                continue
            col, row = maps.cell(*pose[:2])
            route = routes[row*maps.width+col]
            if route < 0 or (item["kind"] == "reference_ring" and math.dist(pose[:2], context.reference_xy) < 1.):
                continue
            origin = camera.camera_xy(pose[:2], pose[2])
            visibility=[expected_sightline(maps,origin,p) for p in region
                if framing_fits(camera,pose[:2],pose[2],[p])]
            definite=visibility.count('clear')
            potential=visibility.count('uncertain')
            repeat = self.coverage.repeat_penalty(pose)
            gain=(definite+self.weights.unknown_visibility_gain*potential)/len(region) if region else 0.
            # Local unknown-cell fraction is a geometric exploration proxy.
            local = [maps.value(pose[0]+dx*.3, pose[1]+dy*.3)
                     for dx in range(-5, 6) for dy in range(-5, 6)
                     if maps.inside(*maps.cell(pose[0]+dx*.3, pose[1]+dy*.3))]
            general = sum(v == -1 for v in local)/121
            path = min(1., route*maps.resolution/self.weights.path_scale_m)
            failure = self.coverage.failure_penalty(pose)
            region_weight = self.weights.region if context.mode == "semantic" else 0.
            score = (region_weight*gain*(1.-repeat)+self.weights.general*general
                     -self.weights.path*path-self.weights.repeat*repeat-self.weights.failure*failure)
            item = dict(item, pose=pose, score=score, path_cost_m=route*maps.resolution,
                        components=dict(region=gain*(1.-repeat),region_clear=definite/len(region) if region else 0.,
                                        region_uncertain=potential/len(region) if region else 0., general=general,
                                        path=path, repeat=repeat, failure=failure),
                        visibility_scope="calibrated_fov_known_clear_or_discounted_unknown_search_potential",
                        unknown_visibility_gain=self.weights.unknown_visibility_gain,
                        reference_id=context.reference_id, reference_observation_ids=context.reference_observations,
                        fallback=("" if region else "no_verified_reference_geometric_fallback"))
            result.append(item)
        return sorted(result, key=lambda r: (-r["score"], r["path_cost_m"], r["candidate_id"]))


def coverage_visibility(depth, calibration, reference_camera_xyz=None, region_radius_m=1.2):
    """Conservative RGB-D inspection gate; never a global-absence certificate.

    Calibration is (fx, fy, cx, cy); depth is aligned metric optical Z. A known
    reference supplies optical-camera XYZ at the exposure timestamp. Its X/Z
    bearing selects a central vertical band: object height is not assumed from
    the 2D reference point. Clear depth rays do not establish target presence.
    """
    import numpy as np
    result = dict(camera_usable=False, occluded=True, reason='invalid RGB-D visibility inputs',
                  measurements=dict(min_valid_fraction=.4, occlusion_fraction=.9,
                                    near_barrier_m=.5, range_margin_m=.3,
                                    region_radius_m=region_radius_m))
    try:
        fx, fy, cx, cy = _point(calibration, 4)
        if (not isinstance(depth, np.ndarray) or depth.ndim != 2 or min(depth.shape) < 8
                or fx <= 0 or fy <= 0 or type(region_radius_m) not in (int, float)
                or not math.isfinite(region_radius_m) or region_radius_m <= 0):
            return result
        height, width = depth.shape
        if not (0 <= cx < width and 0 <= cy < height):
            return result
        expected = None
        if reference_camera_xyz is not None:
            x, _, z = _point(reference_camera_xyz, 3)
            if z <= 0:
                result['reason'] = 'verified reference is behind the camera'
                return result
            u = cx+fx*x/z
            if not 0 <= u < width:
                result['reason'] = 'verified reference bearing is outside camera field of view'
                return result
            half = min(width*.2, max(8., fx*region_radius_m/z))
            x1, x2 = max(0, int(u-half)), min(width, int(math.ceil(u+half)))
            # Optical-Z near edge of the horizontal search disk, not object Z.
            expected = max(.5, z-region_radius_m)
            result['measurements'].update(reference_u=u, nearest_region_depth_m=expected)
        else:
            x1, x2 = int(width*.2), int(width*.8)
        band = np.asarray(depth[int(height*.25):int(height*.75), x1:x2], dtype=float)
        valid = np.isfinite(band) & (band >= .2) & (band <= 20.)
        fraction = float(valid.mean()) if valid.size else 0.
        result['measurements'].update(valid_fraction=fraction, band=[x1,int(height*.25),x2,int(height*.75)])
        if fraction < .4:
            result['reason'] = 'insufficient valid depth in the inspection band'
            return result
        values = band[valid]
        near = float((values < .5).mean())
        hidden = float((values < expected-.3).mean()) if expected is not None else 0.
        result['measurements'].update(near_barrier_fraction=near, before_region_fraction=hidden,
                                      depth_median_m=float(np.median(values)))
        result['camera_usable'] = True
        result['occluded'] = near >= .9 or hidden >= .9
        result['reason'] = ('inspection band fully blocked by measured near depth' if result['occluded'] else
                            'usable depth band; visibility proxy only, not target absence')
        return result
    except (TypeError, ValueError, OverflowError):
        return result
