"""Immutable semantic evidence contracts, independent of ROS and model APIs.

Coordinates are measured RGB-D support representatives, not exact centers.
Evidence states are logical judgments, never calibrated probabilities. Adapters
must populate these records from sensor/identity checks, never request history.
"""
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Optional, Tuple

from .task_spec import canonical_category


class EvidenceState(str, Enum):
    SUPPORTED = 'SUPPORTED'
    CONTRADICTED = 'CONTRADICTED'
    UNKNOWN = 'UNKNOWN'


SUPPORTED = EvidenceState.SUPPORTED
CONTRADICTED = EvidenceState.CONTRADICTED
UNKNOWN = EvidenceState.UNKNOWN
TRUSTED_ATTRIBUTE_SOURCES = frozenset(('rgbd_palette', 'visual_attribute'))


@dataclass(frozen=True)
class ConstraintEvidence:
    constraint: str
    state: EvidenceState
    expected: str = ''
    observed: str = ''
    entity_id: str = ''
    occurrence_id: str = ''
    observation_ids: Tuple[str, ...] = ()
    stamp_ns: int = 0
    map_epoch: int = 0
    task_revision: int = 0
    memory_version: int = 0
    geometry_version: int = 0
    source_kind: str = 'unknown'
    reason: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'state', EvidenceState(self.state))
        object.__setattr__(self, 'observation_ids', tuple(self.observation_ids))
        if not self.constraint:
            raise ValueError('evidence constraint must be named')


@dataclass(frozen=True)
class ObjectSnapshot:
    entity_id: str
    occurrence_id: str
    category: str
    position: Tuple[float, float]
    confirmed: bool = True
    identity_status: str = 'accepted'
    location_status: str = 'current'
    geometry_valid: bool = True
    uncertainty_m: float = 0.
    attribute_evidence: Tuple[ConstraintEvidence, ...] = ()
    aliases: Tuple[str, ...] = ()
    observation_ids: Tuple[str, ...] = ()
    image_ids: Tuple[str, ...] = ()
    stamp_ns: int = 0
    map_epoch: int = 0
    evidence_version: int = 0
    geometry_version: int = 0
    occurrence_version: int = 0

    def __post_init__(self):
        xy = tuple(float(v) for v in self.position)
        if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
            raise ValueError('position requires finite support XY')
        if not math.isfinite(self.uncertainty_m) or self.uncertainty_m < 0:
            raise ValueError('uncertainty must be a finite nonnegative radial bound')
        if not self.entity_id or not self.occurrence_id:
            raise ValueError('entity and occurrence IDs are required')
        if any(not isinstance(e, ConstraintEvidence) for e in self.attribute_evidence):
            raise ValueError('attribute evidence must be typed')
        object.__setattr__(self, 'position', xy)
        object.__setattr__(self, 'category', canonical_category(self.category))
        for name in ('attribute_evidence', 'aliases', 'observation_ids', 'image_ids'):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True)
class HistoricalRelation:
    subject: ObjectSnapshot
    reference: ObjectSnapshot
    start_ns: int
    end_ns: int
    relation: str = 'near'
    state: EvidenceState = SUPPORTED
    distance_m: Optional[float] = None
    uncertainty_m: float = 0.
    version: int = 0
    observation_ids: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.start_ns < 0 or self.end_ns < self.start_ns:
            raise ValueError('history needs a valid co-temporal interval')
        if self.subject.map_epoch != self.reference.map_epoch:
            raise ValueError('historical endpoints must share a map epoch')
        if self.relation != 'near':
            raise ValueError('only near history is supported')
        if self.distance_m is not None and (not math.isfinite(self.distance_m) or self.distance_m < 0):
            raise ValueError('historical distance must be finite and nonnegative')
        if not math.isfinite(self.uncertainty_m) or self.uncertainty_m < 0:
            raise ValueError('historical uncertainty must be finite and nonnegative')
        object.__setattr__(self, 'state', EvidenceState(self.state))
        object.__setattr__(self, 'observation_ids', tuple(self.observation_ids))


@dataclass(frozen=True)
class MemorySnapshot:
    objects: Tuple[ObjectSnapshot, ...]
    map_epoch: int = 0
    memory_version: int = 0
    geometry_version: int = 0
    stamp_ns: int = 0
    robot_position: Tuple[float, float] = (0., 0.)
    history: Tuple[HistoricalRelation, ...] = ()
    odom_projection: Tuple[float, ...] = ()
    odom_frame: str = 'odom'
    association_needs: tuple = ()

    def __post_init__(self):
        objects = tuple(self.objects)
        if any(not isinstance(o, ObjectSnapshot) for o in objects):
            raise ValueError('snapshot objects must be typed')
        current = [o.entity_id for o in objects
                   if o.identity_status in ('accepted','current_track_only') and o.location_status == 'current']
        if len(current) != len(set(current)):
            raise ValueError('one accepted current occurrence per entity is required')
        if len({o.occurrence_id for o in objects}) != len(objects):
            raise ValueError('occurrence IDs must be unique')
        xy = tuple(float(v) for v in self.robot_position)
        if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
            raise ValueError('robot position must be finite XY')
        if any(not isinstance(h, HistoricalRelation) for h in self.history):
            raise ValueError('history records must be typed')
        object.__setattr__(self, 'objects', objects)
        object.__setattr__(self, 'robot_position', xy)
        object.__setattr__(self, 'history', tuple(self.history))
        projection=tuple(self.odom_projection)
        if len(projection) not in (0,3,7) or any(type(v) not in (float,int) or not math.isfinite(v) for v in projection):
            raise ValueError('odom projection requires finite planar tx,ty,yaw or xyz+xyzw')
        if not isinstance(self.odom_frame,str) or not self.odom_frame:
            raise ValueError('odometry frame is required')
        object.__setattr__(self,'odom_projection',projection)
        needs=tuple(self.association_needs)
        if len(needs)>64 or any(not isinstance(n,dict) or n.get('kind') not in ('vacancy','comparable_view')
                or n.get('map_epoch')!=self.map_epoch or not all(isinstance(n.get(k),str)
                    for k in ('need_id','old_entity_id','old_occurrence_id','candidate_entity_id',
                              'candidate_occurrence_id','source_observation_id')) for n in needs):
            raise ValueError('invalid bounded association needs')
        object.__setattr__(self,'association_needs',needs)


def _projection_matrix(projection):
    if len(projection)==3:
        tx,ty,yaw=projection;c,s=math.cos(yaw),math.sin(yaw)
        return (tx,ty,0.),((c,-s,0.),(s,c,0.),(0.,0.,1.))
    if len(projection)!=7:raise ValueError('explicit odometry projection required')
    tx,ty,tz,x,y,z,w=projection
    if abs(x*x+y*y+z*z+w*w-1.)>1e-3:raise ValueError('unit projection quaternion required')
    return (tx,ty,tz),((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
        (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
        (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))


def project_xyz(point,projection,inverse=False):
    t,r=_projection_matrix(projection)
    if inverse:
        p=[point[i]-t[i] for i in range(3)]
        return tuple(sum(r[j][i]*p[j] for j in range(3)) for i in range(3))
    return tuple(t[i]+sum(r[i][j]*point[j] for j in range(3)) for i in range(3))


def project_xy(point,projection,inverse=False):
    # Semantic support representatives are projected from odom z=0. Use the
    # actual quaternion's XY block, including small roll/pitch, rather than
    # replacing it with yaw and mistaking numerical map tilt for object motion.
    t,r=_projection_matrix(projection);x,y=point
    a,b=r[0][:2];c,d=r[1][:2]
    if inverse:
        det=a*d-b*c
        if abs(det)<.9:raise ValueError('odometry projection is not approximately upright')
        x,y=x-t[0],y-t[1]
        return (d*x-b*y)/det,(-c*x+a*y)/det
    return t[0]+a*x+b*y,t[1]+c*x+d*y


def original_robot_reference(task,snapshot):
    if task.robot_origin is None:return snapshot.robot_position
    if task.robot_origin_frame=='map':return task.robot_origin
    if task.robot_origin_frame!=snapshot.odom_frame:
        raise ValueError('original robot reference belongs to another odometry frame')
    return project_xy(task.robot_origin,snapshot.odom_projection)


def identity_matches(role, obj):
    return role.object_id is None or role.object_id in (obj.entity_id, *obj.aliases)


def role_relevant(role, obj):
    """Pending matching classes matter; unrelated classes do not block tasks."""
    return identity_matches(role, obj) and (role.category is None or role.category == obj.category)


def _attribute_state(name, expected, obj, snapshot):
    applicable = []
    for proof in obj.attribute_evidence:
        if proof.constraint.split(':', 1)[0].split('.')[-1] != name:
            continue
        if (proof.source_kind not in TRUSTED_ATTRIBUTE_SOURCES or not proof.observation_ids or proof.stamp_ns <= 0
                or proof.map_epoch != obj.map_epoch
                or (proof.entity_id and proof.entity_id != obj.entity_id)
                or (proof.occurrence_id and proof.occurrence_id != obj.occurrence_id)
                or (snapshot.stamp_ns and proof.stamp_ns > snapshot.stamp_ns)):
            continue
        if proof.state == SUPPORTED and proof.observed:
            applicable.append((SUPPORTED if proof.observed == expected else CONTRADICTED, proof))
        elif proof.expected == expected:
            applicable.append((proof.state, proof))
    if not applicable:
        return UNKNOWN, (), 'no independent usable attribute evidence'
    # A supported incompatible observation vetoes a positive model proposal.
    if any(state == CONTRADICTED for state, _ in applicable):
        state = CONTRADICTED
    elif any(state == SUPPORTED for state, _ in applicable):
        state = SUPPORTED
    else:
        state = UNKNOWN
    sources = tuple(sorted({oid for _, proof in applicable for oid in proof.observation_ids}))
    return state, sources, 'independent visual attribute evidence; request text excluded'


def geometry_supported(obj, snapshot, *, historical=False):
    """Only measured same-epoch geometry existing at the snapshot can rank."""
    return bool(obj.geometry_valid and obj.map_epoch == snapshot.map_epoch
                and obj.observation_ids and obj.stamp_ns > 0
                and (not snapshot.stamp_ns or obj.stamp_ns <= snapshot.stamp_ns)
                and (historical or obj.location_status == 'current'))


def evaluate_object(role, obj, task, snapshot, *, role_name='target', historical=False):
    """Evaluate each requested constraint plus mandatory execution safeguards."""
    def proof(name, state, expected='', observed='', ids=None, reason='', source='memory'):
        return ConstraintEvidence(role_name+'.'+name, state, expected, observed,
                                  obj.entity_id, obj.occurrence_id,
                                  tuple(obj.observation_ids if ids is None else ids), obj.stamp_ns,
                                  obj.map_epoch, task.task_revision, snapshot.memory_version,
                                  obj.geometry_version, source, reason)
    evidence = []
    if role.object_id is not None:
        evidence.append(proof('id', SUPPORTED if identity_matches(role, obj) else CONTRADICTED,
                              role.object_id, obj.entity_id))
    if role.category is not None:
        state = CONTRADICTED if obj.category != role.category else (SUPPORTED if obj.confirmed else UNKNOWN)
        evidence.append(proof('category', state, role.category, obj.category))
    else:
        evidence.append(proof('class_confirmation', SUPPORTED if obj.confirmed else UNKNOWN))
    identity_valid=(obj.identity_status=='accepted' or
        (task.identity_scope=='current_track' and obj.identity_status=='current_track_only'))
    evidence.append(proof('identity', SUPPORTED if identity_valid else UNKNOWN,
                          task.identity_scope, obj.identity_status,
                          reason='current spatial tracking and physical history have separate requirements'))
    valid_location = historical or obj.location_status == 'current'
    evidence.append(proof('location', SUPPORTED if valid_location else UNKNOWN,
                          'historical' if historical else 'current', obj.location_status))
    evidence.append(proof('geometry', SUPPORTED if geometry_supported(obj, snapshot, historical=historical) else UNKNOWN,
                          'valid same-epoch RGB-D support', str(obj.geometry_valid),
                          reason='support representative; not an exact object center', source='geometry'))
    for name, expected in role.attributes:
        state, ids, reason = _attribute_state(name, expected, obj, snapshot)
        evidence.append(proof(name, state, expected, ids=ids, reason=reason, source='visual_attribute'))
    return tuple(evidence)


def evidence_state(evidence):
    if any(item.state == CONTRADICTED for item in evidence):
        return CONTRADICTED
    return SUPPORTED if evidence and all(item.state == SUPPORTED for item in evidence) else UNKNOWN


def _object_dependency(obj):
    item = asdict(obj)
    item.pop('stamp_ns')  # heartbeat/current-time wrappers alone are not input changes
    proofs = []
    for evidence in obj.attribute_evidence:
        if evidence.source_kind not in TRUSTED_ATTRIBUTE_SOURCES:
            continue
        proof = asdict(evidence)
        proof.pop('memory_version')
        proof.pop('task_revision')
        proofs.append(proof)
    item['attribute_evidence'] = proofs
    return item


def task_evidence_signature(task, snapshot):
    """Task-specific dependencies, including pending targets, anchor and motion.

    Global memory serialization versions/heartbeat time are excluded. Actual
    geometry epoch/version, relevant observations/images, occurrence/appearance
    evidence, and robot pose for robot-relative ranking are included.
    """
    relevant = [o for o in snapshot.objects
                if role_relevant(task.target, o) or (task.temporal != 'past' and task.reference
                                                    and role_relevant(task.reference, o))]
    item = dict(task=asdict(task), map_epoch=snapshot.map_epoch,
                geometry_version=snapshot.geometry_version,
                objects=[_object_dependency(o) for o in sorted(relevant, key=lambda x: x.occurrence_id)])
    relevant_ids={o.entity_id for o in relevant}
    item['association_needs']=[n for n in snapshot.association_needs
        if n['old_entity_id'] in relevant_ids or n['candidate_entity_id'] in relevant_ids]
    if task.selection in ('nearest', 'farthest'):
        item['robot_position'] = task.robot_origin if task.robot_origin is not None else snapshot.robot_position
    if task.temporal == 'past':
        item['history'] = [asdict(h) for h in snapshot.history
                           if role_relevant(task.target, h.subject)
                           and role_relevant(task.reference, h.reference)]
    raw = json.dumps(item, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class SelectionCertificate:
    task_id: str
    task_revision: int
    entity_id: str
    occurrence_id: str
    map_epoch: int
    memory_version: int
    geometry_version: int
    occurrence_version: int
    evidence_version: int
    position: Tuple[float, float]
    observation_ids: Tuple[str, ...]
    constraints: Tuple[ConstraintEvidence, ...]
    dependency_signature: str
    reference_ids: Tuple[str, ...] = ()
    historical_occurrence_ids: Tuple[str, ...] = ()
    schema_version: int = 1

    def __post_init__(self):
        for name in ('position', 'observation_ids', 'constraints', 'reference_ids', 'historical_occurrence_ids'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.schema_version != 1 or evidence_state(self.constraints) != SUPPORTED:
            raise ValueError('certificate requires all constraint judgments to be supported')

    def to_dict(self):
        return asdict(self)


def make_certificate(task, snapshot, selected, constraints, *, reference_ids=(), historical_occurrence_ids=()):
    if selected.location_status != 'current' or not (selected.identity_status=='accepted' or
            (task.identity_scope=='current_track' and selected.identity_status=='current_track_only')):
        raise ValueError('only an accepted current occurrence can be selected')
    ids = tuple(sorted({oid for proof in constraints for oid in proof.observation_ids}))
    return SelectionCertificate(task.task_id, task.task_revision, selected.entity_id,
                                selected.occurrence_id, snapshot.map_epoch, snapshot.memory_version,
                                selected.geometry_version, selected.occurrence_version,
                                selected.evidence_version, selected.position, ids, tuple(constraints),
                                task_evidence_signature(task, snapshot), tuple(reference_ids),
                                tuple(historical_occurrence_ids))


def validate_certificate(certificate, task, snapshot):
    """Return (valid: bool, reason: str); caller must gate dispatch on the bool."""
    if not isinstance(certificate, SelectionCertificate):
        return False, 'selection certificate missing or untyped'
    if (certificate.task_id, certificate.task_revision) != (task.task_id, task.task_revision):
        return False, 'task ownership/revision changed'
    if certificate.map_epoch != snapshot.map_epoch:
        return False, 'map epoch changed'
    current = next((o for o in snapshot.objects if o.entity_id == certificate.entity_id
                    and o.occurrence_id == certificate.occurrence_id), None)
    if current is None or current.location_status != 'current' or not (current.identity_status=='accepted' or
            (task.identity_scope=='current_track' and current.identity_status=='current_track_only')):
        return False, 'selected identity/current occurrence unavailable'
    if (certificate.position != current.position
            or certificate.geometry_version != current.geometry_version
            or certificate.occurrence_version != current.occurrence_version
            or certificate.evidence_version != current.evidence_version):
        return False, 'certified selected geometry/evidence does not match current occurrence'
    if certificate.dependency_signature != task_evidence_signature(task, snapshot):
        return False, 'task-relevant evidence or geometry changed; reevaluation required'
    return True, 'certificate dependencies are unchanged'
