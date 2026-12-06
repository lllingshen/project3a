"""Strict JSON boundary for semantic snapshots and selection certificates.

Typed decoding is structural validation, not an authenticity assertion. The
runtime must receive records from its evidence adapter and re-resolve against
its current snapshot before dispatch. No missing validity/provenance fields are
filled with optimistic dataclass defaults.
"""
from dataclasses import asdict, fields
import math
import re

from .evidence_contract import (ConstraintEvidence, EvidenceState, HistoricalRelation,
                                MemorySnapshot, ObjectSnapshot, SelectionCertificate)


MAX_ITEMS = 10000
MAX_TEXT = 4096


def _record(value, cls, *, optional_schema=False):
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(cls.__name__+' must be a JSON object')
    data = dict(value)
    if optional_schema and 'schema_version' in data:
        if type(data.pop('schema_version')) is not int or value['schema_version'] != 1:
            raise ValueError('unsupported snapshot schema version')
    expected = {f.name for f in fields(cls)}
    if set(data) != expected:
        raise ValueError(cls.__name__+' fields missing or unknown: '+str(sorted(set(data)^expected)))
    return data


def _text(value, name, *, empty=False):
    if not isinstance(value, str) or len(value) > MAX_TEXT or (not empty and not value.strip()):
        raise ValueError(name+' must be bounded nonempty text')
    return value


def _integer(value, name):
    if type(value) is not int or value < 0 or value > 2**63-1:
        raise ValueError(name+' must be a nonnegative signed-64-bit integer')
    return value


def _number(value, name, *, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(name+' must be a finite number')
    return float(value)


def _sequence(value, name):
    if not isinstance(value, (list, tuple)) or len(value) > MAX_ITEMS:
        raise ValueError(name+' must be a bounded JSON array')
    return value


def _ids(value, name):
    result = tuple(_text(x, name) for x in _sequence(value, name))
    if len(result) != len(set(result)):
        raise ValueError(name+' contains duplicate IDs')
    return result


def _xy(value, name):
    values = _sequence(value, name)
    if len(values) != 2:
        raise ValueError(name+' needs exactly two support coordinates')
    return tuple(_number(x, name) for x in values)


def _versions(data):
    for name in ('stamp_ns', 'map_epoch', 'task_revision', 'memory_version',
                 'geometry_version', 'evidence_version', 'occurrence_version',
                 'start_ns', 'end_ns', 'version'):
        if name in data:
            data[name] = _integer(data[name], name)


def _evidence(value):
    data = _record(value, ConstraintEvidence)
    for name in ('constraint', 'source_kind'):
        _text(data[name], name)
    for name in ('expected', 'observed', 'entity_id', 'occurrence_id', 'reason'):
        _text(data[name], name, empty=True)
    if not isinstance(data['state'], str):
        raise ValueError('evidence state must be text')
    data['state'] = EvidenceState(data['state'])
    data['observation_ids'] = _ids(data['observation_ids'], 'observation_ids')
    _versions(data)
    return ConstraintEvidence(**data)


def _object(value):
    data = _record(value, ObjectSnapshot)
    for name in ('entity_id', 'occurrence_id', 'category'):
        _text(data[name], name)
    for name in ('confirmed', 'geometry_valid'):
        if type(data[name]) is not bool:
            raise ValueError(name+' must be a JSON boolean')
    if data['identity_status'] not in ('accepted', 'unresolved', 'current_track_only'):
        raise ValueError('unknown identity_status')
    if data['location_status'] not in ('current', 'suspected_moved', 'vacated',
                                       'incompatible_epoch', 'historical'):
        raise ValueError('unknown location_status')
    data['position'] = _xy(data['position'], 'position')
    data['uncertainty_m'] = _number(data['uncertainty_m'], 'uncertainty_m', nonnegative=True)
    for name in ('aliases', 'observation_ids', 'image_ids'):
        data[name] = _ids(data[name], name)
    data['attribute_evidence'] = tuple(_evidence(x) for x in _sequence(data['attribute_evidence'], 'attribute_evidence'))
    _versions(data)
    return ObjectSnapshot(**data)


def _history(value):
    data = _record(value, HistoricalRelation)
    data['subject'], data['reference'] = _object(data['subject']), _object(data['reference'])
    _text(data['relation'], 'relation')
    if not isinstance(data['state'], str):
        raise ValueError('history state must be text')
    data['state'] = EvidenceState(data['state'])
    if data['distance_m'] is not None:
        data['distance_m'] = _number(data['distance_m'], 'distance_m', nonnegative=True)
    data['uncertainty_m'] = _number(data['uncertainty_m'], 'uncertainty_m', nonnegative=True)
    data['observation_ids'] = _ids(data['observation_ids'], 'observation_ids')
    _versions(data)
    return HistoricalRelation(**data)


def snapshot_from_dict(value):
    """Decode schema 1 or a complete dataclasses.asdict(MemorySnapshot)."""
    data = _record(value, MemorySnapshot, optional_schema=True)
    data['objects'] = tuple(_object(x) for x in _sequence(data['objects'], 'objects'))
    data['history'] = tuple(_history(x) for x in _sequence(data['history'], 'history'))
    data['robot_position'] = _xy(data['robot_position'], 'robot_position')
    data['odom_projection']=tuple(_number(v,'odom_projection') for v in _sequence(data['odom_projection'],'odom_projection'))
    _text(data['odom_frame'],'odom_frame')
    _versions(data)
    return MemorySnapshot(**data)


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, EvidenceState):
        return value.value
    return value


def snapshot_to_dict(snapshot):
    """Return a JSON-native schema-1 object, detached from the frozen snapshot."""
    if not isinstance(snapshot, MemorySnapshot):
        raise ValueError('expected a typed MemorySnapshot')
    data = _json_value(asdict(snapshot))
    data['schema_version'] = 1
    # Validate before publication as well as on the receiver boundary.
    snapshot_from_dict(data)
    return data


def certificate_from_dict(value):
    data = _record(value, SelectionCertificate)
    if type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError('unsupported certificate schema version')
    for name in ('task_id', 'entity_id', 'occurrence_id'):
        _text(data[name], name)
    signature = _text(data['dependency_signature'], 'dependency_signature')
    if not re.fullmatch('[a-f0-9]{64}', signature):
        raise ValueError('dependency_signature must be a SHA-256 digest')
    data['position'] = _xy(data['position'], 'position')
    for name in ('observation_ids', 'reference_ids', 'historical_occurrence_ids'):
        data[name] = _ids(data[name], name)
    if not data['observation_ids']:
        raise ValueError('certificate needs sensor observation provenance')
    data['constraints'] = tuple(_evidence(x) for x in _sequence(data['constraints'], 'constraints'))
    _versions(data)
    result = SelectionCertificate(**data)
    if any(p.task_revision != result.task_revision or p.map_epoch != result.map_epoch
           for p in result.constraints):
        raise ValueError('certificate constraint revision/epoch mismatch')
    if any(oid not in result.observation_ids for p in result.constraints for oid in p.observation_ids):
        raise ValueError('certificate omits constraint observation provenance')
    return result
