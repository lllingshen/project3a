"""Pure JSON-boundary tests; synthetic evidence, no ROS/model/navigation."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/tb3_query'))
from tb3_query.evidence_contract import ConstraintEvidence, ObjectSnapshot, MemorySnapshot, SUPPORTED
from tb3_query.task_spec import parse_task
from tb3_query.relation_resolver import resolve_task
from tb3_query.semantic_codec import snapshot_to_dict, snapshot_from_dict, certificate_from_dict


def snapshot():
    proof=ConstraintEvidence('color', SUPPORTED, observed='white', entity_id='chair_0',
        occurrence_id='chair_0@0', observation_ids=('color0',), stamp_ns=10, source_kind='rgbd_palette')
    item=ObjectSnapshot('chair_0','chair_0@0','chair',(1.,2.),
        attribute_evidence=(proof,), observation_ids=('view0',), image_ids=('image0',),stamp_ns=10)
    return MemorySnapshot((item,),stamp_ns=100)


def test_snapshot_roundtrip_and_copy_are_json_native():
    original=snapshot()
    encoded=snapshot_to_dict(original)
    assert encoded['schema_version']==1
    assert isinstance(encoded['objects'],list)
    assert snapshot_from_dict(json.loads(json.dumps(encoded)))==original
    assert snapshot_from_dict(asdict(original))==original
    encoded['objects'][0]['position'][0]=100
    assert original.objects[0].position==(1.,2.)


def test_certificate_roundtrip_from_actual_resolver():
    memory=snapshot()
    result=resolve_task(parse_task('go to white chair',task_id='unit'),memory)
    assert result.action=='NAVIGATE'
    assert certificate_from_dict(json.loads(json.dumps(result.certificate.to_dict())))==result.certificate


@pytest.mark.parametrize('field,value', [('map_epoch',True),('stamp_ns',-1),('geometry_version',1.5),
    ('robot_position',[True,0]),('robot_position',[float('nan'),0]),('schema_version',True),
    ('schema_version',2),('objects',{}),('unexpected',0)])
def test_malformed_snapshot_rejected(field,value):
    data=snapshot_to_dict(snapshot());data[field]=value
    with pytest.raises(ValueError): snapshot_from_dict(data)


@pytest.mark.parametrize('field,value', [('confirmed',1),('geometry_valid','yes'),
    ('identity_status','probably'),('location_status','guess'),('position',[1,2,3]),
    ('uncertainty_m',float('inf')),('uncertainty_m',-.1),('entity_id',''),
    ('observation_ids',['dup','dup']),('stamp_ns',True)])
def test_malformed_objects_rejected(field,value):
    data=snapshot_to_dict(snapshot());data['objects'][0][field]=value
    with pytest.raises(ValueError): snapshot_from_dict(data)


def test_missing_validity_field_is_not_replaced_with_optimistic_default():
    data=snapshot_to_dict(snapshot());del data['objects'][0]['confirmed']
    with pytest.raises(ValueError,match='missing or unknown'): snapshot_from_dict(data)


@pytest.mark.parametrize('field,value', [('state','PROBABLY'),('state',True),('observation_ids','view'),
    ('stamp_ns',1.1),('memory_version',-1),('constraint','')])
def test_malformed_attribute_proofs_rejected(field,value):
    data=snapshot_to_dict(snapshot());data['objects'][0]['attribute_evidence'][0][field]=value
    with pytest.raises(ValueError): snapshot_from_dict(data)


def certificate_dict():
    return resolve_task(parse_task('go to white chair',task_id='unit'),snapshot()).certificate.to_dict()


@pytest.mark.parametrize('field,value', [('task_revision',True),('schema_version',True),('position',[0,float('inf')]),
    ('dependency_signature','nope'),('observation_ids',[]),('entity_id',''),('constraints',[])])
def test_malformed_certificates_rejected(field,value):
    data=certificate_dict();data[field]=value
    with pytest.raises(ValueError): certificate_from_dict(data)


def test_certificate_constraints_cannot_claim_another_revision_or_hide_sources():
    data=certificate_dict();data['constraints'][0]['task_revision']=99
    with pytest.raises(ValueError,match='revision/epoch'): certificate_from_dict(data)
    data=certificate_dict();data['observation_ids']=('unrelated',)
    with pytest.raises(ValueError,match='provenance'): certificate_from_dict(data)


@pytest.mark.parametrize('value',[None,[],1,'snapshot'])
def test_non_object_rejected(value):
    with pytest.raises(ValueError): snapshot_from_dict(value)
    with pytest.raises(ValueError): certificate_from_dict(value)


def test_actual_historical_resolver_certificate_and_snapshot_roundtrip():
    from test_semantic_relations import historical_scene
    memory=historical_scene()
    restored=snapshot_from_dict(json.loads(json.dumps(snapshot_to_dict(memory))))
    assert restored==memory
    result=resolve_task(parse_task('go to white chair that was near green table',task_id='history'),restored)
    assert result.action=='NAVIGATE'
    assert certificate_from_dict(json.loads(json.dumps(result.certificate.to_dict())))==result.certificate
