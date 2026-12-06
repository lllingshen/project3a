"""Production-chain and saved development regressions, not Gazebo acceptance."""
import copy,json
from pathlib import Path
from dataclasses import replace
from std_msgs.msg import String
from test_semantic_search_node import semantic,context
from test_observation_node import node
from tb3_locateanything.temporal_memory import TemporalMemory,Observation,Occurrence
from tb3_query.evidence_contract import ObjectSnapshot,MemorySnapshot,ConstraintEvidence,SUPPORTED
from tb3_query.task_spec import parse_task,ObjectSpec
from tb3_query.relation_resolver import resolve_task


def obj(eid,category,xy,color):
    return ObjectSnapshot(eid,'occ-'+eid,category,xy,aliases=(eid,),uncertainty_m=.04,
        observation_ids=('obs-'+eid,),image_ids=('view-'+eid,),stamp_ns=100,
        attribute_evidence=(ConstraintEvidence('color',SUPPORTED,observed=color,entity_id=eid,
            occurrence_id='occ-'+eid,source_kind='rgbd_palette',observation_ids=('obs-'+eid,),stamp_ns=100,map_epoch=0),))


def test_outside_near_resolver_candidate_cannot_leak_into_supplemental(semantic):
    snapshot=MemorySnapshot((obj('candidate_0','chair',(13.880034,20.),'white'),
                            obj('table_0','table',(12.,20.),'green')))
    result=resolve_task(parse_task('go to white chair near green table',task_id='task_1'),snapshot)
    assert result.action=='SEARCH' and result.candidate_ids==()
    assert any(e.constraint=='target.near' and e.state=='CONTRADICTED' for e in result.constraints)
    semantic._semantic_context_cb(context(pending_ids=list(result.candidate_ids),inspection_targets=[]))
    semantic._tick()
    assert 'candidate_0' not in semantic._pending()
    assert semantic.request_pub.records[-1]['track_id']=='semantic:task_1:0'
    assert not any(x.get('track_id')=='candidate_0' for x in semantic.state.records.values())


def test_missing_occurrence_owner_is_rejected_before_offer(semantic):
    semantic._semantic_context_cb(context(pending_ids=['candidate_0'],inspection_targets=[]))
    semantic._tick()
    assert not semantic.state.records
    assert 'candidate_not_authorized_by_resolver' in semantic.semantic_status_pub.records[-1]['detail']


def saved_motion():
    f=json.loads((Path(__file__).parent/'fixtures/original_support_small_motion.json').read_text())
    m=TemporalMemory();old=Occurrence(**f['old_occurrence']);m.occurrences[old.occurrence_id]=old
    m.observations={o['observation_id']:Observation(**o) for o in f['old_observations']}
    m._refresh_support_bank(old,rebuild=True)
    observations=[Observation(**o) for o in f['new_observations']]
    new=Occurrence('new-occurrence','new-entity',observations[0].position,observations[0].stamp_ns,observations[-1].stamp_ns,0)
    m.occurrences[new.occurrence_id]=new;m._freeze_motion_references(new)
    for o in observations:m.observations[o.observation_id]=o;new.observation_ids.append(o.observation_id)
    return m,old,new,f


def test_original_source_selected_before_fit_closes_saved_motion_gates():
    m,old,new,f=saved_motion();before=copy.deepcopy(old.position)
    assert new.motion_reference_ids[old.occurrence_id]==f['selected_reference']
    assert len(old.original_support_ids)<=4
    result=m._partial_motion_evidence(old,new,m._independent(new,appearance_eligible=True))
    assert result['supported'] and len(result['views'])==2
    assert [v['inliers'] for v in result['views']]==[30,28]
    assert all(v['required_inliers']==23 for v in result['views'])
    assert old.position==before


def test_original_source_is_frozen_not_reselected_for_a_better_fit():
    m,old,new,f=saved_motion();original=new.motion_reference_ids[old.occurrence_id]
    # A later, even cleaner-looking old frame cannot become the pre-candidate reference.
    prior=m.observations[original];late=replace(prior,observation_id='late',stamp_ns=new.first_seen_ns+1)
    m.observations['late']=late;old.observation_ids.append('late');m._refresh_support_bank(old,rebuild=True)
    m._freeze_motion_references(new)
    assert new.motion_reference_ids[old.occurrence_id]==original
    obs=m._independent(new,appearance_eligible=True)
    broken=replace(obs[0],provenance={**obs[0].provenance,'original_support_visibility':{}})
    assert not m._partial_motion_evidence(old,new,[broken,obs[1]])['supported']


def test_association_gap_requests_look_but_true_distinct_targets_still_ask():
    a=obj('old','table',(0,0),'green');b=obj('new','table',(.25,0),'green')
    need=dict(need_id='association:o:n:comparable_view',kind='comparable_view',old_entity_id='old',
        old_occurrence_id=a.occurrence_id,candidate_entity_id='new',candidate_occurrence_id=b.occurrence_id,
        source_observation_id='original',map_epoch=0,missing_gates=['old_site_geometry'])
    task=parse_task('go to green table',task_id='test')
    result=resolve_task(task,MemorySnapshot((a,b),association_needs=(need,)))
    assert result.action=='LOOK' and result.candidate_ids==('new',) and result.evidence_needs==(need,)
    assert resolve_task(task,MemorySnapshot((a,b))).action=='ASK'
    assert resolve_task(replace(task,target=ObjectSpec(category='table',object_id='new')),MemorySnapshot((a,b),association_needs=(need,))).action=='NAVIGATE'


def test_owned_empty_depth_view_consumes_only_independent_vacancy_evidence():
    import numpy as np
    from test_semantic_memory_bridge import FakeNode
    from test_temporal_memory import entity
    from tb3_locateanything.geometry import Vector3,Quaternion,Transform3D,CameraCalibration
    n=FakeNode();m=n.memory.temporal_memory;eid=entity(m)
    occurrence=m.occurrences[m.current(eid)['occurrence_id']]
    original=m.observations[occurrence.observation_ids[-1]]
    original=replace(original,provenance=dict(support_valid=True,crop_truncated=False,
        depth_stamp_ns=original.stamp_ns,camera_to_odom={'valid':True},odom_frame='odom'))
    m.observations[original.observation_id]=original
    need=dict(need_id='vacancy-test',kind='vacancy',old_entity_id=eid,
        old_occurrence_id=occurrence.occurrence_id,source_observation_id=original.observation_id,map_epoch=0)
    def empty(i,x):
        payload=dict(depth_m=np.full((100,100),4.),camera_to_odom=Transform3D(Vector3(0,0,0),Quaternion(0,0,0,1)),
            calibration=CameraCalibration(100,100,100,100,50,50,"camera_optical"),metadata=dict(depth_stamp_ns=i*10**9,
                localization_source='aligned_depth',observation_capture=dict(request_id='request-'+str(i),owner=dict(evidence_need=need))))
        view=n.memory.add_view(payload,i*10**9,x,0,0,dedicated_capture=True)
        n._final_before_catalog(view)
        return payload['association_evidence']
    first=empty(5,0.)
    assert first['consumed'] and first['gate_result']['source_observation_id']==original.observation_id
    assert not empty(6,0.)['consumed']
    assert empty(7,.4)['consumed'] and occurrence.status=='vacated'
    assert len(occurrence.observation_ids)==2  # No detection was needed or fabricated.


def test_measured_tall_support_can_choose_finite_farther_full_view():
    import math
    from test_pending_framing import selection
    from test_vertical_framing import model
    xyz=[(0.,-.1,.1),(0.,.1,1.2)]
    candidate=selection(model(yaw_tolerance=.1),xyz)
    assert candidate['vertical_framing']['arrival_tolerance_fits']
    assert 2.<math.hypot(*candidate['pose'][:2])<=3.01


def test_owned_duplicate_coverage_pose_is_attempted_not_completed(semantic):
    from test_semantic_search_node import _usable_event,SECOND
    semantic._semantic_context_cb(context())
    semantic._tick();request=semantic.request_pub.records[-1]
    record=semantic.state.records[request['request_id']]
    semantic._semantic_perception_cb(_usable_event())
    record.update(capture_outcome='stored',view_id='owned-duplicate')
    event=_usable_event(observation_id='owned-duplicate',pose_odom=[0.,0.,0.],
        observation_owner=dict(request_id=request['request_id'],owner=record['capture_owner']))
    semantic._semantic_perception_cb(event)
    assert record['coverage_outcome']=='not_admitted'
    assert record['captured_pose_odom']==(0.,0.,0.)
    assert 'inspected_pose_odom' not in record and 'evidence_outcome' not in record


def stationary_record():
    return TemporalMemory.restore(json.loads((Path(__file__).parent/'fixtures/stationary_original_support.json').read_text()),compatible_epoch=0)


def test_source_bound_static_fragments_merge_with_independent_views_not_motion():
    m=stationary_record();originals=copy.deepcopy(m.observations);position=m.occurrences['occurrence_0'].position
    first=m.finalize_view('saved-static-development')
    second=m.finalize_view('saved-static-development-2')
    assert {a.retired_entity_id for a in first+second}=={'entity_2','entity_3'}
    assert all(a.action=='stationary_consolidated' and a.entity_id=='entity_0' and a.occurrence_id=='occurrence_0' for a in first+second)
    assert m.occurrences['occurrence_0'].position==position and m.observations==originals
    assert not m.entities['entity_1'].merged_into
    for event in m.events:
        if event['kind']=='stationary_consolidated':
            rows=event['support_views']
            assert len({r['view_id'] for r in rows})>=2
            assert all(r['source_observation_id'] for r in rows)


def test_source_bound_static_merge_preserves_cannot_link_and_missing_depth():
    m=stationary_record();m.entities['entity_0'].cannot_link.append('entity_3')
    m.entities['entity_3'].cannot_link.append('entity_0');m.finalize_view('co-visible-control')
    assert not m.entities['entity_3'].merged_into
    m=stationary_record()
    for o in m.observations.values():
        for visibility in o.provenance.get('original_support_visibility',{}).values():visibility.pop('new_in_old',None)
    assert not m.finalize_view('missing-original-depth-control')


def test_arrival_bridge_preserves_resolver_association_owner_instead_of_old_entity():
    from types import SimpleNamespace
    from tb3_locateanything.semantic_query_bridge import SemanticQueryBridge
    old=obj('old','table',(0,0),'green');new=obj('new','table',(.25,0),'green')
    need=dict(need_id='association:old:new:comparable_view',kind='comparable_view',old_entity_id='old',
        old_occurrence_id=old.occurrence_id,candidate_entity_id='new',candidate_occurrence_id=new.occurrence_id,
        source_observation_id='original',map_epoch=0,missing_gates=['old_site_geometry'])
    snapshot=MemorySnapshot((old,new),association_needs=(need,))
    view=SimpleNamespace(payload={'final_catalog_complete':True},observations=[{'object_id':'new'}],view_id='fresh',stamp_ns=200)
    n=SemanticQueryBridge();n.pending=dict(task_spec=parse_task('go to green table',task_id='arrival'),
        query_pose=(0,0,0),final_fresh_view=view,verify_entity_id='old')
    n.p=dict(semantic_near_distance_m=1.5,relation_distance_margin_m=.15)
    n.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=200))
    n._check_query_motion=lambda:None;n._final_snapshot=lambda:snapshot;n._status=lambda *a,**kw:None
    n.memory=SimpleNamespace(temporal_memory=SimpleNamespace(observations={}))
    replies=[];n._final_reply=lambda *a,**kw:replies.append((a,kw))
    n._final_step_query()
    action,details=replies[-1]
    assert action[0]=='LOOK' and details['resolution'].candidate_ids==('new',)
    assert details['resolution'].evidence_needs==(need,)
