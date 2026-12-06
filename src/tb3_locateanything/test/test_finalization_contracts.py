"""Finalization development callback tests; these are not Gazebo acceptance."""
import copy,json,math
from dataclasses import replace
from types import SimpleNamespace,MethodType
import numpy as np
import pytest
from std_msgs.msg import String
from rclpy.time import Time
import tf2_ros
from test_observation_node import node,SECOND,event,camera_info,grid,lookup
from test_semantic_search_node import semantic,context
from test_visual_memory_node import node as capture_node,depth_capture_inputs,transform
from test_temporal_memory import observation,entity,vacancy
from test_repair_identity_contracts import fragmented_stationary_memory
from tb3_locateanything.temporal_memory import TemporalMemory
from tb3_locateanything.support_assessment import assess_support,INSUFFICIENT_EVIDENCE
from tb3_query.evidence_availability import EvidenceUnavailable


def test_catalog_busy_ready_preserves_pending_and_fixed_deadline(semantic):
    semantic._semantic_context_cb(context());semantic._tick()
    request=semantic.request_pub.records[-1]
    for i in range(6):
        semantic.now_ns=int((100+i*.4)*SECOND)
        semantic.memory['catalog_pending']=i%2
        semantic._tick()
        assert semantic.request_pub.records[-1]==request
        assert semantic.state.total_attempts==0
    semantic.now_ns=103*SECOND+1;semantic._tick()
    assert semantic.request_pub.records[-1]['retire_request_id']==request['request_id']
    semantic._tick()
    assert semantic.state.sequence==1
    event(semantic.state,request,'canceled',104)
    assert semantic.state.retiring is None


@pytest.mark.parametrize('change',['cancel','epoch','occurrence','phase'])
def test_busy_does_not_mask_real_invalidation(semantic,change):
    message=context(started_stamp_ns=99*SECOND)
    semantic._semantic_context_cb(message);semantic._tick()
    request=semantic.request_pub.records[-1];semantic.memory['catalog_pending']=1
    if change=='cancel':semantic._command_cb(String(data='cancel'))
    elif change=='epoch':semantic.now_ns=SECOND;semantic._tick()
    else:
        raw=json.loads(message.data)
        if change=='phase':raw['started_stamp_ns']=100*SECOND
        else:raw['reference']['occurrence_id']='new_occurrence'
        semantic._semantic_context_cb(String(data=json.dumps(raw)))
    assert semantic.request_pub.records[-1]['retire_request_id']==request['request_id']
    assert semantic.state.current(semantic.now_ns) is None
    event(semantic.state,request,'canceled',semantic.now_ns/SECOND)
    assert not semantic.state.active and not semantic.state.retiring


def test_canonical_graph_inherits_third_party_constraints_and_undo():
    m,a,b=fragmented_stationary_memory()
    c=entity(m,start=20,position=(8,8),descriptor=(0,1,0),category='person')
    m.entities[b].cannot_link=[c];m.entities[c].cannot_link=[b]
    for key in (a,b):
        m.entities[key].ambiguity_group=[a,b];m.entities[key].continuity_status='ambiguous'
    before=m._graph_checkpoint()
    out=m.finalize_view('v6');assert len(out)==1
    assert m.entities[a].cannot_link==[c] and m.entities[c].cannot_link==[a]
    assert m.entities[a].ambiguity_group==[] and m.entities[a].continuity_status=='observed'
    assert all(m._observation_entities[oid]==a for oid in m.occurrences['occurrence_1'].observation_ids)
    m.undo_stationary_consolidation(m.version)
    assert m._graph_checkpoint()==before


def test_canonical_self_conflict_and_cycle_fail_without_erasing_evidence():
    m,a,b=fragmented_stationary_memory();before=m._graph_checkpoint()
    m.entities[a].cannot_link=[b];m.entities[b].merged_into=a
    with pytest.raises(ValueError,match='self cannot-link'):m._canonicalize_graph()
    m._restore_graph(before);m.entities[a].merged_into=b;m.entities[b].merged_into=a
    with pytest.raises(ValueError,match='cyclic'):m._resolve(a)


def test_independent_uncertainty_survives_duplicate_merge():
    m,a,b=fragmented_stationary_memory()
    m.entities[a].continuity_status='ambiguous'
    m.entities[a].continuity_reasons=[dict(kind='unresolved_occluded_swap',reason='separate evidence')]
    assert m.finalize_view('v6')
    assert m.entities[a].continuity_status=='ambiguous'


def test_missing_visibility_is_not_stationary_and_current_track_stays_usable():
    points=tuple((x,y,z) for x in (-.3,0,.3) for y in (-.3,0,.3) for z in (1.,1.3))
    assert assess_support(points,points).state==INSUFFICIENT_EVIDENCE
    m=TemporalMemory();old=entity(m);new=entity(m,start=10,position=(2,0))
    assert m.current(old)['location_status']=='current'
    assert m.current(new)['predecessor_status']=='UNKNOWN' and m.current(new)['current_track_supported']
    assert m.current(old)['position']==[0.,0.]


def test_measured_attribute_contradiction_not_deleted_by_good_appearance():
    m=TemporalMemory(defer_relocations=True);old=entity(m,measured_attributes={'color':'green'});vacancy(m,old)
    candidate=m.ingest(observation(10,(2,0),measured_attributes={'color':'green'})).entity_id
    m.ingest(observation(11,(2,0),measured_attributes={'color':'green'}))
    # Immutable negative observation kept in the same spatial episode.
    m.ingest(observation(12,(2,0),measured_attributes={'color':'blue'}))
    evidence=m._appearance_assessment(m.entities[candidate],m.entities[old])
    assert evidence['contradicted']
    assert not m.finalize_view('v12')


def exact_buffer():
    def single(target,source,when):
        value=transform(when.nanoseconds/SECOND if when.nanoseconds else 100)
        value.header.frame_id=target;value.child_frame_id=source
        return value
    def full(**kw):return single(kw['target_frame'],kw['source_frame'],kw['target_time'])
    return SimpleNamespace(lookup_transform=single,lookup_transform_full=full)


def test_actual_capture_typed_pair_and_original_stamp_probe(capture_node):
    n=capture_node;depth_capture_inputs(n);n.tf_buffer=exact_buffer()
    n._capture()  # Actual callback establishes correct image-time chain.
    original=n.tf_buffer.lookup_transform
    def fault(target,source,when):
        if (target,source)==('odom','camera_optical') and when.nanoseconds:
            raise tf2_ros.ExtrapolationException('controlled exact exposure gap')
        return original(target,source,when)
    n.tf_buffer.lookup_transform=fault
    with pytest.raises(EvidenceUnavailable) as caught:n._capture()
    e=caught.value.evidence
    assert (e.target_frame,e.source_frame,e.requested_stamp_ns,e.purpose)==('odom','camera_optical',int(99.8*SECOND),'capture_camera_to_odom')
    assert e.recoverable and not n._capture_tf_probe()['available']
    assert n._current_projection('odom')  # Projection success does not cure exact camera TF.
    n.tf_buffer.lookup_transform=original
    probe=n._capture_tf_probe();assert probe['available'] and probe['evidence']['requested_stamp_ns']==int(99.8*SECOND)


def test_capture_unknown_frame_is_not_transient(capture_node):
    n=capture_node;depth_capture_inputs(n);n.tf_buffer=exact_buffer()
    def missing(*args,**kw):raise tf2_ros.LookupException('missing publisher')
    n.tf_buffer.lookup_transform_full=missing
    with pytest.raises(EvidenceUnavailable) as caught:n._capture()
    assert not caught.value.evidence.recoverable


@pytest.mark.parametrize('concrete',[False,True])
def test_real_producer_to_capture_perception_and_coverage(semantic,capture_node,tmp_path,concrete):
    from tb3_locateanything.semantic_query_bridge import SemanticQueryBridge
    from tb3_locateanything.geometry import Transform3D,Vector3,Quaternion
    from tb3_locateanything.locateanything_node import stamp_ns
    from test_visual_memory_node import BOX
    n=capture_node;depth_capture_inputs(n);n.tf_buffer=exact_buffer()
    raw=json.loads(context(started_stamp_ns=99*SECOND,
        **(dict(pending_ids=['candidate_0']) if concrete else {})).data)
    semantic._semantic_context_cb(String(data=json.dumps(raw)));semantic._tick()
    request=semantic.request_pub.records[-1]
    assert request['track_id']=='candidate_0' if concrete else request['track_id'].startswith('semantic:')
    n.p['final_project']=True;n.final_search_context=copy.deepcopy(raw)
    n._reset_observation_capture();n._publish_memory=lambda:None
    n.p['evidence_dir']=str(tmp_path)
    n.capture_event_pub=SimpleNamespace(publish=semantic._capture_event_cb)
    n.final_perception_pub=SimpleNamespace(publish=semantic._semantic_perception_cb)
    # Actual RGB-D capture, frozen context, ordinary frame at same XY looking away.
    n.now_ns=100*SECOND
    snapshot=n._capture();snapshot['odom_pose']=(12.,20.,math.pi)
    snapshot['final_map_projection']=Transform3D(Vector3(0,0,0),Quaternion(0,0,0,1))
    snapshot['camera_to_odom']=Transform3D(Vector3(0,0,-2),Quaternion(0,0,0,1))
    snapshot['image'].header.stamp=Time(nanoseconds=int(100.1*SECOND)).to_msg()
    wrong=n.memory.add_view(snapshot,int(100.1*SECOND),12.,20.,math.pi,dedicated_capture=True)
    semantic.now_ns=n.now_ns=int(100.2*SECOND)
    SemanticQueryBridge._final_perception_complete(n,wrong)
    assert semantic.semantic_status_pub.records[-1]['state']=='coverage_not_admitted'
    assert semantic.semantic_status_pub.records[-1]['request_id'] is None
    # No admission means no successful inspected pose or permanent XY veto.
    semantic._event_cb(String(data=json.dumps({**request,'event':'dispatched'})))
    semantic._event_cb(String(data=json.dumps({**request,'event':'succeeded'})))
    capture=semantic.state.capture_request(semantic.now_ns,0)
    semantic.now_ns=n.now_ns=int(101.3*SECOND)
    n._observation_capture_cb(String(data=json.dumps(capture)))
    fresh=copy.deepcopy(snapshot)
    fresh['image'].header.stamp=Time(nanoseconds=int(101.1*SECOND)).to_msg()
    fresh['metadata']['image_stamp_ns']=int(101.1*SECOND)
    fresh['metadata']['depth_stamp_ns']=int(101.1*SECOND)
    fresh['odom_pose']=(12.,20.,0.)
    # Reference is now centered at two metres in the optical frame.
    fresh['camera_to_odom']=Transform3D(Vector3(12,20,-2),Quaternion(0,0,0,1))
    n._capture=lambda:fresh
    assert n._observe_dedicated()
    view,_=n.catalog_queue[-1]
    SemanticQueryBridge._final_perception_complete(n,view)
    admission=semantic.semantic_status_pub.records[-1]
    assert admission['state']=='coverage_admitted' and admission['request_id']==request['request_id']
    record=semantic.state.records[request['request_id']]
    assert record['capture_outcome']=='stored' and record['coverage_outcome']=='admitted'
    assert record['inspected_stamp_ns']==view.stamp_ns and semantic.state.total_attempts==1
    sensors=json.loads((tmp_path/(view.view_id+'_sensors.json')).read_text())
    assert sensors['observation_capture']['request_id']==request['request_id']
    assert sensors['final_search_context']==raw and (tmp_path/sensors['depth_file']).exists()
    # The same-XY pair still cannot create independent class confirmation.
    n.memory.confirm_classes=True
    a=n.memory.remember(wrong,'chair',BOX,13.,20.)
    n.memory.remember(view,'chair',BOX,13.,20.)
    assert not a.confirmed


def test_success_without_capture_is_retryable_without_budget_reset(semantic,capture_node):
    from test_observation_capture import offer
    n=capture_node;depth_capture_inputs(n);n._reset_observation_capture()
    semantic._semantic_context_cb(context(started_stamp_ns=99*SECOND));semantic._tick()
    request=semantic.request_pub.records[-1]
    semantic._event_cb(String(data=json.dumps({**request,'event':'dispatched'})))
    semantic._event_cb(String(data=json.dumps({**request,'event':'succeeded'})))
    first_dispatch=semantic.state.first_dispatch_ns
    n.p['final_project']=True;n.final_search_context=copy.deepcopy(semantic._semantic_context_envelope)
    n.capture_event_pub=SimpleNamespace(publish=semantic._capture_event_cb)
    capture=semantic.state.capture_request(semantic.now_ns,0)
    n._observation_capture_cb(String(data=json.dumps(capture)))
    n._capture=lambda:(_ for _ in ()).throw(ValueError('missing synchronized depth'))
    n.now_ns=101*SECOND;assert n._observe_dedicated()
    n.now_ns=106*SECOND;assert not n._observe_dedicated()
    record=semantic.state.records[request['request_id']]
    assert record['capture_outcome']=='timeout' and 'inspected_pose_odom' not in record
    assert semantic.state.ready(request['track_id'],106*SECOND)
    next_request=semantic.state.offer(request['track_id'],(request['x'],request['y'],request['yaw']),record['odom_xy'],106*SECOND)
    event(semantic.state,next_request,'dispatched',106)
    assert semantic.state.total_attempts==2 and semantic.state.first_dispatch_ns==first_dispatch


def test_capture_context_A_late_result_rejected_and_new_B_admitted(semantic,capture_node):
    from tb3_locateanything.semantic_query_bridge import SemanticQueryBridge
    from tb3_locateanything.geometry import Transform3D,Vector3,Quaternion
    n=capture_node;depth_capture_inputs(n);n.tf_buffer=exact_buffer()
    a=json.loads(context(started_stamp_ns=99*SECOND).data)
    n.p['final_project']=True;n.final_search_context=copy.deepcopy(a)
    snapshot=n._capture();snapshot['odom_pose']=(12.,20.,0.)
    snapshot['final_map_projection']=Transform3D(Vector3(0,0,0),Quaternion(0,0,0,1))
    snapshot['camera_to_odom']=Transform3D(Vector3(12,20,-2),Quaternion(0,0,0,1))
    old=n.memory.add_view(snapshot,int(100.1*SECOND),12.,20.,0.,dedicated_capture=True)
    b=copy.deepcopy(a);b['geometry_version']=1
    n.final_search_context=b;semantic.now_ns=100*SECOND
    semantic._semantic_context_cb(String(data=json.dumps(b)))
    n.final_perception_pub=SimpleNamespace(publish=semantic._semantic_perception_cb)
    semantic.now_ns=n.now_ns=int(100.2*SECOND)
    SemanticQueryBridge._final_perception_complete(n,old)
    assert not semantic.semantic_planner.coverage.views
    new=copy.deepcopy(snapshot);new['final_search_context']=copy.deepcopy(b)
    view=n.memory.add_view(new,int(100.15*SECOND),12.,20.,0.,dedicated_capture=True)
    SemanticQueryBridge._final_perception_complete(n,view)
    assert len(semantic.semantic_planner.coverage.views)==1
    assert semantic.semantic_planner.coverage.views[0]['observation_id']==view.view_id


def test_task_tf_probe_stays_on_returned_failure_while_inventory_advances(capture_node):
    from tb3_query.task_spec import parse_task
    n=capture_node;depth_capture_inputs(n);n.tf_buffer=exact_buffer();n._capture()
    original=n.tf_buffer.lookup_transform
    def fault(target,source,when):
        if (target,source)==('odom','camera_optical') and when.nanoseconds:
            raise tf2_ros.ExtrapolationException('controlled publisher gap')
        return original(target,source,when)
    n.tf_buffer.lookup_transform=fault
    with pytest.raises(EvidenceUnavailable) as caught:n._capture()
    initial=caught.value.evidence
    n.pending=dict(task_spec=parse_task('go to chair',task_id='pinned_pair'),retained_token='token-1',command='go to chair')
    n.result_pub=SimpleNamespace(publish=lambda m:None)
    from tb3_locateanything.semantic_query_bridge import SemanticQueryBridge
    SemanticQueryBridge._final_reply(n,'EVIDENCE_UNAVAILABLE','camera gap',unavailable=initial)
    with pytest.raises(EvidenceUnavailable):
        n._capture_lookup('odom','camera_optical',int(99.9*SECOND),'capture_camera_to_odom')
    assert n._capture_tf_failure.requested_stamp_ns!=initial.requested_stamp_ns
    n.tf_buffer.lookup_transform=original
    probe=n._capture_tf_probe()
    assert probe['available']
    assert probe['evidence']['requested_stamp_ns']==initial.requested_stamp_ns
    assert probe['evidence']['purpose']==initial.purpose
