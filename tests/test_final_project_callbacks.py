"""Production callback UNIT tests using ROS message types and fake action futures.

No executor, model, simulation, motion or real action server is run here.
"""
from concurrent.futures import Future
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

import pytest
pytest.importorskip('rclpy')
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'/name) for name in ('tb3_query','tb3_coordinator')]
from std_msgs.msg import String
from test_coordinator import coordinator, query
from tb3_coordinator.coordinator_node import Mode
from tb3_coordinator.final_project import FinalProjectMixin
from tb3_coordinator.retained_search import RetainedSearch, RetainedSearchMixin
from tb3_query.evidence_contract import ObjectSnapshot,MemorySnapshot,ConstraintEvidence,SUPPORTED
from tb3_query.semantic_codec import snapshot_to_dict
from tb3_query.relation_resolver import resolve_task

class Harness(FinalProjectMixin,RetainedSearchMixin):
    pass

def chair(identity,x,color='white'):
    proof=ConstraintEvidence('color',SUPPORTED,observed=color,entity_id=identity,
        occurrence_id=identity+'@0',stamp_ns=10,observation_ids=('color'+identity,),source_kind='rgbd_palette')
    return ObjectSnapshot(identity,identity+'@0','chair',(x,0.),attribute_evidence=(proof,),
        observation_ids=('view'+identity,),image_ids=('image'+identity,),stamp_ns=10)

@pytest.fixture
def final(monkeypatch):
    import tb3_coordinator.final_project as module
    base,forwarded,goals,exploration,status=coordinator()
    obj=Harness();obj.__dict__.update(base.__dict__)
    for name,value in list(obj.__dict__.items()):
        if isinstance(value,MethodType) and value.__self__ is base:
            setattr(obj,name,MethodType(value.__func__,obj))
    wall=[100.]
    monkeypatch.setattr(module.time,'monotonic',lambda:wall[0])
    # TaskSession's default clock was bound at import time; explicitly supply
    # the same fake wall clock while retaining the production class.
    session=module.TaskSession
    monkeypatch.setattr(module,'TaskSession',lambda *a,**kw:session(*a,clock=lambda:wall[0],**kw))
    obj._final_enabled=True
    obj._task=None;obj._final_certificate=None;obj._final_outstanding=set()
    obj._final_seen_requests=set();obj._final_after_idle=None;obj._final_query_signature=None
    obj._final_resolution=None;obj._final_context_started=0;obj._final_verify_entity=None
    obj._search=RetainedSearch(clock=lambda:wall[0],session_id='final-unit')
    obj._search_stop_reason=None;obj._search_goal_deadline=None;obj._search_retry_context=None
    obj._search_memory_wall=wall[0]
    snapshot=MemorySnapshot((chair('chair_0',1),),stamp_ns=100)
    obj._search_memory=dict(epoch=0,landmarks=[],views=[],semantic_snapshot=snapshot_to_dict(snapshot))
    requests=[];accepted=[];events=[];contexts=[]
    obj._search_request_pub=SimpleNamespace(publish=requests.append,get_subscription_count=lambda:1)
    obj._accepted_target_pub=SimpleNamespace(publish=accepted.append)
    obj._task_events=SimpleNamespace(publish=events.append)
    obj._semantic_context=SimpleNamespace(publish=contexts.append)
    obj._cmd_vel_pub=SimpleNamespace(publish=lambda _:None)
    params=dict(memory_classes=['chair','table','person'],search_budget_sec=240.,task_wall_budget_sec=420.,
        task_answer_budget_sec=60.,task_max_questions=3,task_max_looks=6,search_max_attempts=12,
        semantic_near_distance_m=1.5,semantic_search_mode='semantic')
    obj.get_parameter=lambda name:SimpleNamespace(value=params[name])
    return obj,wall,requests,accepted,events,goals,exploration

def start(h,text='go to white chair'):
    obj=h[0]
    obj._final_control(String(data=json.dumps(dict(action='request',task_id='task_1',task_revision=0,text=text))))
    handoff(h)

def handoff(h):
    obj,wall,*_=h
    obj._search_tick();obj._search_tick();wall[0]+=.31;obj._search_tick()

def response(obj,*,revision=None,token=None):
    snapshot=obj._final_snapshot_current()
    result=resolve_task(obj._task.spec,snapshot)
    outcome='selected' if result.action=='NAVIGATE' else result.action.lower()
    from tb3_query.evidence_contract import task_evidence_signature
    data=dict(task_v=1,task_id=obj._task.spec.task_id,
        task_revision=obj._task.spec.task_revision if revision is None else revision,
        token=obj._search.token if token is None else token,outcome=outcome,reason=result.reason,
        resolution=asdict(result),evidence_signature=task_evidence_signature(obj._task.spec,snapshot))
    if result.certificate:data['certificate']=result.certificate.to_dict()
    msg=query(obj._active_command,outcome=='selected');msg.status_message=json.dumps(data)
    msg.frame_id='map';msg.header=SimpleNamespace(frame_id='map')
    if result.certificate:
        msg.object_id=result.certificate.entity_id
        msg.position.x,msg.position.y=result.certificate.position
    return msg

def goal(obj):
    return String(data=json.dumps(dict(token=obj._search.token,outcome='goal',frame='map',stamp=[1,0],
        position=[.5,0.,0.],orientation=[0.,0.,0.,1.])))

def decoded(events):return [json.loads(e.data) for e in events]


def test_busy_plain_command_does_not_answer_or_replace_task(final):
    start(final);obj=final[0]
    before=obj._task.spec
    obj._search_user_command(String(data='chair_0'))
    assert obj._task.spec==before and decoded(final[4])[-1]['event']=='busy'

@pytest.mark.parametrize('change',['revision','token'])
def test_stale_result_does_not_select(final,change):
    start(final);obj=final[0]
    msg=response(obj,**({'revision':9} if change=='revision' else {'token':'old:1'}))
    obj._search_result_cb(msg)
    assert not final[3] and obj._task.state=='QUERY'


def test_expired_selected_callback_cannot_dispatch_before_tick(final):
    start(final);obj,wall=final[:2]
    wall[0]=341.
    obj._search_result_cb(response(obj))
    assert not final[3] and obj._task.state=='STOPPING'


def test_expired_adapter_callback_cannot_dispatch_before_tick(final):
    start(final);obj,wall=final[:2]
    obj._search_result_cb(response(obj));wall[0]=341.
    obj._search_goal_cb(goal(obj))
    assert not final[5] and obj._task.state=='STOPPING'


def test_cancel_waits_for_late_goal_acceptance_and_result(final):
    start(final);obj=final[0]
    obj._search_result_cb(response(obj))
    obj._final_outstanding.add('inflight')
    obj._final_stop('CANCELLED','operator')
    handoff(final)
    assert obj._task.state=='STOPPING' and not any(e['event']=='terminal' for e in decoded(final[4]))
    result=Future();canceled=[]
    handle=SimpleNamespace(accepted=True,goal_id=SimpleNamespace(uuid=[4]*16),get_result_async=lambda:result,cancel_goal_async=lambda:canceled.append(True))
    sent=Future();sent.set_result(handle)
    obj._final_nav_goal_response(sent,obj._command_id,'inflight')
    assert canceled and 'inflight' in obj._final_outstanding
    handoff(final);assert obj._task.state=='STOPPING'
    result.set_result(SimpleNamespace(status=5));handoff(final)
    assert obj._task.state=='CANCELLED'
    assert decoded(final[4])[-1]['nav2_idle_confirmed']


def test_accepted_goal_result_channel_failure_keeps_unresolved_ownership(final):
    start(final);obj=final[0]
    obj._search_result_cb(response(obj));obj._final_outstanding.add('accepted')
    def broken():raise RuntimeError('result transport down')
    handle=SimpleNamespace(accepted=True,get_result_async=broken,cancel_goal_async=lambda:None)
    sent=Future();sent.set_result(handle)
    obj._final_nav_goal_response(sent,obj._command_id,'accepted')
    assert obj._task.state=='STOPPING' and 'accepted' in obj._final_outstanding
    handoff(final)
    assert obj._task.state=='STOPPING' and not any(e['event']=='terminal' for e in decoded(final[4]))


def test_nav2_success_requires_fresh_verification_not_verified_terminal(final):
    start(final);obj=final[0]
    obj._search_result_cb(response(obj));obj._final_outstanding.add('goal')
    done=Future();done.set_result(SimpleNamespace(status=4))
    obj._final_nav_result(done,obj._command_id,'goal')
    assert obj._task.state=='VERIFY' and obj._final_verify_entity=='chair_0'
    assert not any(e['event']=='terminal' for e in decoded(final[4]))
    handoff(final)
    sent=json.loads(final[2][-1].data)
    assert sent['verify_entity_id']=='chair_0'


def test_stale_answer_after_evidence_change_does_not_refine_or_navigate(final):
    obj=final[0]
    snapshot=MemorySnapshot((chair('chair_0',1),chair('chair_1',2)),stamp_ns=100)
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(snapshot)
    start(final);obj._search_result_cb(response(obj));handoff(final)
    assert obj._task.state=='ASK'
    question=obj._task.question
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(replace(snapshot,geometry_version=1,
        objects=(replace(snapshot.objects[0],position=(4.,0.)),snapshot.objects[1])))
    obj._final_control(String(data=json.dumps(dict(action='answer',task_id='task_1',task_revision=0,
        question_id=question['question_id'],candidate_id='chair_0'))))
    assert obj._task.spec.task_revision==0 and obj._task.spec.target.object_id is None
    assert obj._task.state=='QUERY' and not final[3] and not final[5]


@pytest.mark.parametrize('field,value',[('identity','wrong_target'),('x',999.),('x',float('nan')),
                                       ('frame','odom')])
def test_mismatched_transport_cannot_use_valid_certificate(final,field,value):
    start(final);obj=final[0];msg=response(obj)
    if field=='identity':msg.object_id=value
    elif field=='x':msg.position.x=value
    else:msg.frame_id=value
    obj._search_result_cb(msg)
    assert obj._task.state=='STOPPING' and not final[3] and not final[5]


def test_expiry_during_requery_handoff_cannot_publish_another_query(final):
    start(final);obj,wall=final[:2]
    wall[0]=339.
    obj._final_requery('changed evidence')
    before=sum(json.loads(m.data).get('action')=='query' for m in final[2])
    wall[0]=341.
    handoff(final)
    after=sum(json.loads(m.data).get('action')=='query' for m in final[2])
    assert after==before and obj._task.state in ('STOPPING','UNCONFIRMED')


def test_requery_cancels_old_attempt_without_poisoning_new_token(final):
    start(final);obj=final[0]
    original=obj._search.token
    obj._final_requery('new relevant view')
    cancellation=json.loads(final[2][-1].data)
    assert cancellation['action']=='cancel' and cancellation['token']==original
    handoff(final)
    request=json.loads(final[2][-1].data)
    assert request['action']=='query' and request['token']!=cancellation['token']


def test_arrival_verification_cancels_old_attempt_without_poisoning_new_token(final):
    start(final);obj=final[0]
    obj._search_result_cb(response(obj));original=obj._search.token
    obj._final_outstanding.add('goal')
    result=Future();result.set_result(SimpleNamespace(status=4))
    obj._final_nav_result(result,obj._command_id,'goal')
    cancellation=json.loads(final[2][-1].data)
    assert cancellation['action']=='cancel' and cancellation['token']==original
    handoff(final)
    request=json.loads(final[2][-1].data)
    assert request['verify_entity_id']=='chair_0' and request['token']!=cancellation['token']


def test_arrival_recovery_is_bounded_and_preserves_verify_route(final):
    start(final);obj=final[0]
    obj._final_verify_entity='chair_0';obj._final_verify_looks=0
    for attempt in range(3):
        obj._task.state='VERIFY';obj._mode=Mode.SEMANTIC_QUERYING;obj._command_forwarded=True
        message=response(obj)
        data=json.loads(message.status_message)
        data.update(outcome='look',resolution=dict(action='LOOK',reason='clipped arrival view',
            candidate_ids=['chair_0'],reference_ids=[],role='target'))
        message.success=False;message.status_message=json.dumps(data)
        obj._search_result_cb(message)
        if attempt<2:
            assert obj._task.state=='LOOK'
            obj._final_requery('new independent recovery image')
            assert obj._task.state=='VERIFY'
            handoff(final)
        else:
            assert obj._task.state=='STOPPING'
            handoff(final)
            assert obj._task.state=='UNCONFIRMED'


def test_navigation_failure_is_error_not_object_absence(final):
    start(final);obj=final[0]
    obj._search_result_cb(response(obj));obj._final_outstanding.add('goal')
    result=Future();result.set_result(SimpleNamespace(status=6))
    obj._final_nav_result(result,obj._command_id,'goal')
    assert obj._task.state=='STOPPING'
    handoff(final)
    assert obj._task.state=='ERROR'


def test_answer_to_arrival_ambiguity_clears_old_verify_binding_and_reselects(final):
    start(final);obj=final[0]
    snapshot=MemorySnapshot((chair('chair_0',1),chair('chair_1',2)),stamp_ns=100)
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(snapshot)
    obj._final_verify_entity='chair_0';obj._final_verify_looks=1;obj._task.state='VERIFY'
    obj._search_result_cb(response(obj));handoff(final)
    assert obj._task.state=='ASK'
    question=obj._task.question
    obj._final_control(String(data=json.dumps(dict(action='answer',task_id='task_1',task_revision=0,
        question_id=question['question_id'],candidate_id='chair_1'))))
    assert obj._task.state=='QUERY' and obj._final_verify_entity is None and obj._final_verify_looks==0
    assert obj._task.spec.target.attributes==(('color','white'),)
    assert obj._task.spec.target.object_id=='chair_1' and obj._task.spec.task_revision==1
    handoff(final)
    request=json.loads(final[2][-1].data)
    assert request['verify_entity_id'] is None and request['task']['task_revision']==1
    obj._search_result_cb(response(obj))
    assert obj._task.state=='NAVIGATE' and obj._final_certificate.entity_id=='chair_1'


def test_real_ros_uuid_serializes_and_retains_late_result_ownership(final):
    from unique_identifier_msgs.msg import UUID
    import numpy as np
    start(final);obj=final[0]
    obj._search_result_cb(response(obj))
    key='real-ros-uuid'
    obj._final_outstanding.add(key)
    obj._final_goal_records={key:dict(goal_key=key)}
    obj._final_stop('CANCELLED','operator')
    result=Future();canceled=[]
    uuid=UUID(uuid=np.array([0,255]*8,dtype=np.uint8))
    handle=SimpleNamespace(accepted=True,goal_id=uuid,get_result_async=lambda:result,
        cancel_goal_async=lambda:canceled.append(True))
    sent=Future();sent.set_result(handle)
    obj._final_nav_goal_response(sent,obj._command_id,key)
    accepted=next(e for e in decoded(final[4]) if e['event']=='navigation_accepted')
    assert accepted['nav_goal_id']==[0,255]*8
    assert all(type(x) is int for x in obj._final_goal_records[key]['nav_goal_id'])
    assert canceled and key in obj._final_outstanding
    result.set_result(SimpleNamespace(status=5));handoff(final)
    assert obj._task.state=='CANCELLED'
    assert decoded(final[4])[-1]['nav2_idle_confirmed']


def test_explicit_pending_id_emits_parseable_inspection_context(final):
    from tb3_locateanything.semantic_search_planner import SearchContext
    obj=final[0];messages=[]
    obj._semantic_context=SimpleNamespace(publish=messages.append)
    pending=replace(chair('entity_0',1.),confirmed=False,occurrence_id='occurrence_0',aliases=('candidate_0',))
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(MemorySnapshot((pending,),stamp_ns=100))
    start(final,'go to entity_0')
    obj._search_result_cb(response(obj))
    context=SearchContext.parse(messages[-1].data)
    assert context.active and context.pending_ids==('candidate_0',)
    assert context.search_class==''
    assert context.inspection_occurrences==(('entity_0','occurrence_0'),)


def association_look(final):
    obj=final[0]
    old=replace(chair('chair_0',1.),confirmed=False)
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(MemorySnapshot((old,),stamp_ns=100))
    start(final);obj._search_result_cb(response(obj))
    assert obj._task.state=='LOOK'
    need=dict(need_id='association:old:new:comparable_view',kind='comparable_view',
        old_entity_id='chair_0',old_occurrence_id='chair_0@0',candidate_entity_id='chair_1',
        candidate_occurrence_id='chair_1@0',source_observation_id='original',map_epoch=0,
        missing_gates=['class_or_independent_eligible_views'])
    new=replace(chair('chair_1',2.),confirmed=False,stamp_ns=obj._final_context_started+1)
    snapshot=MemorySnapshot((old,new),stamp_ns=200,memory_version=1,association_needs=(need,))
    return snapshot,need


def test_new_association_redirects_old_look_after_fixed_minimum_and_idle_handoff(final):
    snapshot,need=association_look(final);obj,wall=final[:2]
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(snapshot)
    obj._search_tick()
    assert obj._task.state=='LOOK'  # The existing minimum explore interval remains.
    wall[0]+=11.;obj._search_memory_wall=wall[0];obj._search_tick()
    assert obj._task.state=='QUERY' and obj._final_after_idle=='QUERY'
    assert not final[3] and not final[5]
    assert decoded(final[4])[-1]['reason']=='new association evidence changes the required inspection'
    handoff(final);obj._search_result_cb(response(obj))
    assert obj._task.state=='LOOK'
    assert obj._final_resolution['candidate_ids']==['chair_1']
    assert obj._final_resolution['evidence_needs']==[need]


def test_association_redirect_does_not_reuse_old_arrival_or_admit_wrong_color(final):
    snapshot,need=association_look(final);obj,wall=final[:2]
    obj._final_verify_entity='chair_0';obj._final_arrival=dict(entity_id='chair_0',occurrence_id='chair_0@0')
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(snapshot)
    wall[0]+=11.;obj._search_memory_wall=wall[0];obj._search_tick()
    assert obj._final_verify_entity is None and obj._final_arrival is None and obj._task.state=='QUERY'
    assert any(e['event']=='arrival_invalidated' for e in decoded(final[4]))
    other=replace(snapshot,objects=(snapshot.objects[0],chair('chair_1',2.,'black')))
    assert obj._final_association_redirect(other) is None


def test_unchanged_or_unrelated_association_need_does_not_interrupt_inspection(final):
    snapshot,need=association_look(final);obj=final[0]
    obj._final_resolution=dict(candidate_ids=['chair_1'],evidence_needs=[need])
    assert obj._final_association_redirect(snapshot) is None
    obj._final_resolution=dict(candidate_ids=['unrelated'])
    assert obj._final_association_redirect(snapshot) is None
