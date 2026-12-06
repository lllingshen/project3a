"""Actual coordinator callbacks; synthetic transport, not live acceptance."""
from dataclasses import replace
import json
import pytest
from std_msgs.msg import String
from test_final_project_callbacks import final,start,handoff,response,decoded,chair
from tb3_query.semantic_codec import snapshot_to_dict
from tb3_query.evidence_availability import TransformAvailability
from tb3_query.evidence_contract import MemorySnapshot
from tb3_query.task_spec import parse_task,refine_task
from tb3_query.relation_resolver import resolve_task


def gap(obj,category='TF_EXTRAPOLATION'):
    obj._search_memory.pop('semantic_snapshot',None)
    obj._search_memory['semantic_snapshot_unavailable']=TransformAvailability(
        category,'map','odom',100,99,101,0,'synthetic typed transport fixture').to_dict()


def test_transient_gap_stops_and_requeries_new_token_without_resetting_task(final):
    start(final);obj,wall=final[:2];snapshot=obj._final_snapshot_current();spec=obj._task.spec
    obj._search_result_cb(response(obj));token=obj._search.token;queries=obj._task.queries
    gap(obj);obj._search_tick()
    assert obj._task.state=='EVIDENCE_WAIT' and obj._final_certificate is None
    deadline=obj._final_wait_deadline
    obj._search_tick();assert obj._final_wait_deadline==deadline
    handoff(final);assert obj._task.state=='EVIDENCE_WAIT'
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(snapshot)
    handoff(final)
    assert obj._task.state=='QUERY' and obj._task.spec==spec
    assert obj._task.queries==queries+1 and obj._search.token!=token
    assert any(e['event']=='evidence_recovered' for e in decoded(final[4]))


@pytest.mark.parametrize('category',['WRONG_FRAME','MALFORMED_TRANSFORM','EPOCH_RESET','MISSING_TF_PUBLISHER','TF_PROTOCOL'])
def test_nonrecoverable_evidence_never_enters_wait(final,category):
    start(final);obj=final[0];gap(obj,category);obj._search_tick()
    assert obj._task.state=='STOPPING' and obj._task.pending_terminal[0]=='ERROR'


def test_persistent_gap_has_fixed_deadline_and_truthful_idle_terminal(final):
    start(final);obj,wall=final[:2];gap(obj);obj._search_tick();deadline=obj._final_wait_deadline
    wall[0]=deadline+.01;obj._search_tick();handoff(final)
    assert obj._task.state=='ERROR' and decoded(final[4])[-1]['nav2_idle_confirmed']


def test_cancel_during_evidence_wait_has_priority(final):
    start(final);obj=final[0];gap(obj);obj._search_tick()
    obj._final_control(String(data=json.dumps(dict(action='cancel',task_id='task_1',task_revision=0))))
    handoff(final);assert obj._task.state=='CANCELLED'


def test_handoff_ask_gap_is_caught_by_actual_timer(final):
    obj=final[0];obj._search_memory['semantic_snapshot']=snapshot_to_dict(MemorySnapshot((chair('a',1),chair('b',2)),stamp_ns=100))
    start(final);obj._search_result_cb(response(obj));gap(obj);handoff(final)
    assert obj._task.state=='EVIDENCE_WAIT'


def test_consistent_new_observation_renews_without_query_or_cancel(final):
    start(final);obj=final[0];obj._search_result_cb(response(obj))
    snapshot=obj._final_snapshot_current();old=snapshot.objects[0];queries=obj._task.queries;token=obj._search.token
    newer=replace(old,observation_ids=old.observation_ids+('support2',),image_ids=old.image_ids+('image2',),
                  evidence_version=old.evidence_version+1,occurrence_version=old.occurrence_version+1)
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(replace(snapshot,objects=(newer,)))
    obj._search_tick()
    assert obj._task.state=='NAVIGATE' and obj._task.queries==queries and obj._search.token==token
    assert decoded(final[4])[-1]['event']=='certificate_renewed'


def test_new_occurrence_at_arrival_cannot_verify_old_navigation(final):
    start(final);obj=final[0];obj._search_result_cb(response(obj));cert=obj._final_certificate
    obj._final_arrival=dict(accepted=True,result_status=4,task_id=cert.task_id,task_revision=cert.task_revision,
        entity_id=cert.entity_id,occurrence_id=cert.occurrence_id,map_epoch=cert.map_epoch,
        object_position=cert.position,approach=(0.,0.))
    valid,reason=obj._final_arrival_valid(obj._final_snapshot_current(),replace(cert,occurrence_id='new_place'))
    assert not valid and 'occurrence_id' in reason
    valid,_=obj._final_arrival_valid(replace(obj._final_snapshot_current(),robot_position=(5.,0.)),cert)
    assert not valid


@pytest.mark.parametrize('text',['go to chair_0 closest to the green table','go to the farthest chair_0'])
def test_id_superlative_cannot_trivially_rank_singleton(text):
    assert resolve_task(parse_task(text,task_id='rank'),MemorySnapshot(())).action=='UNSUPPORTED'


def test_target_answer_does_not_silently_erase_rank_population():
    task=refine_task(parse_task('go to the farthest white chair',task_id='rank'),'target','chair_0')
    assert resolve_task(task,MemorySnapshot(())).action=='UNSUPPORTED'


def test_question_keeps_identity_deadline_and_budget_on_consistent_extension(final):
    obj=final[0]
    initial=MemorySnapshot((chair('a',1),chair('b',2)),stamp_ns=100)
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(initial)
    start(final);obj._search_result_cb(response(obj));handoff(final)
    q=dict(obj._task.question);budget=obj._task.questions
    newer=replace(initial,objects=tuple(replace(o,evidence_version=o.evidence_version+1,
        observation_ids=o.observation_ids+('another',)) for o in initial.objects))
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(newer)
    obj._search_tick()
    assert obj._task.state=='ASK' and obj._task.questions==budget
    assert obj._task.question['question_id']==q['question_id']
    assert obj._task.question['deadline_wall']==q['deadline_wall']
    obj._final_control(String(data=json.dumps(dict(action='answer',task_id='task_1',task_revision=0,
        question_id=q['question_id'],candidate_id='a'))))
    assert obj._task.spec.task_revision==1


def test_question_new_candidate_invalidates_old_options(final):
    obj=final[0];initial=MemorySnapshot((chair('a',1),chair('b',2)),stamp_ns=100)
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(initial)
    start(final);obj._search_result_cb(response(obj));handoff(final)
    obj._search_memory['semantic_snapshot']=snapshot_to_dict(replace(initial,objects=initial.objects+(chair('c',3),)))
    obj._search_tick()
    assert obj._task.state!='ASK'


def test_original_robot_reference_is_rigidly_reprojected_not_rebound():
    from tb3_query.evidence_contract import original_robot_reference
    task=replace(parse_task('go to nearest white chair',task_id='origin'),robot_origin=(1.,2.),robot_origin_frame='odom')
    first=MemorySnapshot((),robot_position=(100.,100.),odom_projection=(10.,20.,0.))
    later=replace(first,odom_projection=(11.,19.,0.),robot_position=(-100.,-100.))
    assert original_robot_reference(task,first)==(11.,22.)
    assert original_robot_reference(task,later)==(12.,21.)


def test_map_reprojection_math_distinguishes_object_motion(final):
    obj=final[0];a=MemorySnapshot((),odom_projection=(10.,20.,0.))
    b=replace(a,odom_projection=(11.,19.,0.))
    assert obj._final_same_odom((12.,23.),(13.,22.),a,b)
    assert not obj._final_same_odom((12.,23.),(13.01,22.),a,b)


def test_current_track_allowed_but_history_binding_uncertain():
    task=parse_task('go to any white chair',task_id='current')
    snapshot=MemorySnapshot((replace(chair('a',1),identity_status='current_track_only'),))
    assert resolve_task(task,snapshot).action=='NAVIGATE'
    historic=parse_task('go to the white chair that was near the green table',task_id='past')
    assert historic.identity_scope=='physical_history'
    from tb3_query.evidence_contract import evaluate_object,evidence_state
    assert evidence_state(evaluate_object(historic.target,snapshot.objects[0],historic,snapshot))!='SUPPORTED'


def test_query_side_typed_gap_reaches_same_recovery_owner(final):
    start(final);obj=final[0];message=response(obj)
    payload=json.loads(message.status_message)
    payload.update(outcome='evidence_unavailable',unavailable=TransformAvailability(
        'TF_STALE','map','odom',100,99,101,0,'query-side typed gap').to_dict())
    message.status_message=json.dumps(payload);message.success=False
    obj._search_result_cb(message)
    assert obj._task.state=='EVIDENCE_WAIT' and obj._final_certificate is None


def test_small_real_map_roll_pitch_is_not_object_motion(final):
    import math
    from tb3_query.evidence_contract import project_xy,project_xyz
    old=(0.,0.,0.,0.,0.,0.,1.)
    new=(.01,-.02,.006,.003,-.002,.005,math.sqrt(1-.003**2-.002**2-.005**2))
    before=MemorySnapshot((),odom_projection=old);after=replace(before,odom_projection=new)
    point=(1.3,2.7)
    assert final[0]._final_same_odom(point,project_xy(point,new),before,after)
    support=(1.3,2.7,.85)
    projected=project_xyz(support,new)
    assert project_xyz(projected,new,True)==pytest.approx(support)


@pytest.mark.parametrize('ending',['recover','persistent','cancel'])
def test_exact_camera_failure_wait_does_not_recover_on_map_only(final,ending):
    start(final);obj,wall=final[:2];obj._search_result_cb(response(obj))
    evidence=TransformAvailability('TF_EXTRAPOLATION','odom','camera_optical',99,98,100,0,
        'controlled camera callback failure','capture_camera_to_odom')
    from tb3_query.evidence_availability import EvidenceUnavailable
    obj._final_evidence_unavailable(EvidenceUnavailable(evidence))
    handoff(final)
    assert obj._task.state=='EVIDENCE_WAIT'
    deadline=obj._final_wait_deadline
    obj._search_memory['capture_tf_probe']=dict(evidence=evidence.to_dict(),available=False,probe_stamp_ns=obj.get_clock().now().nanoseconds)
    handoff(final);assert obj._task.state=='EVIDENCE_WAIT' and obj._final_wait_deadline==deadline
    if ending=='recover':
        obj._search_memory['capture_tf_probe']['available']=True
        handoff(final);assert obj._task.state=='QUERY'
    elif ending=='persistent':
        wall[0]=deadline+.01;obj._search_tick();handoff(final);assert obj._task.state=='ERROR'
    else:
        obj._final_control(String(data=json.dumps(dict(action='cancel',task_id='task_1',task_revision=0))))
        handoff(final);assert obj._task.state=='CANCELLED'
