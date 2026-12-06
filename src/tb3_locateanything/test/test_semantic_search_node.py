"""Real observer callbacks with message objects; no ROS initialization or motion."""
import copy
import json
import math
from types import SimpleNamespace

import pytest
from geometry_msgs.msg import PoseArray, Pose
from std_msgs.msg import String

from test_observation_node import node, SECOND
from tb3_locateanything.semantic_search_planner import SemanticSearchPlanner


def context(**changes):
    raw = dict(task_id="task_1", task_revision=0, active=True, map_epoch=0, mode="semantic",
               target={"category": "chair", "attributes": {"color": "white"}},
               reference_status="SUPPORTED", reference={"object_id": "table_0", "position": [12., 20.],
                   "geometry_version": 1, "observation_ids": ["v1", "v2"]})
    raw.update(changes)
    if 'candidate_0' in raw.get('pending_ids',[]) and 'inspection_targets' not in raw:
        raw['inspection_targets']=[dict(entity_id='entity_0',occurrence_id='occurrence_0',aliases=['candidate_0'])]
    return String(data=json.dumps(raw))


@pytest.fixture
def semantic(node):
    node.semantic_enabled = True
    node.semantic_context = None
    node.semantic_context_wall = -math.inf
    node.semantic_retired_tasks = set()
    node.semantic_frontiers = None
    node.semantic_frontiers_wall = -math.inf
    node.semantic_planner = SemanticSearchPlanner()
    node.semantic_status_pub = SimpleNamespace(records=[])
    node.semantic_status_pub.publish = lambda m: node.semantic_status_pub.records.append(json.loads(m.data))
    node.memory["epoch"] = 0
    node.memory['semantic_snapshot']=dict(map_epoch=0,objects=[dict(entity_id='entity_0',
        occurrence_id='occurrence_0',aliases=['candidate_0'])])
    node.memory["pending_landmarks"][0]["label"] = "chair"
    for grid in (node.map_msg, node.cost_msg):
        grid.info.origin.position.x, grid.info.origin.position.y = 5., 15.
    return node


def test_context_bound_safe_proposal_uses_existing_protocol_and_cannot_confirm(semantic):
    before = copy.deepcopy(semantic.memory)
    semantic._semantic_context_cb(context())
    semantic._tick()
    offered = semantic.request_pub.records[-1]
    assert offered["request_id"].startswith("observation-semantic-task_1-0-")
    assert set(offered) == {"request_id", "track_id", "frame_id", "stamp_ns", "x", "y", "yaw"}
    assert semantic.state.total_attempts == 0
    assert semantic.memory == before
    diagnostics = semantic.semantic_status_pub.records[-1]
    assert diagnostics["selected"] and diagnostics["selected"]["components"]


def test_relevant_pending_focus_overrides_unrelated_frontier_without_promotion(semantic):
    semantic._semantic_context_cb(context(pending_ids=["candidate_0"]))
    semantic._tick()
    assert semantic.request_pub.records[-1]["track_id"] == "candidate_0"
    assert semantic.semantic_status_pub.records[-1]["selected"]["kind"] == "supplemental"
    assert semantic.memory["pending_landmarks"][0]["confirmed"] is False


def test_context_heartbeat_does_not_reset_attempt_budget_and_stale_revision_ignored(semantic):
    semantic._semantic_context_cb(context(task_revision=2))
    semantic.state.first_dispatch_ns = 98*SECOND
    semantic.state.attempts[semantic.semantic_context.track_id] = 1
    semantic._semantic_context_cb(context(task_revision=2))
    semantic._semantic_context_cb(context(task_revision=1))
    assert semantic.semantic_context.task_revision == 2
    assert semantic.state.total_attempts == 1 and semantic.state.first_dispatch_ns == 98*SECOND


def test_new_task_resets_only_after_old_observation_finishes_and_old_task_cannot_return(semantic):
    semantic._semantic_context_cb(context())
    semantic._tick()
    request = semantic.request_pub.records[-1]
    semantic._event_cb(String(data=json.dumps(dict(request, event="dispatched"))))
    semantic._semantic_context_cb(context(task_id="task_2"))
    assert semantic.semantic_context.task_id == "task_1"
    semantic._event_cb(String(data=json.dumps(dict(request, event="canceled"))))
    semantic._semantic_context_cb(context(task_id="task_2"))
    assert semantic.semantic_context.task_id == "task_2" and semantic.state.total_attempts == 0
    semantic._semantic_context_cb(context(task_revision=99))
    assert semantic.semantic_context.task_id == "task_2"


def test_arrival_produces_capture_request_but_no_covered_view(semantic):
    semantic._semantic_context_cb(context())
    semantic._tick()
    request = semantic.request_pub.records[-1]
    semantic._event_cb(String(data=json.dumps(dict(request, event="dispatched"))))
    semantic._event_cb(String(data=json.dumps(dict(request, event="succeeded"))))
    semantic._tick()
    assert semantic.capture_pub.records[-1]["request_id"] == request["request_id"]
    assert semantic.semantic_planner.coverage.views == []


def test_only_new_usable_successful_perception_marks_distinct_inspection(semantic):
    semantic._semantic_context_cb(context())
    event = dict(task_id="task_1", task_revision=0, map_epoch=0, stamp_ns=100*SECOND,
                 observation_id="fresh-view", pose=[10., 20., 0.], camera_usable=True,
                 perception_success=False, occluded=False, reference_geometry_version=1)
    semantic._semantic_perception_cb(String(data=json.dumps(event)))
    assert not semantic.semantic_planner.coverage.views
    event["perception_success"] = True
    semantic._semantic_perception_cb(String(data=json.dumps(event)))
    assert len(semantic.semantic_planner.coverage.views) == 1
    event["observation_id"] = "same-pose-new-image"
    semantic._semantic_perception_cb(String(data=json.dumps(event)))
    assert len(semantic.semantic_planner.coverage.views) == 1


def test_stale_context_or_memory_epoch_withdraws_without_coverage(semantic):
    semantic._semantic_context_cb(context())
    semantic.semantic_context_wall -= 6.
    semantic._tick()
    assert (not semantic.request_pub.records or semantic.request_pub.records[-1]['request_id']=='')
    assert "heartbeat expired" in semantic.semantic_status_pub.records[-1]["detail"]
    semantic._semantic_context_cb(context(map_epoch=3))
    semantic._tick()
    assert "compatible memory" in semantic.semantic_status_pub.records[-1]["detail"]
    assert not semantic.semantic_planner.coverage.views


def test_unknown_reference_defers_ordinary_frontiers_without_spending_view_budget(semantic):
    semantic.memory["pending_landmarks"] = []
    semantic._semantic_context_cb(context(reference_status="UNKNOWN", reference=None, search_class="table"))
    frontiers = PoseArray()
    frontiers.header.frame_id = "map"
    frontiers.header.stamp = semantic.get_clock().now().to_msg()
    pose = Pose()
    pose.position.x, pose.position.y, pose.orientation.w = 11., 20., 1.
    frontiers.poses.append(pose)
    semantic._semantic_frontiers_cb(frontiers)
    semantic._tick()
    assert semantic.semantic_status_pub.records[-1]["selected"] is None
    assert (not semantic.request_pub.records or semantic.request_pub.records[-1]['request_id']=='')
    assert semantic.state.total_attempts == 0
    assert 'geometric fallback' in semantic.semantic_status_pub.records[-1]['detail']


def test_confirmed_entity_unknown_attributes_can_request_independent_look(semantic):
    semantic.memory['pending_landmarks'] = []
    semantic.memory['landmarks'] = []
    semantic.memory['views'] = [dict(view_id='saved-image', x=1., y=0.)]
    semantic.memory['semantic_snapshot'] = dict(map_epoch=0, objects=[dict(
        entity_id='entity_9', occurrence_id='occurrence_9', aliases=['chair_9', 'chair_10'], category='chair',
        position=[12., 20.], map_epoch=0, geometry_valid=True, confirmed=True,
        identity_status='unresolved', location_status='current', image_ids=['saved-image'])])
    semantic._semantic_context_cb(context(pending_ids=['chair_9', 'chair_10'],inspection_targets=[dict(entity_id='entity_9',occurrence_id='occurrence_9',aliases=['chair_9','chair_10'])]))
    semantic._tick()
    assert semantic.request_pub.records[-1]['track_id'] == 'chair_9'
    assert 'chair_10' not in semantic._pending()
    assert semantic.semantic_status_pub.records[-1]['selected']['kind'] == 'supplemental'


def test_look_without_source_viewpoints_does_not_invent_independence(semantic):
    semantic.memory['pending_landmarks'] = []
    semantic.memory['semantic_snapshot'] = dict(map_epoch=0, objects=[dict(
        entity_id='entity_9', aliases=['chair_9'], category='chair', position=[12., 20.],
        map_epoch=0, geometry_valid=True, location_status='current', image_ids=['missing'])])
    semantic._semantic_context_cb(context(pending_ids=['entity_9']))
    semantic._tick()
    assert (not semantic.request_pub.records or semantic.request_pub.records[-1]['request_id']=='')
    assert semantic.semantic_status_pub.records[-1]['selected'] is None


def test_minimal_cancellation_withdraws_owned_proposal(semantic):
    semantic._semantic_context_cb(context())
    semantic._tick()
    semantic._semantic_context_cb(String(data=json.dumps(dict(task_id='task_1', task_revision=0, active=False))))
    assert semantic.semantic_context.active is False
    assert (not semantic.request_pub.records or semantic.request_pub.records[-1]['request_id']=='')
    assert semantic.state.retiring==semantic.state.proposal
    retired=semantic.state.records[semantic.state.retiring]
    semantic._event_cb(String(data=json.dumps(dict(retired,event='canceled'))))
    assert semantic.state.proposal is None and semantic.state.retiring is None


def _usable_event(**changes):
    event = dict(task_id="task_1", task_revision=0, map_epoch=0, stamp_ns=100*SECOND,
                 observation_id="before-pause", pose=[10., 20., 0.], camera_usable=True,
                 perception_success=True, occluded=False, reference_geometry_version=1)
    event.update(changes)
    return String(data=json.dumps(event))


def test_pause_resume_preserves_inspection_and_rejects_delayed_pause_frames(semantic):
    semantic._semantic_context_cb(context())
    semantic._semantic_perception_cb(_usable_event())
    coverage = semantic.semantic_planner.coverage
    coverage.failed((11., 20., 0.), 100*SECOND)
    old_key = coverage.key
    semantic.now_ns = 101*SECOND
    semantic._semantic_context_cb(String(data=json.dumps(dict(task_id="task_1", task_revision=0, active=False))))
    assert coverage.key == old_key and len(coverage.views) == 1
    semantic._semantic_perception_cb(_usable_event(observation_id="during-pause", stamp_ns=101*SECOND,
                                                  pose=[11., 20., 0.]))
    semantic.now_ns = 102*SECOND
    semantic._semantic_context_cb(context())
    assert coverage.key == old_key and len(coverage.views) == len(coverage.failures) == 1
    assert coverage.seen == {"before-pause"}
    assert coverage.repeat_penalty((10., 20., 0.)) == 1.
    semantic._semantic_perception_cb(_usable_event(observation_id="delayed-pause", stamp_ns=101*SECOND,
                                                  pose=[11., 20., 0.]))
    assert len(coverage.views) == 1
    semantic._semantic_perception_cb(_usable_event(observation_id="fresh-resumed", stamp_ns=102*SECOND,
                                                  pose=[11., 20., 0.]))
    assert len(coverage.views) == 2


@pytest.mark.parametrize("change", [dict(task_id="task_2"), dict(task_revision=1),
    dict(map_epoch=1), dict(geometry_version=1), dict(reference_status="UNKNOWN", reference=None),
    dict(reference={"object_id": "table_1", "position": [12., 20.], "geometry_version": 1,
                    "observation_ids": ["v1", "v2"]}),
    dict(reference={"object_id": "table_0", "position": [13., 20.], "geometry_version": 2,
                    "observation_ids": ["v1", "v2"]})])
def test_resumption_with_changed_dependencies_invalidates_coverage(semantic, change):
    semantic._semantic_context_cb(context())
    semantic._semantic_perception_cb(_usable_event())
    coverage = semantic.semantic_planner.coverage
    coverage.failed((11., 20., 0.), 100*SECOND)
    semantic._semantic_context_cb(String(data=json.dumps(dict(task_id="task_1", task_revision=0, active=False))))
    semantic.now_ns = 102*SECOND
    semantic._semantic_context_cb(context(**change))
    assert not coverage.views and not coverage.seen and not coverage.failures


def test_catalog_backlog_blocks_new_view_and_wait_deadline_does_not_reset(semantic):
    semantic._semantic_context_cb(context())
    semantic.memory['catalog_pending'] = 1
    semantic._tick()
    assert semantic.catalog_wait_ns == 100*SECOND
    assert (not semantic.request_pub.records or semantic.request_pub.records[-1]['request_id']=='')
    semantic.catalog_wait_ns = 60*SECOND
    semantic._tick()
    assert semantic.catalog_wait_ns == 60*SECOND
    assert '30 seconds' in semantic.semantic_status_pub.records[-1]['detail']
    assert not semantic.busy_pub.records[-1]


def test_unknown_reference_can_still_inspect_a_relevant_measured_candidate(semantic):
    semantic._semantic_context_cb(context(reference_status="UNKNOWN", reference=None,
        pending_ids=["candidate_0"], search_class="chair"))
    semantic._tick()
    assert semantic.request_pub.records[-1]["track_id"] == "candidate_0"
    assert semantic.semantic_status_pub.records[-1]["selected"]["kind"] == "supplemental"


def test_actual_observer_metadata_heartbeat_keeps_dispatched_goal_and_budget(semantic):
    semantic._semantic_context_cb(context())
    semantic._tick();request=semantic.request_pub.records[-1]
    semantic._event_cb(String(data=json.dumps(dict(request,event='dispatched'))))
    active=semantic.state.active;count=semantic.state.total_attempts
    raw=json.loads(context().data);raw['reference']['geometry_version']=2
    raw['reference']['observation_ids'].append('v3');raw['geometry_version']=2
    semantic._semantic_context_cb(String(data=json.dumps(raw)))
    assert semantic.state.active==active and semantic.state.total_attempts==count
    assert semantic.semantic_planner.coverage.views==[]


def test_actual_observer_failed_capture_exclusion_expires_without_resetting_budget(semantic):
    semantic._semantic_context_cb(context())
    semantic._tick();request=semantic.request_pub.records[-1]
    semantic._event_cb(String(data=json.dumps(dict(request,event='dispatched'))))
    semantic._event_cb(String(data=json.dumps(dict(request,event='succeeded'))))
    now=semantic.get_clock().now().nanoseconds
    transform=semantic._transform('odom',now)
    assert semantic._semantic_attempted(semantic.semantic_context,transform,now)
    assert not semantic._semantic_attempted(semantic.semantic_context,transform,now+6*SECOND)
    assert semantic.state.total_attempts==1 and not semantic.semantic_planner.coverage.views


def test_confirmed_alias_promotion_preserves_geometry_and_chooses_current_gallery_key(semantic):
    retained=copy.deepcopy(semantic.memory['pending_landmarks'][0])
    retained.update(object_id='table_0',confirmed=True,label='table',support_points=[[1.,2.],[1.1,2.]])
    semantic.memory['landmarks']=[retained];semantic.memory['pending_landmarks']=[]
    semantic.memory['semantic_snapshot']=dict(map_epoch=0,objects=[dict(entity_id='entity_0',aliases=['candidate_0','table_0'],
        position=[1.,2.],geometry_valid=True,map_epoch=0,location_status='current',category='table',image_ids=['v1','v2'])])
    semantic._semantic_context_cb(context(pending_ids=['candidate_0','table_0']))
    pending=semantic._pending()
    assert 'table_0' in pending and 'candidate_0' not in pending
    assert pending['table_0']['support_points']==retained['support_points']
