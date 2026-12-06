"""UNIT callback integration with fake clock/publishers, not runtime evidence."""
import json
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tb3_locateanything/test'))
from test_coordinator import coordinator, query, pose
from test_visual_memory_node import node, stored_view
from tb3_coordinator.coordinator_node import Mode
from tb3_coordinator.retained_search import RetainedSearch, RetainedSearchMixin
from tb3_query.retained_protocol import metadata, read_metadata, retry_evidence, SearchMiss


@pytest.fixture
def retained(monkeypatch):
    import tb3_coordinator.retained_search as module
    obj, forwarded, goals, exploration, status = coordinator()
    wall = [100.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: wall[0])
    for name, fn in vars(RetainedSearchMixin).items():
        if callable(fn) and not name.startswith('__'):
            setattr(obj, name, MethodType(fn, obj))
    requests, accepted = [], []
    obj._search = RetainedSearch(clock=lambda: wall[0], session_id='callbacks')
    obj._search_stop_reason = None
    obj._search_goal_deadline = None
    obj._search_memory = dict(epoch=0, landmarks=[], views=[])
    obj._search_memory_wall = wall[0]
    obj._search_retry_context = None
    obj._search_request_pub = SimpleNamespace(publish=requests.append,
                                              get_subscription_count=lambda: 1)
    obj._accepted_target_pub = SimpleNamespace(publish=accepted.append)
    obj._cmd_vel_pub = SimpleNamespace(publish=lambda msg: None)
    return obj, wall, requests, accepted, goals, exploration, status


def handoff(obj, wall):
    obj._search_tick()
    obj._search_tick()
    wall[0] += .31
    obj._search_tick()


def response(obj, outcome, token=None, retry=None):
    msg = query(obj._active_command, outcome == 'selected')
    if outcome == 'no_target' and retry is None:
        retry = retry_evidence(dict(epoch=0, landmarks=[], views=[]), 'person')
    msg.status_message = metadata(token or obj._search.token, outcome, 'unit reason', retry=retry)
    return msg


def inventory(label='person', *, confirmed=True, view_id='view_1'):
    oid = label + '_0'
    track = dict(object_id=oid, label=label, confirmed=confirmed, conflicted=False)
    return dict(epoch=0, landmarks=[track] if confirmed else [],
                pending_landmarks=[] if confirmed else [track],
                views=[dict(view_id=view_id, observations=[dict(
                    object_id=oid, box=[10, 10, 40, 60], labels=[label])])])


def test_discovery_waits_then_retries_same_token_until_ack(retained):
    obj, wall, requests, *_ = retained
    obj._search_request_pub.get_subscription_count = lambda: 0
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    assert not requests and not obj._command_forwarded
    obj._search_request_pub.get_subscription_count = lambda: 1
    obj._search_tick()
    assert len(requests) == 1
    wall[0] += 2.1
    obj._search_tick()
    assert requests[0].data == requests[1].data
    obj._search_ack_cb(String(data=obj._search.token))
    wall[0] += 2.1
    obj._search_tick()
    assert len(requests) == 2


def test_busy_search_command_cannot_change_motion_ownership(retained):
    obj, wall, requests, accepted, goals, exploration, status = retained
    obj._user_command_cb(String(data='go to the blue chair'))
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'no_target'))
    assert obj._mode == Mode.SEARCHING and exploration[-1].data
    count = len(exploration)
    obj._user_command_cb(String(data='go to the red chair'))
    assert len(exploration) == count
    assert obj._active_command == 'go to the blue chair' and 'busy' in status[-1].data
    assert not accepted and not goals


def test_stale_success_and_uncorrelated_pose_cannot_navigate(retained):
    obj, wall, requests, accepted, goals, *_ = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    old_token = obj._search.token
    obj._query_result_cb(response(obj, 'no_target'))
    obj._search_memory_cb(String(data=json.dumps(inventory())))
    wall[0] += 10.1
    obj._search_tick()
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'selected', old_token))
    obj._goal_pose_cb(pose(999))
    assert not goals and not accepted
    obj._query_result_cb(response(obj, 'selected'))
    assert len(accepted) == 1
    old = dict(token=old_token, outcome='goal', frame='map', stamp=[1, 0],
               position=[1., 2., 0.], orientation=[0., 0., 0., 1.])
    obj._search_goal_cb(String(data=json.dumps(old)))
    assert not goals
    old['token'] = obj._search.token
    obj._search_goal_cb(String(data=json.dumps(old)))
    obj._search_goal_cb(String(data=json.dumps(old)))
    assert len(goals) == 1


def test_error_does_not_search_and_recovery_waits_for_confirmed_stop(retained):
    obj, wall, requests, accepted, goals, exploration, status = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'error'))
    assert obj._mode == Mode.SEARCH_STOPPING and not exploration[-1].data
    assert json.loads(requests[-1].data)['action'] == 'cancel'
    obj._user_command_cb(String(data='go to chair_0'))
    assert obj._active_command == 'go to the person'
    handoff(obj, wall)
    assert obj._mode == Mode.TARGET_FAILED and not obj._search.busy
    obj._user_command_cb(String(data='go to chair_0'))
    assert obj._active_command == 'go to chair_0'


def test_budget_exhaustion_holds_stopped_even_when_auto_resume_true(retained):
    obj, wall, requests, accepted, goals, exploration, status = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'no_target'))
    wall[0] = 340.
    obj._search_memory_cb(String(data=json.dumps(obj._search_memory)))
    obj._search_tick()
    assert obj._mode == Mode.SEARCH_STOPPING
    handoff(obj, wall)
    assert obj._mode == Mode.TARGET_FAILED
    assert not exploration[-1].data and obj._resume_timer is None
    assert 'SEARCH_EXHAUSTED' in status[-1].data


def setup_node(node):
    node.p['retained_search'] = True
    node.p['memory_classes'] = ['person', 'chair', 'table']
    node.retained_seen = set()
    node.worker_ready = True
    node.query_ack_pub = SimpleNamespace(publish=lambda msg: None)
    return node


def test_missing_unconfigured_category_fails_unsupported_without_alias_or_inference(node):
    setup_node(node)
    before = set(node.memory.class_labels)
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='novel:1', command='go to the loading door'))))
    view = stored_view(node, 99.)
    node._capture = lambda: view.payload
    node.pending['stamp_ns'] = 99_000_000_000
    node._tick()
    result = node.result_pub.messages[-1]
    assert not result.success and read_metadata(result.status_message)['outcome'] == 'unsupported'
    assert node.memory.class_labels == before and node.pending is None


def test_duplicate_request_ack_does_not_restart_generation_or_replace_pending(node):
    setup_node(node)
    request = String(data=json.dumps(dict(v=1, action='query', token='dup:1',
                                        command='go to the blue chair')))
    node._retained_command_cb(request)
    pending, generation = node.pending, node.generation
    node._retained_command_cb(request)
    assert node.pending is pending and node.generation == generation
    assert node.pending['command'] == 'go to the blue chair'


@pytest.mark.parametrize('reason,code', [
    (SearchMiss('valid gallery: no boxes'), 'no_target'),
    (ValueError('malformed model output'), 'error'),
    (ValueError('RGB and depth are not pixel aligned'), 'error'),
    (ValueError('model worker stopped'), 'error'),
    (ValueError('robot moved or odometry became stale during query'), 'error')])
def test_only_typed_missing_target_requests_search(node, reason, code):
    setup_node(node)
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='typed:1', command='go to the person'))))
    node._fail(reason)
    assert read_metadata(node.result_pub.messages[-1].status_message)['outcome'] == code


def test_cancel_token_only_invalidates_its_own_pending_worker_generation(node):
    setup_node(node)
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='live:1', command='go to the person'))))
    pending = node.pending
    node._retained_command_cb(String(data=json.dumps(dict(v=1, action='cancel', token='old:1'))))
    assert node.pending is pending
    node._retained_command_cb(String(data=json.dumps(dict(v=1, action='cancel', token='live:1'))))
    assert node.pending is None


@pytest.mark.parametrize('state', ['worker_error', 'perception_error', 'memory_reset'])
def test_health_failure_while_exploring_stops_with_error_not_exhaustion(retained, state):
    obj, wall, requests, accepted, goals, exploration, status = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'no_target'))
    obj._search_health_cb(String(data=json.dumps(dict(state=state, reason='unit failure'))))
    assert obj._mode == Mode.SEARCH_STOPPING
    assert not exploration[-1].data and 'ERROR:' in status[-1].data


@pytest.mark.parametrize('crashed', [False, True])
def test_catalog_protocol_or_worker_failure_emits_health_without_pending_query(node, crashed):
    setup_node(node)
    view = stored_view(node, 99.)
    node._infer(view, 'catalog', None)
    node.future.set_exception(ValueError('malformed model output'))
    node.worker.process.poll = lambda: 1 if crashed else None
    node._observe = lambda: None
    node._tick()
    assert node.pending is None
    expected = 'worker_error' if crashed else 'perception_error'
    assert any(event['state'] == expected for event in node.events)


@pytest.mark.parametrize('command', ['go to the object that can put out fire',
                                      'go to where I can sit', 'go to the white one'])
def test_unknown_warm_memory_purpose_still_enters_existing_query_path(node, command):
    setup_node(node)
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='purpose:1', command=command))))
    assert node.pending is not None
    assert node.pending['command'] == command
    assert not node.result_pub.messages


@pytest.mark.parametrize('command', ['go to the storage rack', 'go to where I can sit'])
def test_conflicted_track_does_not_block_original_partial_gallery(node, command):
    from test_pending_gallery_queries import warehouse_memory
    setup_node(node)
    node.p['memory_classes'] = ['storage rack', 'forklift', 'fire extinguisher']
    tracks, _, _ = warehouse_memory(node)
    tracks[0].conflicted = True
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='partial:1', command=command))))
    node.pending['stamp_ns'] = 99_000_000_000
    node._tick()
    assert node.job['kind'] == 'gallery'
    ids = {entry.object_id for entry in node.job['gallery'].entries}
    assert tracks[1].object_id in ids and tracks[0].object_id not in ids
    assert not node.result_pub.messages


def test_expired_success_cannot_reach_adapter_before_heartbeat(retained):
    obj, wall, requests, accepted, goals, *_ = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    wall[0] = 340.001
    obj._query_result_cb(response(obj, 'selected'))
    assert not accepted and not goals and obj._mode == Mode.SEARCH_STOPPING


@pytest.mark.parametrize('broken_sensor', [False, True])
def test_valid_no_match_with_bad_fresh_capture_is_error_not_search(node, broken_sensor):
    from test_pending_gallery_queries import warehouse_memory, finish_query
    setup_node(node)
    node.p['memory_classes'] = ['storage rack', 'forklift', 'fire extinguisher']
    warehouse_memory(node)
    if broken_sensor:
        def capture():
            raise ValueError('RGB and depth are not pixel aligned')
        node._capture = capture
    else:
        node._capture = lambda: node.memory.views[-1].payload
        node.capture_health_failed = True
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='missing:1', command='go to the blue storage rack'))))
    node.pending['stamp_ns'] = 99_000_000_000
    node._tick()
    if not broken_sensor:
        assert not node.capture_health_failed
        assert any(event['state'] == 'observation_ready' for event in node.events)
    finish_query(node, '<box>None</box>')
    outcome = read_metadata(node.result_pub.messages[-1].status_message)['outcome']
    assert outcome == ('error' if broken_sensor else 'no_target')


def test_sustained_sensor_failure_is_error_and_transient_recovery_clears_it(retained):
    obj, wall, _, _, _, _, status = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'no_target'))
    event = String(data=json.dumps(dict(state='observation_waiting', reason='missing depth')))
    obj._search_health_cb(event)
    wall[0] += 2.
    obj._search_health_cb(String(data=json.dumps(dict(state='observation_ready'))))
    assert obj._search_sensor_wait is None
    obj._search_health_cb(event)
    wall[0] += 15.1
    obj._search_tick()
    assert obj._mode == Mode.SEARCH_STOPPING and 'ERROR: sensor acquisition' in status[-1].data


@pytest.mark.parametrize('payload', ['null', '[]', '42'])
def test_unowned_malformed_envelopes_cannot_crash_or_finish_active_task(retained, payload):
    obj, wall, _, accepted, goals, *_ = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._search_health_cb(String(data=payload))
    obj._query_result_cb(response(obj, 'selected'))
    obj._search_goal_cb(String(data=payload))
    assert obj._mode == Mode.SEMANTIC_NAV and not goals


def test_collection_watchdog_does_not_shorten_existing_warm_query_timeout(retained):
    obj, wall, _, _, _, _, _ = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._search_health_cb(String(data=json.dumps(dict(state='observation_waiting', reason='old depth gap'))))
    wall[0] += 16.
    obj._search_tick()
    assert obj._mode == Mode.SEMANTIC_QUERYING
    obj._query_result_cb(response(obj, 'selected'))
    assert obj._mode == Mode.SEMANTIC_NAV


def test_pending_unrelated_and_heartbeat_changes_do_not_spend_attempts(retained):
    obj, wall, requests, _, _, exploration, _ = retained
    obj._user_command_cb(String(data='go to the white chair'))
    handoff(obj, wall)
    evaluated = retry_evidence(obj._search_memory, 'chair')
    obj._query_result_cb(response(obj, 'no_target', retry=evaluated))
    for seconds, memory in [(11., inventory('chair', confirmed=False)),
                            (60., inventory('person')), (200., inventory('person'))]:
        memory['publish_stamp_ns'] = int(seconds*1e9)
        memory['map_projection'] = {'new_pose': seconds}
        wall[0] = 100. + seconds
        obj._search_memory_cb(String(data=json.dumps(memory)))
        obj._search_tick()
        assert obj._search.attempts == 1 and obj._mode == Mode.SEARCHING
        assert exploration[-1].data and len(requests) == 1
    wall[0] = 340.
    obj._search_tick()
    assert obj._mode == Mode.SEARCH_STOPPING  # finite even without new evidence


def test_confirmed_relevant_evidence_retries_after_minimum_window(retained):
    obj, wall, requests, *_ = retained
    obj._user_command_cb(String(data='go to the white chair'))
    handoff(obj, wall)
    evaluated = retry_evidence(obj._search_memory, 'chair')
    obj._query_result_cb(response(obj, 'no_target', retry=evaluated))
    obj._search_memory_cb(String(data=json.dumps(inventory('chair'))))
    wall[0] += 9.
    obj._search_tick()
    assert obj._search.attempts == 1
    wall[0] += 1.1
    obj._search_tick()
    handoff(obj, wall)
    assert obj._search.attempts == 2 and len(requests) == 2
    assert json.loads(requests[-1].data)['command'] == 'go to the white chair'


def test_retry_fingerprint_follows_gallery_class_and_source_evidence():
    empty = dict(epoch=0, landmarks=[], views=[])
    other = inventory('person')
    other['landmarks'][0]['evidence'] = dict(seen_known_labels=['chair'])
    # As in build_gallery's expected set, historic diagnostics do not turn a
    # confirmed person into an eligible chair tile.
    assert retry_evidence(other, 'chair') == retry_evidence(empty, 'chair')
    known = inventory('storage_rack')
    before = retry_evidence(known, 'storage rack')
    assert before != retry_evidence(empty, 'storage rack')
    known['publish_stamp_ns'] = 9000000000
    known['landmarks'][0]['x'] = 99.
    assert retry_evidence(known, 'storage rack') == before
    known['views'][0]['observations'][0]['box'] = [11, 10, 41, 60]
    assert retry_evidence(known, 'storage rack') != before
    known['landmarks'][0]['conflicted'] = True
    assert retry_evidence(known, 'storage rack') == retry_evidence(empty, 'storage rack')


@pytest.mark.parametrize('alternate_views', [1, 2])
def test_historical_class_vote_is_diagnostic_not_an_eligible_gallery_category(node, alternate_views):
    from tb3_locateanything.visual_memory import Memory
    from test_visual_memory_node import BOX
    setup_node(node)
    node.memory = Memory(confirm_classes=True, class_labels=['chair', 'person', 'table'])
    node._refresh_positions = lambda: None
    # Recreate C08's actual memory shape through production association and
    # confirmation: a stable chair later receives an isolated table vote.
    for index, label in enumerate(['chair', 'chair'] + ['table']*alternate_views):
        view = stored_view(node, 90. + index, pose=(.7*index, 0., 0.))
        track = node.memory.remember(view, label, BOX, 2., 1., support_points=[(2., 1.)])
    assert track.label == 'chair' and track.confirmed
    assert track.seen_known_labels == {'chair', 'table'}
    assert track.label_votes == {'chair': 2, 'table': alternate_views}
    assert track.conflicted == (alternate_views == 2)
    node._capture = lambda: view.payload
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='canonical:1', command='go to a table'))))
    node.pending['stamp_ns'] = 99_000_000_000
    node._tick()
    result = read_metadata(node.result_pub.messages[-1].status_message)
    assert result['outcome'] == ('no_target' if alternate_views == 1 else 'error')
    assert not node.inference_calls
    if alternate_views == 1:
        assert 'no confirmed eligible instance' in result['reason']
        assert result['retry'] == retry_evidence(dict(epoch=0, landmarks=[], views=[]), 'table')
    else:
        assert 'conflicting category evidence' in result['reason']


def test_result_uses_evaluated_signature_not_newer_memory_at_receipt(retained):
    obj, wall, requests, *_ = retained
    original = inventory('chair')
    obj._search_memory_cb(String(data=json.dumps(original)))
    obj._user_command_cb(String(data='go to the white chair'))
    handoff(obj, wall)
    evaluated = retry_evidence(original, 'chair')
    newer = inventory('chair', view_id='view_2')
    obj._search_memory_cb(String(data=json.dumps(newer)))
    obj._query_result_cb(response(obj, 'no_target', retry=evaluated))
    wall[0] += 10.1
    obj._search_tick()
    assert obj._search.attempts == 2


def test_no_gallery_match_reports_evidence_from_inference_start(node):
    from test_pending_gallery_queries import warehouse_memory, finish_query
    setup_node(node)
    node.p['memory_classes'] = ['storage rack', 'forklift', 'fire extinguisher']
    warehouse_memory(node)
    node._capture = lambda: node.memory.views[-1].payload
    node._retained_command_cb(String(data=json.dumps(dict(
        v=1, action='query', token='snapshot:1', command='go to the blue storage rack'))))
    node.pending['stamp_ns'] = 99_000_000_000
    node._tick()
    evaluated = dict(node.pending['retry_evidence'])
    assert node.job['kind'] == 'gallery'
    # Synthetic concurrent catalog completion after model submission must not
    # redefine the snapshot whose model output is about to report no match.
    for view in node.memory.views:
        for observation in view.observations:
            observation['box'] = [20, 20, 70, 90]
    current = retry_evidence(dict(node.memory.serialize(), epoch=node.epoch), 'storage rack')
    assert current != evaluated
    finish_query(node, '<box>None</box>')
    result = read_metadata(node.result_pub.messages[-1].status_message)
    assert result['outcome'] == 'no_target' and result['retry'] == evaluated


def test_missing_memory_subscription_is_error_at_deadline(retained):
    obj, wall, _, _, _, _, status = retained
    obj._search_memory = None
    obj._search_memory_wall = None
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'no_target'))
    wall[0] = 340.
    obj._search_tick()
    assert obj._mode == Mode.SEARCH_STOPPING and 'ERROR: memory evidence heartbeat' in status[-1].data


def test_memory_publisher_stopping_is_error_without_spending_query_attempt(retained):
    obj, wall, requests, _, _, exploration, status = retained
    obj._user_command_cb(String(data='go to the person'))
    handoff(obj, wall)
    obj._query_result_cb(response(obj, 'no_target'))
    obj._search_memory_cb(String(data=json.dumps(obj._search_memory)))
    wall[0] += 14.
    obj._search_tick()
    assert obj._mode == Mode.SEARCHING and obj._search.attempts == 1
    assert exploration[-1].data
    # Invalid traffic is not a health heartbeat.
    obj._search_memory_cb(String(data='[]'))
    wall[0] += 1.1
    obj._search_tick()
    assert obj._mode == Mode.SEARCH_STOPPING and obj._search.attempts == 1
    assert 'ERROR: memory evidence heartbeat' in status[-1].data
    assert len(requests) == 2 and json.loads(requests[-1].data)['action'] == 'cancel'


@pytest.mark.parametrize('payload', ['null', '[]', '42', '{"epoch":0,"landmarks":[]}'])
def test_malformed_memory_envelope_does_not_replace_last_valid_evidence(retained, payload):
    obj, *_ = retained
    previous = obj._search_memory
    obj._search_memory_cb(String(data=payload))
    assert obj._search_memory is previous
