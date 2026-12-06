"""Synthetic measured-support/evidence tests, not visual or navigation validation."""
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/tb3_query'))
from tb3_query.task_spec import parse_task, refine_task
from tb3_query.evidence_contract import (
    SUPPORTED, CONTRADICTED, UNKNOWN, ConstraintEvidence, ObjectSnapshot,
    MemorySnapshot, HistoricalRelation, evaluate_object, evidence_state,
    task_evidence_signature, validate_certificate,
)
from tb3_query.relation_resolver import resolve_task


def obj(identity, category, x, y=0., color=None, *, confirmed=True, uncertainty=0.,
        occurrence=None, epoch=0, status='current', source_kind='rgbd_palette'):
    occurrence = occurrence or identity+'@0'
    proof = (() if color is None else (ConstraintEvidence(
        'color', SUPPORTED, expected=color, observed=color, entity_id=identity,
        occurrence_id=occurrence, observation_ids=('rgb-'+identity,), stamp_ns=100,
        map_epoch=epoch, source_kind=source_kind),))
    return ObjectSnapshot(identity, occurrence, category, (x, y), confirmed=confirmed,
                          location_status=status, uncertainty_m=uncertainty,
                          attribute_evidence=proof, aliases=(identity,),
                          observation_ids=('view-'+identity,), image_ids=('image-'+identity,),
                          stamp_ns=100, map_epoch=epoch)


def memory(*objects, **kwargs):
    return MemorySnapshot(objects, stamp_ns=1000, **kwargs)


def task(text):
    return parse_task(text, task_id='unit-task')


def scene():
    return (obj('chair_0', 'chair', 2, color='white'),
            obj('chair_1', 'chair', 8, color='white'),
            obj('chair_2', 'chair', 9.8, color='black'),
            obj('table_0', 'table', 10, color='green'))


def test_cross_view_relation_uses_anchor_distance_and_excludes_wrong_color():
    spec = task('go to the white chair closest to the green table')
    result = resolve_task(spec, memory(*scene()))
    assert result.action == 'NAVIGATE' and result.selected_id == 'chair_1'
    assert result.reference_ids == ('table_0',)
    measurements = {m.entity_id: m for m in result.measurements}
    assert measurements['chair_0'].distance_m == 8.
    assert measurements['chair_1'].distance_m == 2.
    assert set(measurements['chair_1'].observation_ids) == {'view-chair_1', 'view-table_0'}
    assert any(p.entity_id == 'chair_2' and p.constraint == 'target.color'
               and p.state == CONTRADICTED for p in result.constraints)
    assert result.certificate and validate_certificate(result.certificate, spec, memory(*scene()))[0]


@pytest.mark.parametrize('selection,expected', [('nearest', 'chair_0'), ('farthest', 'chair_1')])
def test_robot_relative_ranking_remains_distinct(selection, expected):
    result = resolve_task(task('go to the '+selection+' white chair'), memory(*scene()))
    assert result.selected_id == expected and all(m.reference_id == 'robot' for m in result.measurements)


def test_two_green_anchors_ask_and_reference_refinement_keeps_white_constraint():
    spec = task('go to the white chair closest to the green table')
    snapshot = memory(*scene(), obj('table_1', 'table', -2, color='green'))
    result = resolve_task(spec, snapshot)
    assert result.action == 'ASK' and result.role == 'reference'
    assert set(result.candidate_ids) == {'table_0', 'table_1'}
    refined = refine_task(spec, 'reference', 'table_1')
    assert resolve_task(refined, snapshot).selected_id == 'chair_0'


@pytest.mark.parametrize('anchor,action', [(None, 'SEARCH'),
    (obj('table_0', 'table', 10, color='green', confirmed=False), 'LOOK')])
def test_missing_or_pending_anchor_does_not_turn_into_a_target_query(anchor, action):
    objects = scene()[:2] + (() if anchor is None else (anchor,))
    result = resolve_task(task('go to white chair closest to green table'), memory(*objects))
    assert result.action == action and result.role == 'reference' and result.selected_id is None


def test_unknown_reference_color_requires_look_even_with_one_confirmed_green_anchor():
    result = resolve_task(task('go to white chair closest to green table'),
                          memory(*scene(), obj('table_1', 'table', 4)))
    assert result.action == 'LOOK' and result.role == 'reference'


@pytest.mark.parametrize('uncertainty,action', [(0., 'ASK'), (.2, 'LOOK')])
def test_near_tie_or_overlapping_intervals_never_force_ranked_winner(uncertainty, action):
    result = resolve_task(task('go to white chair closest to green table'), memory(
        obj('c0', 'chair', 1, color='white', uncertainty=uncertainty),
        obj('c1', 'chair', 1.1, color='white', uncertainty=uncertainty),
        obj('t0', 'table', 0, color='green')), tie_margin_m=.15)
    assert result.action == action and result.certificate is None


@pytest.mark.parametrize('x,expected', [(9., 'LOOK'), (100., 'NAVIGATE')])
def test_only_pending_candidate_that_could_change_nearest_winner_blocks(x, expected):
    pending = obj('candidate', 'chair', x, color='white', confirmed=False)
    result = resolve_task(task('go to white chair closest to green table'), memory(*scene(), pending))
    assert result.action == expected


def test_unrelated_and_wrong_color_pending_do_not_block_white_task():
    result = resolve_task(task('go to white chair closest to green table'), memory(
        *scene(), obj('pending_person', 'person', 10, confirmed=False),
        obj('pending_black', 'chair', 10, color='black', confirmed=False)))
    assert result.action == 'NAVIGATE' and result.selected_id == 'chair_1'


def test_pending_with_invalid_geometry_cannot_be_declared_far_away():
    pending = replace(obj('pending', 'chair', 100, color='white', confirmed=False), geometry_valid=False)
    result = resolve_task(task('go to white chair closest to green table'), memory(*scene(), pending))
    assert result.action == 'LOOK'
    near = resolve_task(task('go to white chair near green table'), memory(
        obj('c', 'chair', 9.5, color='white'), scene()[-1], pending))
    assert near.action == 'LOOK'


def test_near_threshold_uses_uncertainty_and_any_differs_from_unique():
    supported = obj('c0', 'chair', 1, color='white')
    pending = obj('c1', 'chair', 1.5, color='white', uncertainty=.2)
    anchor = obj('t', 'table', 0, color='green')
    snapshot = memory(supported, pending, anchor)
    assert resolve_task(task('go to the white chair near green table'), snapshot).action == 'LOOK'
    assert resolve_task(task('go to any white chair near green table'), snapshot).selected_id == 'c0'
    assert resolve_task(task('go to any white chair near green table'), snapshot,
                        near_distance_m=.5).action == 'SEARCH'


def test_unique_two_supported_candidates_asks_any_selects_supported_only():
    snapshot = memory(*scene())
    unique = resolve_task(task('go to the white chair'), snapshot)
    assert unique.action == 'ASK' and set(unique.candidate_ids) == {'chair_0', 'chair_1'}
    assert resolve_task(task('go to any white chair'), snapshot).selected_id in unique.candidate_ids


@pytest.mark.parametrize('requested_color', ['white', 'purple'])
def test_verified_black_vetoes_model_echo_and_exact_id_constraints(requested_color):
    black = obj('chair_0', 'chair', 1, color='black')
    echo = ConstraintEvidence('color', SUPPORTED, expected=requested_color, observed=requested_color,
                              source_kind='request_history', observation_ids=('echo',), stamp_ns=100)
    black = replace(black, attribute_evidence=black.attribute_evidence+(echo,))
    result = resolve_task(task('go to the '+requested_color+' chair_0'), memory(black))
    assert result.action == 'SEARCH' and result.selected_id is None
    assert resolve_task(task('go to chair_0'), memory(black)).action == 'NAVIGATE'


def test_request_history_alone_cannot_establish_color():
    echo = obj('chair_0', 'chair', 1, color='white', source_kind='request_history')
    assert resolve_task(task('go to white chair'), memory(echo)).action == 'LOOK'


def test_certificate_invalidates_for_task_dependencies_not_unrelated_heartbeats():
    spec = task('go to white chair closest to green table')
    snapshot = memory(*scene())
    certificate = resolve_task(spec, snapshot).certificate
    unrelated = replace(snapshot, objects=snapshot.objects+(obj('pending', 'person', 100, confirmed=False),),
                        memory_version=99, stamp_ns=2000)
    assert task_evidence_signature(spec, snapshot) == task_evidence_signature(spec, unrelated)
    assert validate_certificate(certificate, spec, unrelated)[0]
    changes = [replace(snapshot, map_epoch=1), replace(snapshot, geometry_version=1),
               replace(snapshot, objects=(snapshot.objects[0], replace(snapshot.objects[1], position=(5., 0.)))+snapshot.objects[2:]),
               replace(snapshot, objects=snapshot.objects+(obj('p', 'chair', 9, color='white', confirmed=False),)),
               replace(snapshot, objects=(replace(snapshot.objects[0], image_ids=('new-image',)),)+snapshot.objects[1:])]
    for changed in changes:
        assert not validate_certificate(certificate, spec, changed)[0]
    assert not validate_certificate(certificate, refine_task(spec, 'target', 'chair_1'), snapshot)[0]


def test_snapshot_copies_mutable_containers_and_rejects_duplicate_current_identity():
    items = [obj('c', 'chair', 1)]
    snapshot = MemorySnapshot(items, robot_position=[0, 0])
    items.clear()
    assert len(snapshot.objects) == 1 and snapshot.robot_position == (0., 0.)
    with pytest.raises(FrozenInstanceError):
        snapshot.objects[0].position = (9., 9.)
    with pytest.raises(ValueError, match='one accepted current'):
        memory(snapshot.objects[0], replace(snapshot.objects[0], occurrence_id='c@1'))


def historical_scene():
    old_chair = obj('chair_0', 'chair', 0, color='white', occurrence='chair@old', status='historical')
    old_table = obj('table_0', 'table', 1, color='green', occurrence='table@old', status='historical')
    current_chair = obj('chair_0', 'chair', 10, color='white', occurrence='chair@new')
    current_table = obj('table_0', 'table', 20, color='green', occurrence='table@new')
    history = HistoricalRelation(old_chair, old_table, 100, 200, distance_m=1.,
                                 observation_ids=('old-chair', 'old-table'))
    return memory(current_chair, current_table, history=(history,))


def test_history_uses_both_old_occurrences_but_selects_current_target_location():
    spec = task('go to the white chair that was next to the green table')
    snapshot = historical_scene()
    result = resolve_task(spec, snapshot)
    assert result.action == 'NAVIGATE' and result.certificate.position == (10., 0.)
    assert result.certificate.occurrence_id == 'chair@new'
    assert result.certificate.historical_occurrence_ids == ('chair@old', 'table@old')
    assert result.measurements[0].distance_m == 1. and result.measurements[0].temporal == 'past'
    moved_anchor_now = replace(snapshot, objects=(snapshot.objects[0], replace(snapshot.objects[1], position=(100., 0.))))
    assert validate_certificate(result.certificate, spec, moved_anchor_now)[0]


def test_history_without_current_location_searches_and_never_uses_old_goal():
    snapshot = historical_scene()
    snapshot = replace(snapshot, objects=(snapshot.objects[1],))
    result = resolve_task(task('go to chair that was near green table'), snapshot)
    assert result.action == 'SEARCH' and result.certificate is None
    assert result.candidate_ids == ('chair_0',)


def test_missing_or_noncontemporaneous_history_cannot_be_invented_from_current_geometry():
    snapshot = historical_scene()
    result = resolve_task(task('go to chair that was near green table'), replace(snapshot, history=()))
    assert result.action == 'UNCONFIRMED'
    with pytest.raises(ValueError):
        HistoricalRelation(snapshot.objects[0], snapshot.objects[1], 200, 100)
    unknown = replace(snapshot.history[0], state=UNKNOWN)
    assert resolve_task(task('go to chair that was near green table'),
                        replace(snapshot, history=(unknown,))).action == 'UNCONFIRMED'


def test_incompatible_epoch_is_unknown_not_current_target():
    result = resolve_task(task('go to chair_0'), memory(obj('chair_0', 'chair', 1, epoch=1)))
    assert result.action == 'LOOK' and result.certificate is None


@pytest.mark.parametrize('change', [dict(position=(999.,999.)), dict(geometry_version=99),
                                  dict(occurrence_version=99), dict(evidence_version=99)])
def test_certificate_selected_fields_cannot_be_replaced_even_with_copied_signature(change):
    spec=task('go to white chair closest to green table')
    snapshot=memory(*scene())
    certificate=resolve_task(spec,snapshot).certificate
    assert not validate_certificate(replace(certificate,**change),spec,snapshot)[0]


def test_future_dated_geometry_cannot_establish_current_target():
    future=replace(obj('chair_0','chair',1),stamp_ns=2000)
    assert resolve_task(task('go to any chair'),memory(future)).action=='LOOK'


@pytest.mark.parametrize('phrase',['go to the white chair near green table',
                                   'go to the white chair closest to green table'])
def test_future_dated_pending_cannot_be_assumed_far_away(phrase):
    future=replace(obj('future','chair',100,color='white',confirmed=False),stamp_ns=2000)
    good=obj('c','chair',.5,color='white')
    anchor=obj('t','table',0,color='green')
    assert resolve_task(task(phrase),memory(good,anchor,future)).action=='LOOK'


@pytest.mark.parametrize('selection,expected',[('nearest','chair_0'),('farthest','chair_1')])
def test_fixed_request_origin_survives_robot_navigation_but_not_target_change(selection,expected):
    spec=replace(task('go to the '+selection+' white chair'),robot_origin=(0.,0.))
    snapshot=memory(*scene())
    resolved=resolve_task(spec,snapshot)
    moved_robot=replace(snapshot,robot_position=(9.,0.))
    assert resolved.selected_id==expected
    assert resolve_task(spec,moved_robot).selected_id==expected
    assert validate_certificate(resolved.certificate,spec,moved_robot)[0]
    moved_target=replace(moved_robot,objects=(replace(snapshot.objects[0],position=(7.,1.)),)+snapshot.objects[1:])
    assert not validate_certificate(resolved.certificate,spec,moved_target)[0]
    refined=refine_task(spec,'target',expected)
    assert refined.robot_origin==(0.,0.)


def test_unbound_pure_ranking_still_uses_current_robot_pose():
    spec=task('go to nearest white chair')
    snapshot=memory(*scene())
    assert resolve_task(spec,snapshot).selected_id=='chair_0'
    assert resolve_task(spec,replace(snapshot,robot_position=(9.,0.))).selected_id=='chair_1'


@pytest.mark.parametrize('different_anchor',[False,True])
def test_current_known_color_contradiction_is_excluded_before_historical_ambiguity(different_anchor):
    snapshot=historical_scene()
    extra_old=obj('chair_1','chair',0,color='white',occurrence='second@old',status='historical')
    extra_current=obj('chair_1','chair',15,color='black',occurrence='second@new')
    old_reference=(obj('table_1','table',1,color='green',occurrence='second-table@old',status='historical')
                   if different_anchor else snapshot.history[0].reference)
    extra_history=HistoricalRelation(extra_old,old_reference,100,200,distance_m=1.,
                                    observation_ids=('other-old-chair','other-old-table'))
    snapshot=replace(snapshot,objects=snapshot.objects+(extra_current,),history=snapshot.history+(extra_history,))
    result=resolve_task(task('go to white chair that was near green table'),snapshot)
    assert result.action=='NAVIGATE' and result.selected_id=='chair_0'
    assert result.reference_ids==('table_0',)
    assert any(p.entity_id=='chair_1' and p.constraint=='target.color' and p.state==CONTRADICTED
               for p in result.constraints)


def test_unknown_current_color_is_not_dropped_from_historical_ambiguity():
    snapshot=historical_scene()
    extra_old=obj('chair_1','chair',0,color='white',occurrence='second@old',status='historical')
    extra_current=obj('chair_1','chair',15,occurrence='second@new')
    extra_history=HistoricalRelation(extra_old,snapshot.history[0].reference,100,200,distance_m=1.,
                                    observation_ids=('other-old-chair','old-table'))
    snapshot=replace(snapshot,objects=snapshot.objects+(extra_current,),history=snapshot.history+(extra_history,))
    result=resolve_task(task('go to white chair that was near green table'),snapshot)
    assert result.action=='ASK' and set(result.candidate_ids)=={'chair_0','chair_1'}
