"""Frozen sensor-map/ownership tests; no simulator or semantic-success claims."""
from dataclasses import replace
import math

import pytest

from tb3_locateanything.observation_planner import CameraFraming, Grid
from tb3_locateanything.semantic_search_planner import (
    InspectedCoverage, SearchContext, SearchWeights, SemanticSearchPlanner)


def context(**changes):
    data = dict(task_id="test-task", task_revision=1, active=True, mode="semantic", map_epoch=2,
                target=dict(category="chair", attributes={"color": "white"}), relation="near",
                reference_status="SUPPORTED", reference=dict(object_id="table_0", position=[2., 0.],
                    geometry_version=3, observation_ids=["view-2", "view-5"]), geometry_version=4)
    data.update(changes)
    return SearchContext.parse(data)


def grid():
    return Grid(120, 120, .1, -6., -6., 0., [0]*14400)


def camera():
    return CameraFraming(640, 300., 320., 0., 0., 0., .15, .15)


def event(c, **changes):
    raw = dict(task_id=c.task_id, task_revision=c.task_revision, map_epoch=c.map_epoch,
               reference_geometry_version=c.reference_geometry_version, geometry_version=c.geometry_version,
               stamp_ns=9_000_000_000, observation_id="view-10", pose=[0., 0., 0.],
               camera_usable=True, perception_success=True, occluded=False)
    raw.update(changes)
    return raw


@pytest.mark.parametrize("changes", [
    {"active": "true"}, {"task_revision": True}, {"map_epoch": -1},
    {"mode": "oracle"}, {"reference_status": "UNKNOWN"},
    {"reference": dict(object_id="table_0", position=[2., float("nan")], geometry_version=1, observation_ids=["v1"])},
    {"reference": dict(object_id="table_0", position=[2., 0.], geometry_version=1, observation_ids=[])},
    {"target": dict(category="chair", attributes={"color": ["white"]})},
])
def test_context_rejects_unowned_unverified_or_invalid_geometry(changes):
    with pytest.raises(ValueError):
        context(**changes)


def test_frozen_map_reference_change_changes_ranked_pose_and_heading():
    maps, planner = grid(), SemanticSearchPlanner()
    left = context(reference=dict(object_id="table_left", position=[-3., 0.], geometry_version=3, observation_ids=["left-view"]))
    right = context(reference=dict(object_id="table_right", position=[3., 0.], geometry_version=3, observation_ids=["right-view"]))
    kwargs = dict(maps=maps, costs=maps, robot=(0., 0.), camera=camera(),
                  frontiers=[(-2., 0., math.pi), (2., 0., 0.)], now_ns=10**10)
    a, b = planner.rank(left, **kwargs), planner.rank(right, **kwargs)
    assert a and b and a[0]["pose"][0] < 0 < b[0]["pose"][0]
    assert a[0]["reference_id"] == "table_left" and b[0]["reference_id"] == "table_right"
    assert a[0]["components"]["region"] > 0 and b[0]["components"]["region"] > 0
    assert all(0 <= v <= 1 for row in a+b for v in row["components"].values())


def test_geometric_ablation_preserves_pool_and_disables_only_reference_weight():
    maps, planner, c = grid(), SemanticSearchPlanner(), context()
    args = maps, maps, (-3., 0.), camera()
    semantic = planner.rank(c, *args, now_ns=10**10)
    geometric = planner.rank(replace(c, mode="geometric"), *args, now_ns=10**10)
    assert {r["candidate_id"] for r in semantic} == {r["candidate_id"] for r in geometric}
    by_id = {r["candidate_id"]: r for r in geometric}
    for row in semantic:
        assert row["score"]-by_id[row["candidate_id"]]["score"] == pytest.approx(3*row["components"]["region"])


def test_unknown_reference_uses_frontiers_without_fake_anchor_or_ring():
    c = context(reference_status="UNKNOWN", reference=None, search_class="table")
    maps = grid()
    ranked = SemanticSearchPlanner().rank(c, maps, maps, (0., 0.), camera(),
        frontiers=[(-2., 0., 0.), (1., 0., 0.)], now_ns=10**10)
    assert len(ranked) == 2 and ranked[0]["pose"][:2] == (1., 0.)
    assert all(row["kind"] == "frontier" and row["components"]["region"] == 0 for row in ranked)
    assert ranked[0]["fallback"] == "no_verified_reference_geometric_fallback"


def test_inspection_focus_does_not_dispatch_unrelated_frontier():
    c, maps = context(pending_ids=["chair_1"]), grid()
    ranked = SemanticSearchPlanner().rank(c, maps, maps, (0., 0.), camera(),
        frontiers=[(.5, 0., 0.)], supplemental=[
            dict(track_id="chair_1", pose=(1., 1., 0.)), dict(track_id="person_0", pose=(.2, 0., 0.))])
    assert len(ranked) == 1 and ranked[0]["track_id"] == "chair_1"


def test_blocked_and_disconnected_candidates_cannot_win_by_semantic_score():
    maps = grid()
    for row in range(maps.height):
        maps.data[row*maps.width+65] = 100  # Wall at x=.5 separates robot and reference.
    ranked = SemanticSearchPlanner().rank(context(), maps, maps, (0., 0.), camera(), now_ns=10**10)
    assert all(row["pose"][0] < .5 for row in ranked)
    assert all(maps.value(*row["pose"][:2]) == 0 for row in ranked)
    blocked = replace(maps, data=[100]*len(maps.data))
    assert SemanticSearchPlanner().rank(context(), blocked, blocked, (0., 0.), camera()) == []


@pytest.mark.parametrize("changes", [
    {"perception_success": False}, {"camera_usable": False}, {"occluded": True},
    {"occluded": None}, {"stamp_ns": 1}, {"stamp_ns": 11_000_000_000},
    {"task_revision": 2}, {"map_epoch": 3}, {"map_epoch": True},
    {"reference_geometry_version": 9}, {"geometry_version": 9}, {"task_id": "old"},
])
def test_arrival_failure_occlusion_old_frame_or_wrong_owner_never_marks_coverage(changes):
    c, coverage = context(), InspectedCoverage()
    assert not coverage.admit(c, event(c, **changes), 10**10, grid())
    assert coverage.views == []


def test_coverage_requires_successful_new_input_and_rejects_duplicate_image():
    c, coverage, maps = context(), InspectedCoverage(), grid()
    assert coverage.views == []  # Reaching a pose has no admission API.
    assert coverage.admit(c, event(c), 10**10, maps)
    assert not coverage.admit(c, event(c), 10**10, maps)
    assert len(coverage.views) == 1
    assert coverage.repeat_penalty((0., 0., 0.)) == pytest.approx(1.)
    assert coverage.repeat_penalty((0., 0., math.pi)) == 0.


def test_coverage_expires_on_relevant_map_change_not_unrelated_cells_or_heartbeat():
    c, coverage, maps = context(), InspectedCoverage(), grid()
    coverage.admit(c, event(c), 10**10, maps)
    coverage.bind(c)
    maps.data[0] = 100
    coverage.prune(11*10**9, maps)
    assert len(coverage.views) == 1
    col, row = maps.cell(1., 0.)
    maps.data[row*maps.width+col] = 100
    coverage.prune(12*10**9, maps)
    assert not coverage.views


@pytest.mark.parametrize("change", [{"map_epoch": 4}, {"task_revision": 2}, {"geometry_version": 10},
                                     {"reference_geometry_version": 10}])
def test_movement_map_epoch_and_revised_question_invalidate_coverage(change):
    c, coverage = context(), InspectedCoverage()
    coverage.admit(c, event(c), 10**10, grid())
    coverage.bind(replace(c, **change))
    assert not coverage.views


def test_failures_and_coverage_have_bounded_freshness_without_false_absence():
    c, coverage, maps = context(), InspectedCoverage(), grid()
    coverage.admit(c, event(c), 10**10, maps)
    coverage.failed((0., 0., 0.), 10**10)
    assert coverage.failure_penalty((0., 0., 0.)) == 1.
    coverage.prune(101*10**9, maps)
    assert not coverage.views and not coverage.failures


def test_score_weights_are_finite_and_do_not_relax_feasibility():
    with pytest.raises(ValueError):
        SearchWeights(region=float("nan"))
    with pytest.raises(ValueError):
        SearchWeights(path_scale_m=0.)


def test_depth_gate_rejects_empty_unusable_near_wall_and_occluded_reference():
    import numpy as np
    from tb3_locateanything.semantic_search_planner import coverage_visibility
    calibration = (100., 100., 80., 60.)
    depth = np.full((120,160), 4., np.float32)
    assert coverage_visibility(depth, calibration, (0.,0.,3.))['occluded'] is False
    assert coverage_visibility(depth, calibration)['camera_usable'] is True
    blocked = coverage_visibility(depth*.4, calibration, (0.,0.,4.))
    assert blocked['camera_usable'] is True and blocked['occluded'] is True
    assert coverage_visibility(depth*.1, calibration)['occluded'] is True
    bad = coverage_visibility(np.full_like(depth,np.nan), calibration)
    assert bad['camera_usable'] is False and bad['occluded'] is True


def test_depth_gate_rejects_reference_outside_fov_and_reports_thresholds():
    import numpy as np
    from tb3_locateanything.semantic_search_planner import coverage_visibility
    depth=np.full((120,160),4.,np.float32)
    for point in ((5.,0.,1.),(0.,0.,-1.)):
        result=coverage_visibility(depth,(100.,100.,80.,60.),point)
        assert result['occluded'] is True
    result=coverage_visibility(depth,(100.,100.,80.,60.),(0.,0.,3.))
    assert result['measurements']['min_valid_fraction']==.4
    assert result['measurements']['nearest_region_depth_m']==1.8
    assert 'proxy' in result['reason']


def test_old_or_failed_image_cannot_be_coverage_even_if_its_depth_is_clear():
    c=context();coverage=InspectedCoverage();maps=grid()
    coverage.bind(c, 9_000_000_001)
    assert not coverage.admit(c,event(c),10_000_000_000,maps)
    assert not coverage.admit(c,event(c,stamp_ns=10_000_000_000,perception_success=False),10_000_000_000,maps)
    assert not coverage.views
