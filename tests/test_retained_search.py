"""Deterministic UNIT checks for retained-search ownership and finite budgets.

The clock is fake. These tests do not execute ROS, Gazebo or model inference
and cannot establish semantic correctness or navigation success.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/tb3_coordinator"))

from tb3_coordinator.retained_search import RetainedSearch


@pytest.fixture
def search():
    wall = [100.0]
    state = RetainedSearch(clock=lambda: wall[0], budget_sec=240.0,
                           max_attempts=6, min_explore_sec=10.0,
                           session_id="test-session")
    return state, wall


def test_no_match_retains_full_attributes_and_requires_exploration_window(search):
    state, wall = search
    original = "Move to the blue chair."
    first = state.start(original)
    assert state.accept_result(first, "no_target") == "searching"
    assert state.command == original and state.busy
    wall[0] += 9.9
    assert state.next_attempt() is None
    wall[0] += .1
    second = state.next_attempt()
    assert second and second != first and state.command == original


def test_retry_does_not_reset_wall_budget(search):
    state, wall = search
    first = state.start("go to the person")
    state.accept_result(first, "no_target")
    wall[0] = 330.0
    second = state.next_attempt()
    assert second
    state.accept_result(second, "no_target")
    wall[0] = 340.0
    assert state.expired()
    assert state.next_attempt() is None


def test_attempt_budget_terminates_even_if_wall_clock_has_time_left(search):
    state, wall = search
    token = state.start("go to the person")
    for number in range(1, 7):
        outcome = state.accept_result(token, "no_target")
        if number < 6:
            assert outcome == "searching"
            wall[0] += 10.0
            token = state.next_attempt()
            assert token
        else:
            assert outcome == "exhausted"
    assert not state.expired()
    assert state.next_attempt() is None


@pytest.mark.parametrize("outcome", ["error", "unsupported"])
def test_infrastructure_or_unsupported_result_never_enters_search(search, outcome):
    state, _ = search
    token = state.start("go to the person")
    assert state.accept_result(token, outcome) == outcome
    assert state.next_attempt() is None


def test_same_text_late_result_cannot_select_new_command(search):
    state, _ = search
    old = state.start("go to the person")
    state.finish()
    current = state.start("go to the person")
    assert current != old
    assert state.accept_result(old, "selected") == "stale"
    assert state.token == current and state.phase == "querying"


def test_result_from_earlier_attempt_is_rejected(search):
    state, wall = search
    first = state.start("go to the person")
    state.accept_result(first, "no_target")
    wall[0] += 10.0
    second = state.next_attempt()
    assert state.accept_result(first, "selected") == "stale"
    assert state.token == second


def test_busy_rejection_does_not_replace_command_or_budget(search):
    state, wall = search
    first = state.start("go to the blue chair")
    state.accept_result(first, "no_target")
    wall[0] += 20.0
    with pytest.raises(ValueError, match="busy"):
        state.start("go to the red chair")
    assert state.command == "go to the blue chair"
    wall[0] = 340.0
    assert state.expired()


def test_finish_allows_later_valid_request_with_fresh_identity(search):
    state, _ = search
    first = state.start("go to the person")
    state.accept_result(first, "error")
    state.finish()
    assert not state.busy
    later = state.start("go to chair_0")
    assert later != first
    assert state.accept_result(later, "selected") == "selected"
    assert state.busy  # final navigation still owns the task until finish()


def test_duplicate_result_does_not_restart_search_window(search):
    state, wall = search
    token = state.start("go to the person")
    state.accept_result(token, "no_target")
    wall[0] += 9.0
    assert state.accept_result(token, "no_target") == "stale"
    wall[0] += 1.0
    assert state.next_attempt()


def test_success_arriving_after_budget_is_rejected_before_heartbeat_runs(search):
    state, wall = search
    token = state.start("go to the person")
    wall[0] = 340.001
    assert state.accept_result(token, "selected") == "exhausted"
    assert state.phase != "selected"


@pytest.mark.parametrize("changes", [{"budget_sec": 0}, {"max_attempts": 0},
                                     {"min_explore_sec": 0}, {"budget_sec": float("inf")}])
def test_unbounded_or_invalid_configuration_is_rejected(changes):
    params = dict(budget_sec=240.0, max_attempts=6, min_explore_sec=10.0)
    params.update(changes)
    with pytest.raises(ValueError):
        RetainedSearch(**params)
