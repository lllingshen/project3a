"""Actual memory/coordinator/observer payload contract; no simulator or GT."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from test_semantic_memory_bridge import FakeNode, add
from tb3_coordinator.final_project import FinalProjectMixin
from tb3_locateanything.semantic_search_planner import SearchContext
from tb3_query.task_spec import ObjectSpec, TaskSpec
from tb3_query.relation_resolver import resolve_task
from tb3_query.semantic_codec import snapshot_to_dict


def produced_context():
    sensor = FakeNode()
    add(sensor, 1)
    add(sensor, 2)
    snapshot = sensor._final_snapshot()
    spec = TaskSpec('task_contract', 0, 'go to the white chair near the green table',
                    ObjectSpec('chair', (('color', 'white'),)),
                    ObjectSpec('table', (('color', 'green'),)), 'near')
    messages = []
    coordinator = SimpleNamespace(
        _task=SimpleNamespace(spec=spec, state='SEARCH'), _final_context_started=0,
        _search_memory={'semantic_snapshot': snapshot_to_dict(snapshot)},
        _semantic_context=SimpleNamespace(publish=messages.append),
        get_parameter=lambda name: SimpleNamespace(value='semantic'))
    coordinator._final_snapshot_current = lambda: FinalProjectMixin._final_snapshot_current(coordinator)
    coordinator._final_resolution = asdict(resolve_task(spec, coordinator._final_snapshot_current()))
    FinalProjectMixin._final_publish_context(coordinator)
    return json.loads(messages[-1].data), snapshot


def test_actual_memory_coordinator_context_is_accepted_without_provenance_rewriting():
    raw, snapshot = produced_context()
    assert raw['reference_status'] == 'SUPPORTED'
    ids = snapshot.objects[0].observation_ids
    assert ids == ('view_0:10.000,10.000,80.000,80.000:table',
                   'view_1:10.000,10.000,80.000,80.000:table')
    parsed = SearchContext.parse(raw)
    assert parsed.reference_observations == ids
    assert parsed.reference_xy == snapshot.objects[0].position
    assert parsed.geometry_version == snapshot.geometry_version
    assert parsed.reference_geometry_version == snapshot.objects[0].geometry_version
    assert parsed.target_attributes == (('color', 'white'),)
    assert parsed.relation == 'near' and parsed.map_epoch == snapshot.map_epoch


@pytest.mark.parametrize('invalid', ['', 'x'*129, 'view\nforged', 'view/../path', 42])
def test_source_observation_identifier_remains_bounded_and_safe(invalid):
    raw, _ = produced_context()
    raw['reference']['observation_ids'] = [invalid]
    with pytest.raises(ValueError, match='observation_id'):
        SearchContext.parse(raw)


@pytest.mark.parametrize('field', ['task_id', 'object_id'])
def test_observation_punctuation_does_not_relax_owner_identifiers(field):
    raw, _ = produced_context()
    if field == 'object_id':
        raw['reference'][field] = 'owner,invalid'
    else:
        raw[field] = 'owner,invalid'
    with pytest.raises(ValueError):
        SearchContext.parse(raw)
