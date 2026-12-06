"""Pure deterministic grammar/schema tests; no ROS, model or runtime claims."""
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/tb3_query'))
from tb3_query.task_spec import (ObjectSpec, TaskSpec, UnsupportedTask, parse_task,
                                 refine_task, task_from_dict)


@pytest.mark.parametrize('phrase,selection', [
    ('go to a table', 'any'), ('move to any matching white chair', 'any'),
    ('go to the white chair', 'unique'), ('find exactly one green table', 'unique'),
    ('go to the nearest person', 'nearest'), ('go to the farthest person', 'farthest'),
    ('go to the person closest to me', 'nearest')])
def test_selection_semantics_are_explicit(phrase, selection):
    spec = parse_task(phrase, task_id='task')
    assert spec.selection == selection and spec.original_text == phrase


def test_target_and_reference_bind_independently():
    spec = parse_task('go to the white chair closest to the green table', task_id='task')
    assert spec.target == ObjectSpec('chair', (('color', 'white'),))
    assert spec.reference == ObjectSpec('table', (('color', 'green'),))
    assert spec.relation == 'nearest_to' and spec.selection == 'unique'


@pytest.mark.parametrize('phrase', [
    'go to the chair that was next to the green table',
    'go to the chair that used to be near the green table'])
def test_history_keeps_relation_time_separate(phrase):
    task = parse_task(phrase, task_id='history')
    assert task.temporal == 'past' and task.relation == 'near'


def test_id_is_identity_syntax_not_a_class_assertion():
    task = parse_task('go to the white chair_0', task_id='id')
    assert task.target.object_id == 'chair_0' and task.target.category is None
    assert task.target.attributes == (('color', 'white'),)


@pytest.mark.parametrize('phrase', [
    'go to the chair not near the table', 'go to the chair without blue color',
    'go to the chair left of the table', 'go to the chair rightmost',
    'go to the chair between the tables', 'go to the chair closest to the table near the person',
    'go to the orange chair', 'go to the gray chair', 'go to the brown chair',
    'go to the tall white chair', 'go to the shiny blue table',
    'go to the white and blue chair', 'go to the chair in the robot frame',
    'go to the chair that was closest to the table',
    'go to the nearest chair near the table', 'go to the loading door'])
def test_unsupported_constraints_are_never_silently_dropped(phrase):
    with pytest.raises(UnsupportedTask):
        parse_task(phrase, task_id='unsupported')


def test_registry_is_not_expanded_by_parser_synonyms():
    with pytest.raises(UnsupportedTask, match='unregistered'):
        parse_task('go to the extinguisher near the rack', task_id='t', categories=['chair', 'table'])
    task = parse_task('go to the extinguisher near the rack', task_id='t',
                      categories=['fire extinguisher', 'storage rack'])
    assert task.target.category == 'fire_extinguisher' and task.reference.category == 'storage_rack'


def test_function_vocabulary_is_a_finite_configured_prior():
    task = parse_task('go to the object that can put out fire', task_id='t')
    assert task.target.category == 'fire_extinguisher'
    with pytest.raises(UnsupportedTask):
        parse_task('go to the object that can cure illness', task_id='t')


def test_refinement_preserves_hard_constraints_and_role_independence():
    task = parse_task('go to the white chair closest to the green table', task_id='t')
    refined = refine_task(task, 'reference', 'table_2')
    assert refined.task_revision == 1 and refined.task_id == task.task_id
    assert refined.original_text == task.original_text and refined.target == task.target
    assert refined.reference.object_id == 'table_2'
    assert refined.reference.attributes == task.reference.attributes
    selected = refine_task(refined, 'target', 'chair_3')
    assert selected.task_revision == 2 and selected.target.attributes == task.target.attributes
    assert task.reference.object_id is None


def test_task_schema_roundtrip_and_strict_unknown_fields():
    task = parse_task('go to the white chair closest to green table', task_id='t')
    assert task_from_dict(asdict(task)) == task
    with pytest.raises(ValueError):
        task_from_dict(dict(asdict(task), hidden_negation=True))
    with pytest.raises(ValueError):
        refine_task(parse_task('go to chair_0', task_id='t'), 'reference', 'table_0')
    with pytest.raises(ValueError):
        TaskSpec('t', -1, 'chair', ObjectSpec('chair'))


def test_mutable_input_attributes_are_frozen():
    attrs = [['color', 'white']]
    role = ObjectSpec('chair', attrs)
    attrs[0][1] = 'black'
    assert role.attributes == (('color', 'white'),)


@pytest.mark.parametrize('field,value',[('original_text',None),('schema_version',True),('task_revision',False)])
def test_task_decode_rejects_scalar_type_coercion(field,value):
    from dataclasses import asdict
    from tb3_query.task_spec import task_from_dict
    data=asdict(parse_task('go to chair',task_id='typed'))
    data[field]=value
    with pytest.raises(ValueError):task_from_dict(data)


def test_task_decode_rejects_nontext_category():
    from dataclasses import asdict
    from tb3_query.task_spec import task_from_dict
    data=asdict(parse_task('go to chair',task_id='typed'))
    data['target']['category']=123
    with pytest.raises(ValueError):task_from_dict(data)


@pytest.mark.parametrize('value',[(True,0),(float('nan'),0),[1,2,3],'1,2'])
def test_invalid_robot_reference_origin_rejected(value):
    from dataclasses import replace
    with pytest.raises(ValueError):replace(parse_task('go to nearest chair',task_id='x'),robot_origin=value)


def test_robot_origin_json_roundtrip_and_only_ranking_semantics():
    from dataclasses import replace,asdict
    from tb3_query.task_spec import task_from_dict
    spec=replace(parse_task('go to farthest person',task_id='x'),robot_origin=[1,2])
    assert task_from_dict(asdict(spec))==spec and spec.robot_origin==(1.,2.)
    with pytest.raises(ValueError):replace(parse_task('go to chair',task_id='x'),robot_origin=(1.,2.))
