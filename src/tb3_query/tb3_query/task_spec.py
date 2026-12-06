"""Finite, lossless request grammar for the opt-in final-project profile.

Grammar: [go/move/navigate to | find] [any/a/an/the/exactly one]
         [nearest/farthest] [color] category-or-ID
         [(that was | that used to be) near/next to | closest/nearest to] object.

``nearest person`` is robot-relative; ``chair closest to table`` is not.
Unknown words, negation, nested relations and unspecified left/right frames
are rejected. Registry membership must be supplied from the runtime inventory;
the default vocabulary is the union of existing project scenes, not discovery.
"""
from dataclasses import dataclass, replace
import re
import math
from typing import Optional, Tuple


DEFAULT_CATEGORIES = ('chair', 'person', 'table', 'trash_can', 'forklift',
                      'fire_extinguisher', 'storage_rack')
COLORS = ('white', 'black', 'purple', 'green', 'blue', 'red', 'yellow')
CATEGORY_SYNONYMS = {
    'chairs': 'chair', 'seat': 'chair', 'seats': 'chair', 'people': 'person',
    'persons': 'person', 'tables': 'table', 'trash can': 'trash_can',
    'trash cans': 'trash_can', 'bin': 'trash_can', 'forklifts': 'forklift',
    'extinguisher': 'fire_extinguisher', 'extinguishers': 'fire_extinguisher',
    'fire extinguisher': 'fire_extinguisher', 'fire extinguishers': 'fire_extinguisher',
    'rack': 'storage_rack', 'racks': 'storage_rack', 'storage rack': 'storage_rack',
    'storage racks': 'storage_rack',
}
FUNCTION_PRIORS = {
    'object that can put out fire': 'fire_extinguisher',
    'object that can put out fires': 'fire_extinguisher',
    'object that can lift things': 'forklift',
    'object that can store cargo': 'storage_rack',
    'object that can be used for sitting': 'chair',
}


class UnsupportedTask(ValueError):
    """Explicit language/registry boundary; never an object-absence result."""
    def __init__(self, reason, code='unsupported_language'):
        super().__init__(reason)
        self.code = code


def canonical_category(value):
    text = ' '.join(str(value).strip().lower().replace('_', ' ').split())
    return CATEGORY_SYNONYMS.get(text, text.replace(' ', '_'))


@dataclass(frozen=True)
class ObjectSpec:
    category: Optional[str] = None
    attributes: Tuple[Tuple[str, str], ...] = ()
    object_id: Optional[str] = None

    def __post_init__(self):
        attrs = tuple(tuple(item) for item in self.attributes)
        if any(len(item) != 2 or not all(isinstance(x, str) and x for x in item) for item in attrs):
            raise ValueError('attributes require nonempty (name, value) pairs')
        if len({name for name, _ in attrs}) != len(attrs):
            raise ValueError('duplicate or contradictory attribute constraints')
        if any(name != 'color' or value not in COLORS for name, value in attrs):
            raise UnsupportedTask('only the configured finite color vocabulary is supported')
        if self.category is not None:
            if not isinstance(self.category, str) or not self.category.strip():
                raise ValueError('category must be nonempty text')
            object.__setattr__(self, 'category', canonical_category(self.category))
        if self.object_id is not None and (not isinstance(self.object_id, str) or not self.object_id.strip()):
            raise ValueError('object_id must be nonempty')
        if self.category is None and self.object_id is None:
            raise ValueError('object role needs a category or explicit identity')
        object.__setattr__(self, 'attributes', tuple(sorted(attrs)))


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_revision: int
    original_text: str
    target: ObjectSpec
    reference: Optional[ObjectSpec] = None
    relation: Optional[str] = None
    temporal: str = 'current'
    selection: str = 'unique'
    schema_version: int = 1
    robot_origin: Optional[Tuple[float, float]] = None
    robot_origin_frame: str = 'map'

    @property
    def identity_scope(self):
        """IDs in current requests denote observed tracks, not hidden physical
        identity through an unobserved gap. History requires that continuity.
        """
        return 'physical_history' if self.temporal=='past' else 'current_track'

    def __post_init__(self):
        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError('task_id must be nonempty')
        if type(self.task_revision) is not int or self.task_revision < 0:
            raise ValueError('task_revision must be a nonnegative integer')
        if (not isinstance(self.target, ObjectSpec) or not isinstance(self.original_text, str)
                or not self.original_text.strip()):
            raise ValueError('task requires original text and a typed target')
        if self.reference is not None and not isinstance(self.reference, ObjectSpec):
            raise ValueError('reference must be independently typed')
        if type(self.schema_version) is not int or self.schema_version != 1 or self.selection not in ('any', 'unique', 'nearest', 'farthest'):
            raise UnsupportedTask('unsupported task schema or selection semantics')
        if self.relation not in (None, 'near', 'nearest_to') or self.temporal not in ('current', 'past'):
            raise UnsupportedTask('unsupported relation or temporal qualifier')
        if (self.reference is None) != (self.relation is None):
            raise ValueError('relation and reference must be provided together')
        if self.temporal == 'past' and self.relation != 'near':
            raise UnsupportedTask('historical grammar supports was-near/was-next-to only')
        if self.relation and self.selection in ('nearest', 'farthest'):
            raise UnsupportedTask('combining robot-relative ranking and object-relative relation is unsupported')
        if not isinstance(self.robot_origin_frame,str) or not self.robot_origin_frame:
            raise ValueError('robot reference frame is required')
        if self.robot_origin is not None:
            if (self.selection not in ('nearest', 'farthest')
                    or not isinstance(self.robot_origin, (list, tuple))
                    or len(self.robot_origin) != 2
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in self.robot_origin)):
                raise ValueError('robot_origin requires finite XY for a robot-relative ranking')
            object.__setattr__(self, 'robot_origin', tuple(float(x) for x in self.robot_origin))


_RELATION = re.compile(r'\b(closest to|nearest to|next to|near)\b')
_IDENTITY = re.compile(r'(?:[a-z][a-z0-9_]*_\d+|entity:[a-z0-9_-]+)\Z')


def _object(text, categories):
    text = re.sub(r'^(?:the|a|an|any(?: matching)?|exactly one|one)\s+', '', text).strip()
    if text in FUNCTION_PRIORS:
        category = FUNCTION_PRIORS[text]
        if category not in categories:
            raise UnsupportedTask('function prior maps to an unregistered category: '+category, 'unsupported_category')
        return ObjectSpec(category)
    words = text.split()
    attrs = []
    if words and ('gray' if words[0] == 'grey' else words[0]) in COLORS:
        attrs.append(('color', 'gray' if words[0] == 'grey' else words[0]))
        words.pop(0)
    noun = ' '.join(words)
    if _IDENTITY.fullmatch(noun):
        # A class-prefixed alias is identity syntax, not trusted class evidence.
        return ObjectSpec(attributes=tuple(attrs), object_id=noun)
    category = canonical_category(noun)
    if category not in categories:
        raise UnsupportedTask('unsupported or unregistered object expression: '+text, 'unsupported_category')
    return ObjectSpec(category, tuple(attrs))


def parse_task(text, *, task_id, task_revision=0, categories=DEFAULT_CATEGORIES):
    """Parse the entire phrase; never drop a modifier to obtain a valid task."""
    if not isinstance(text, str) or not text.strip():
        raise UnsupportedTask('empty request')
    original = text
    text = ' '.join(text.lower().strip().rstrip('.!?').split())
    if re.search(r'\b(not|without|except|excluding|neither|nor|isn\'t|don\'t)\b', text):
        raise UnsupportedTask('negation is not supported')
    if re.search(r'\b(left|right|leftmost|rightmost|between|behind|front|north|south|east|west)\b', text):
        raise UnsupportedTask('unsupported relation/reference frame; use near or closest to')
    text = re.sub(r'^(?:please\s+)?(?:go to|move to|navigate to|find)\s+', '', text)
    categories = {canonical_category(x) for x in categories}
    temporal = 'current'
    history = re.search(r'\s+(?:that\s+)?(?:was|used to be)\s+', text)
    if history:
        temporal = 'past'
        text = text[:history.start()] + ' ' + text[history.end():]
    relation_matches = list(_RELATION.finditer(text))
    if len(relation_matches) > 1:
        raise UnsupportedTask('nested or multiple relations are unsupported')
    reference = None
    relation = None
    if relation_matches:
        match = relation_matches[0]
        left = text[:match.start()].strip()
        right = text[match.end():].strip()
        # Robot-relative suffix is explicitly separate from an object role.
        if right in ('me', 'the robot', 'robot'):
            if temporal != 'current' or match.group() not in ('closest to', 'nearest to'):
                raise UnsupportedTask('unsupported robot-relative phrase')
            text = 'nearest ' + re.sub(r'^the\s+', '', left)
        else:
            text = re.sub(r'\s+that is$', '', left)
            reference = _object(right, categories)
            relation = 'nearest_to' if match.group() in ('closest to', 'nearest to') else 'near'
    selection = 'any' if re.match(r'^(?:a|an|any(?: matching)?)\s+', text) else 'unique'
    text = re.sub(r'^(?:the|a|an|any(?: matching)?|exactly one|one)\s+', '', text)
    ranking = re.match(r'^(nearest|closest|farthest|furthest)\s+', text)
    if ranking:
        selection = 'farthest' if ranking.group(1) in ('farthest', 'furthest') else 'nearest'
        text = text[ranking.end():]
    target = _object(text, categories)
    return TaskSpec(task_id, task_revision, original, target, reference,
                    relation, temporal, selection)


def refine_task(spec, role, candidate_id):
    """Bind a clarified identity without dropping original hard constraints."""
    if role not in ('target', 'reference') or getattr(spec, role) is None:
        raise ValueError('clarification role must exist in the original task')
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError('clarification identity must be nonempty')
    refined = replace(getattr(spec, role), object_id=candidate_id.strip())
    return replace(spec, **{role: refined}, task_revision=spec.task_revision+1)


def task_from_dict(value):
    """Strict schema boundary for adapters; no free-form semantic coercion."""
    if not isinstance(value, dict):
        raise ValueError('task must be an object')
    permitted = set(TaskSpec.__dataclass_fields__)
    if set(value)-permitted:
        raise ValueError('unknown task fields')
    data = dict(value)
    for role in ('target', 'reference'):
        item = data.get(role)
        if item is not None:
            if not isinstance(item, dict) or set(item)-set(ObjectSpec.__dataclass_fields__):
                raise ValueError('invalid object role schema')
            data[role] = ObjectSpec(**item)
    return TaskSpec(**data)
