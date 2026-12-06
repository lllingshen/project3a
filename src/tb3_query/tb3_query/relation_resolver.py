"""Cross-view relations over immutable measured support geometry.

This module never consults images, model confidence, simulator truth or object
names. Independent attribute/identity evidence is supplied by the adapters.
Near is a configurable scene-scale threshold, not a universal language fact.
"""
from dataclasses import dataclass
import math
from typing import Optional, Tuple

from .task_spec import ObjectSpec
from .evidence_contract import (
    SUPPORTED, CONTRADICTED, UNKNOWN, ConstraintEvidence, ObjectSnapshot,
    SelectionCertificate, evaluate_object, evidence_state, make_certificate,
    role_relevant, geometry_supported, original_robot_reference,
)


@dataclass(frozen=True)
class RelationMeasurement:
    entity_id: str
    occurrence_id: str
    reference_id: str
    reference_occurrence_id: str
    distance_m: float
    lower_m: float
    upper_m: float
    observation_ids: Tuple[str, ...]
    metric: str = 'euclidean_distance_between_rgbd_support_representatives'
    temporal: str = 'current'


@dataclass(frozen=True)
class Resolution:
    action: str
    reason: str
    candidate_ids: Tuple[str, ...] = ()
    selected_id: Optional[str] = None
    reference_ids: Tuple[str, ...] = ()
    constraints: Tuple[ConstraintEvidence, ...] = ()
    measurements: Tuple[RelationMeasurement, ...] = ()
    certificate: Optional[SelectionCertificate] = None
    role: str = 'target'
    scope: str = 'observed candidate inventory; no claim of global room completeness'
    evidence_needs: tuple = ()


def _measurement(obj, reference, robot, robot_uncertainty):
    point = reference.position if reference else robot
    error = obj.uncertainty_m + (reference.uncertainty_m if reference else robot_uncertainty)
    distance = math.dist(obj.position, point)
    return RelationMeasurement(obj.entity_id, obj.occurrence_id,
                               reference.entity_id if reference else 'robot',
                               reference.occurrence_id if reference else '',
                               distance, max(0., distance-error), distance+error,
                               tuple(sorted(set(obj.observation_ids + (reference.observation_ids if reference else ())))))


def _relation_proof(task, snapshot, obj, measure, state, relation):
    return ConstraintEvidence('target.'+relation, state,
                              expected=relation, observed=f'{measure.distance_m:.6f} m',
                              entity_id=obj.entity_id, occurrence_id=obj.occurrence_id,
                              observation_ids=measure.observation_ids, stamp_ns=obj.stamp_ns,
                              map_epoch=snapshot.map_epoch, task_revision=task.task_revision,
                              memory_version=snapshot.memory_version, geometry_version=snapshot.geometry_version,
                              source_kind='geometry',
                              reason=f'{measure.metric}; interval=[{measure.lower_m:.6f},{measure.upper_m:.6f}] m; '
                                     f'reference={measure.reference_id}/{measure.reference_occurrence_id}')


def _association_look(snapshot, ids, *, evidence=(), measurements=(), refs=(), role='target'):
    # An explicit current target can be used without inheriting history. Only
    # unresolved associations that affect this actual comparison request LOOK.
    needs=tuple(n for n in snapshot.association_needs
                if n['old_entity_id'] in ids and n['candidate_entity_id'] in ids)
    if not needs:return None
    first=needs[0]
    inspect=first['old_entity_id'] if first['kind']=='vacancy' else first['candidate_entity_id']
    return Resolution('LOOK','physical association needs sensor evidence; a user choice cannot establish continuity',
        (inspect,),reference_ids=refs,constraints=tuple(evidence),measurements=tuple(measurements),
        role=role,evidence_needs=(first,))


def resolve_task(task, snapshot, *, near_distance_m=1.5, tie_margin_m=.15,
                 robot_uncertainty_m=0.):
    """Return an evidence-driven action; NAVIGATE always carries a certificate.

    Geometry feasibility here means the supplied geometry_valid judgment.
    The existing Nav2 adapter must still establish a reachable safe approach.
    """
    if (not math.isfinite(near_distance_m) or near_distance_m <= 0
            or not math.isfinite(tie_margin_m) or tie_margin_m < 0
            or not math.isfinite(robot_uncertainty_m) or robot_uncertainty_m < 0):
        raise ValueError('relation thresholds must be finite and nonnegative (near > 0)')
    if task.target.object_id and (task.relation=='nearest_to' or task.selection in ('nearest','farthest')):
        return Resolution('UNSUPPORTED','an explicit target ID cannot narrow a superlative comparison; use the class and relation')
    if task.temporal == 'past':
        return _resolve_history(task, snapshot, near_distance_m, tie_margin_m)
    evidence = []
    measurements = []
    reference = None
    reference_proofs = ()
    if task.reference:
        anchors = []
        pending = []
        for obj in snapshot.objects:
            if not role_relevant(task.reference, obj):
                continue
            proofs = evaluate_object(task.reference, obj, task, snapshot, role_name='reference')
            evidence.extend(proofs)
            state = evidence_state(proofs)
            if state == SUPPORTED:
                anchors.append((obj, proofs))
            elif state == UNKNOWN:
                pending.append(obj)
        association=_association_look(snapshot,{o.entity_id for o,_ in anchors}|{o.entity_id for o in pending},
            evidence=evidence,role='reference')
        if association:return association
        if len(anchors) > 1:
            return Resolution('ASK', 'multiple independently supported reference objects; bind the reference',
                              tuple(o.entity_id for o, _ in anchors), reference_ids=tuple(o.entity_id for o, _ in anchors),
                              constraints=tuple(evidence), role='reference')
        if pending:
            return Resolution('LOOK', 'reference evidence is incomplete; reference uniqueness is not established',
                              tuple(o.entity_id for o in pending), reference_ids=tuple(o.entity_id for o, _ in anchors),
                              constraints=tuple(evidence), role='reference')
        if not anchors:
            return Resolution('SEARCH', 'no supported reference; search for the independently specified reference',
                              constraints=tuple(evidence), role='reference')
        reference, reference_proofs = anchors[0]
    targets = []
    for obj in snapshot.objects:
        if not role_relevant(task.target, obj):
            continue
        proofs = evaluate_object(task.target, obj, task, snapshot)
        state = evidence_state(proofs)
        measure = None
        if reference and obj.entity_id == reference.entity_id:
            proofs += (ConstraintEvidence('target.distinct_from_reference', CONTRADICTED,
                                           entity_id=obj.entity_id, occurrence_id=obj.occurrence_id,
                                           reason='a target cannot be its own spatial reference'),)
            state = CONTRADICTED
        if state != CONTRADICTED and (reference or task.selection in ('nearest', 'farthest')):
            origin = original_robot_reference(task,snapshot)
            measure = _measurement(obj, reference, origin, robot_uncertainty_m)
            measurements.append(measure)
            if task.relation == 'near':
                usable = geometry_supported(obj, snapshot)
                near_state = (UNKNOWN if not usable else SUPPORTED if measure.upper_m <= near_distance_m else
                              CONTRADICTED if measure.lower_m > near_distance_m else UNKNOWN)
                proofs += (_relation_proof(task, snapshot, obj, measure, near_state, 'near'),)
                state = evidence_state(proofs)
        evidence.extend(proofs)
        if state != CONTRADICTED:
            targets.append((obj, proofs, state, measure))
    refs = (reference.entity_id,) if reference else ()
    association=_association_look(snapshot,{row[0].entity_id for row in targets},
        evidence=evidence,measurements=measurements,refs=refs)
    if association:return association
    return _choose(task, snapshot, targets, evidence, measurements, reference_proofs, refs,
                   tie_margin_m=tie_margin_m)


def _choose(task, snapshot, targets, evidence, measurements, reference_proofs, refs,
            *, tie_margin_m, historical_ids=()):
    supported = [row for row in targets if row[2] == SUPPORTED]
    pending = [row for row in targets if row[2] == UNKNOWN]
    def result(action, reason, rows=()):
        return Resolution(action, reason, tuple(row[0].entity_id for row in rows),
                          reference_ids=refs, constraints=tuple(evidence), measurements=tuple(measurements))
    if not supported:
        if pending:
            return result('LOOK', 'potential target requires independent confirmation/attribute/location evidence', pending)
        return result('SEARCH', 'no supported matching target in the observed inventory')
    ranking = task.relation == 'nearest_to' or task.selection in ('nearest', 'farthest')
    selected = None
    if ranking:
        farthest = task.selection == 'farthest'
        supported.sort(key=lambda row: ((-1 if farthest else 1)*row[3].distance_m, row[0].entity_id))
        selected = supported[0]
        winner = selected[3]
        def separated(other):
            return (winner.lower_m > other.upper_m + tie_margin_m if farthest
                    else winner.upper_m + tie_margin_m < other.lower_m)
        uncertain_winner = [row for row in supported[1:] if not separated(row[3])]
        relevant_pending = [row for row in pending
                            if (not geometry_supported(row[0], snapshot)
                                or row[3] is None or not separated(row[3]))]
        if relevant_pending:
            return result('LOOK', 'a pending candidate could change the ranked winner', relevant_pending)
        if uncertain_winner:
            rows = [selected] + uncertain_winner
            action = 'LOOK' if any(row[3].upper_m > row[3].lower_m for row in rows) else 'ASK'
            return result(action, 'distance intervals or configured tie margin overlap; no unique ranked winner', rows)
        relation = 'nearest_to' if task.relation == 'nearest_to' else 'robot_'+task.selection
        proof = _relation_proof(task, snapshot, selected[0], winner, SUPPORTED, relation)
        selected = (selected[0], selected[1]+(proof,), selected[2], selected[3])
        evidence.append(proof)
    elif task.selection == 'any':
        selected = min(supported, key=lambda row: row[0].entity_id)
    elif len(supported) > 1:
        return result('ASK', 'multiple supported targets satisfy a unique-target request; choose an observed identity', supported)
    elif pending:
        return result('LOOK', 'a pending candidate could change uniqueness', pending)
    else:
        selected = supported[0]
    obj, proofs, _, _ = selected
    certificate = make_certificate(task, snapshot, obj, tuple(proofs)+tuple(reference_proofs),
                                   reference_ids=refs, historical_occurrence_ids=historical_ids)
    return Resolution('NAVIGATE', 'all requested constraints supported within the stated observed scope',
                      (obj.entity_id,), obj.entity_id, refs, tuple(evidence), tuple(measurements), certificate)


def _resolve_history(task, snapshot, near_distance_m, tie_margin_m):
    evidence = []
    matches = []
    # Target appearance is tested at the current occurrence below; the past
    # clause binds identity through old category/ID plus a co-temporal relation.
    past_target = ObjectSpec(task.target.category, object_id=task.target.object_id)
    for history in snapshot.history:
        if not role_relevant(past_target, history.subject) or not role_relevant(task.reference, history.reference):
            continue
        subject = history.subject
        reference = history.reference
        target_proofs = evaluate_object(past_target, subject, task, snapshot, role_name='historical_target', historical=True)
        reference_proofs = evaluate_object(task.reference, reference, task, snapshot, role_name='historical_reference', historical=True)
        measure = _measurement(subject, reference, snapshot.robot_position, 0.)
        # Use the recorded consistent historical metric when supplied by F3.
        distance = history.distance_m if history.distance_m is not None else measure.distance_m
        uncertainty = max(history.uncertainty_m, subject.uncertainty_m+reference.uncertainty_m)
        measure = RelationMeasurement(subject.entity_id, subject.occurrence_id,
                                      reference.entity_id, reference.occurrence_id,
                                      distance, max(0., distance-uncertainty), distance+uncertainty,
                                      tuple(sorted(set(history.observation_ids+measure.observation_ids))),
                                      temporal='past')
        state = (SUPPORTED if history.state == SUPPORTED and measure.upper_m <= near_distance_m
                 and history.observation_ids and history.end_ns >= history.start_ns
                 and (not snapshot.stamp_ns or history.end_ns <= snapshot.stamp_ns) else UNKNOWN)
        if history.state == CONTRADICTED or measure.lower_m > near_distance_m:
            state = CONTRADICTED
        relation_proof = _relation_proof(task, snapshot, subject, measure, state, 'historical_near')
        proofs = target_proofs + reference_proofs + (relation_proof,)
        evidence.extend(proofs)
        if evidence_state(proofs) == SUPPORTED:
            matches.append((history, proofs, measure))
    # Historical geometry establishes the old relation, but the unqualified
    # target attributes are current constraints. A known contradiction must
    # not create a target or reference ambiguity. Missing/unknown current
    # evidence remains plausible and is never silently discarded here.
    contradicted_entities = set()
    for entity_id in {h.subject.entity_id for h, _, _ in matches}:
        current = next((o for o in snapshot.objects
                        if o.entity_id == entity_id and o.location_status == 'current'), None)
        if current is not None:
            current_proofs = evaluate_object(task.target, current, task, snapshot)
            if evidence_state(current_proofs) == CONTRADICTED:
                contradicted_entities.add(entity_id)
                evidence.extend(current_proofs)
    matches = [row for row in matches if row[0].subject.entity_id not in contradicted_entities]
    anchors = sorted({h.reference.entity_id for h, _, _ in matches})
    if len(anchors) > 1:
        return Resolution('ASK', 'multiple historical reference entities match; bind the reference',
                          tuple(anchors), reference_ids=tuple(anchors), constraints=tuple(evidence), role='reference')
    entities = sorted({h.subject.entity_id for h, _, _ in matches})
    if not entities:
        return Resolution('UNCONFIRMED', 'no supported co-temporal historical relation; current views cannot prove an unrecorded past',
                          constraints=tuple(evidence))
    # A recorded past is not invented by a new image. Once that past exists,
    # unresolved continuity of one of its entities can be investigated by LOOK.
    continuity_ids=set(entities)
    for need in snapshot.association_needs:
        if need['old_entity_id'] in entities:
            continuity_ids.add(need['candidate_entity_id'])
    association=_association_look(snapshot,continuity_ids,evidence=evidence,
        measurements=[m for _,_,m in matches],refs=tuple(anchors))
    if association:return association
    if len(entities) > 1 and task.selection != 'any':
        return Resolution('ASK', 'multiple historical entities match; clarify the target identity',
                          tuple(entities), reference_ids=tuple(anchors), constraints=tuple(evidence))
    targets = []
    histories_by_entity = {}
    for entity in entities:
        old, old_proofs, measure = next(row for row in matches if row[0].subject.entity_id == entity)
        histories_by_entity[entity] = (old, old_proofs, measure)
        current = [o for o in snapshot.objects if o.entity_id == entity and o.location_status == 'current']
        if not current:
            continue
        obj = current[0]
        proofs = evaluate_object(task.target, obj, task, snapshot) + old_proofs
        evidence.extend(proofs)
        state = evidence_state(proofs)
        if state != CONTRADICTED:
            targets.append((obj, proofs, state, None))
    if not targets:
        return Resolution('SEARCH', 'historical identity known but current verified occurrence is not available',
                          tuple(entities), reference_ids=tuple(anchors), constraints=tuple(evidence))
    # Historical near is never re-tested against the current anchor location.
    historical_ids = tuple(sorted({occ for h, _, _ in matches
                                   for occ in (h.subject.occurrence_id, h.reference.occurrence_id)}))
    return _choose(task, snapshot, targets, evidence, [m for _, _, m in matches], (), tuple(anchors),
                   tie_margin_m=tie_margin_m, historical_ids=historical_ids)
