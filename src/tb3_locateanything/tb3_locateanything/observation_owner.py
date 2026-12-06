"""One owner contract for observation proposal and post-arrival exposure."""
import copy


def owner_error(request, context, epoch):
    owner = request.get('owner')
    if not isinstance(owner, dict) or not context or not context.get('active', True):
        return 'missing_or_inactive_owner_context'
    for field, context_field in (('task_id', 'task_id'), ('task_revision', 'task_revision'),
                                 ('phase_started_ns', 'started_stamp_ns')):
        if owner.get(field) != context.get(context_field):
            return 'owner_' + field + '_changed'
    if owner.get('map_epoch') != epoch or context.get('map_epoch') != epoch:
        return 'owner_epoch_changed'
    if owner.get('observation_id') != request.get('request_id'):
        return 'owner_request_id_mismatch'
    reference = context.get('reference') or {}
    if (owner.get('reference_occurrence_id', '') != reference.get('occurrence_id', '') or
            tuple(owner.get('reference_odom_xy') or ()) != tuple(reference.get('position_odom') or ())):
        return 'owner_reference_geometry_changed'
    synthetic = f"semantic:{context['task_id']}:{context['task_revision']}"
    if request.get('track_id') == synthetic:
        return None if owner.get('purpose') == 'search' and not owner.get('entity_id') else 'invalid_region_search_owner'
    if owner.get('purpose') not in ('inspect', 'arrival'):
        return 'concrete_candidate_requires_inspection_owner'
    target = next((o for o in context.get('inspection_targets', [])
                   if request.get('track_id') in (o['entity_id'], *o.get('aliases', []))), None)
    if target is None:
        return 'candidate_not_authorized_by_resolver'
    if owner.get('entity_id') != target['entity_id'] or owner.get('occurrence_id') != target['occurrence_id']:
        return 'owner_occurrence_changed'
    keys=('need_id','kind','old_occurrence_id','candidate_occurrence_id','source_observation_id','map_epoch')
    if any((owner.get('evidence_need') or {}).get(k)!=(target.get('evidence_need') or {}).get(k) for k in keys):
        return 'owner_evidence_need_changed'
    return None


def build_owner(track_id, request_id, context, snapshot, epoch):
    """Validate against the current snapshot before any motion is proposed."""
    synthetic = f"semantic:{context['task_id']}:{context['task_revision']}"
    target = next((o for o in context.get('inspection_targets', [])
                   if track_id in (o['entity_id'], *o.get('aliases', []))), None)
    if track_id != synthetic:
        if target is None:
            raise ValueError('candidate_not_authorized_by_resolver')
        if snapshot.get('map_epoch') != epoch:
            raise ValueError('inspection_snapshot_epoch_mismatch')
        current = next((o for o in snapshot.get('objects', []) if o.get('entity_id') == target['entity_id']), None)
        if (not current or current.get('occurrence_id') != target['occurrence_id'] or
                track_id not in (current['entity_id'], *current.get('aliases', []))):
            raise ValueError('inspection_snapshot_occurrence_or_alias_changed')
    need=(target or {}).get('evidence_need')
    if need:
        live=next((n for n in snapshot.get('association_needs',[]) if n['need_id']==need['need_id']),None)
        if not live or live.get('source_observation_id')!=need.get('source_observation_id'):
            raise ValueError('association_need_no_longer_current')
        if need['kind']=='vacancy' and not need.get('source_observation_id'):
            raise ValueError('vacancy_requires_original_support_source')
    reference = context.get('reference') or {}
    owner = dict(task_id=context['task_id'], task_revision=context['task_revision'], map_epoch=epoch,
                 phase_started_ns=context.get('started_stamp_ns'), observation_id=request_id,
                 purpose=context.get('purpose', 'inspect') if target else 'search',
                 entity_id=target['entity_id'] if target else '',
                 occurrence_id=target['occurrence_id'] if target else '',
                 reference_entity_id=reference.get('object_id', ''),
                 reference_occurrence_id=reference.get('occurrence_id', ''),
                 reference_odom_xy=list(reference.get('position_odom') or []),
                 geometry_version=context.get('geometry_version', 0),
                 reference_geometry_version=reference.get('geometry_version', 0))
    if target and target.get('evidence_need'):
        owner['evidence_need'] = copy.deepcopy(target['evidence_need'])
    reason = owner_error(dict(track_id=track_id, request_id=request_id, owner=owner), context, epoch)
    if reason:
        raise ValueError(reason)
    return owner
