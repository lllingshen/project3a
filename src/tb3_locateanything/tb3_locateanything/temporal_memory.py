"""Opt-in, same-odom-epoch identity/location episodes without ROS dependencies.

Descriptors and measured attributes must originate from admitted RGB-D crops,
never request descriptions. Appearance similarity is not a probability. This
module is deliberately conservative: unresolved identities cannot navigate.
"""
from dataclasses import dataclass, field, asdict
import copy
import math
import statistics

from .vacancy import check_support_rays
from .support_assessment import assess_support, SupportAssessment, STATIONARY_SUPPORTED, MOTION_SUPPORTED, INSUFFICIENT_EVIDENCE


def _distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def cosine(a, b):
    if not a or len(a) != len(b):
        return -1.
    denominator = math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b))/denominator if denominator > 0 else -1.


def registered_support_stationary(old, new):
    return assess_support(old,new).state == STATIONARY_SUPPORTED


def _bounded_xyz(old, new):
    points={tuple(round(float(v)/.02) for v in p):tuple(p) for p in (*old,*new)}
    remaining=sorted(points.values())
    if len(remaining)<=64:
        return remaining
    kept=[remaining.pop(0)]
    distances=[math.dist(p,kept[0]) for p in remaining]
    while len(kept)<64:
        index=max(range(len(remaining)),key=distances.__getitem__)
        point=remaining.pop(index)
        distances.pop(index)
        kept.append(point)
        distances=[min(d,math.dist(p,point)) for d,p in zip(distances,remaining)]
    return kept


@dataclass(frozen=True)
class Observation:
    observation_id: str
    view_id: str
    stamp_ns: int
    epoch: int
    category: str
    position: tuple
    camera_position: tuple
    box: tuple = ()
    uncertainty_m: float = .04
    support_xyz: tuple = ()
    descriptor: tuple = ()
    measured_attributes: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    visible_entity_ids: tuple = ()
    confirmed: bool = False


@dataclass
class Occurrence:
    occurrence_id: str
    entity_id: str
    position: tuple
    first_seen_ns: int
    last_seen_ns: int
    epoch: int
    status: str = 'current'
    version: int = 1
    geometry_version: int = 1
    uncertainty_m: float = .04
    observation_ids: list = field(default_factory=list)
    support_xyz: list = field(default_factory=list)
    vacancy_views: list = field(default_factory=list)
    closed_ns: int = 0
    visibility_events: list = field(default_factory=list)
    vacancy_history: list = field(default_factory=list)
    original_support_ids: list = field(default_factory=list)
    motion_reference_ids: dict = field(default_factory=dict)
    association_needs: list = field(default_factory=list)


@dataclass
class Entity:
    entity_id: str
    category: str
    current_occurrence_id: str
    aliases: list = field(default_factory=list)
    identity_status: str = 'accepted'
    confirmed: bool = False
    evidence_version: int = 1
    measured_attributes: dict = field(default_factory=dict)
    appearance_bank: list = field(default_factory=list)
    cannot_link: list = field(default_factory=list)
    merged_into: str = ''
    continuity_status: str = 'observed'
    ambiguity_group: list = field(default_factory=list)
    continuity_reasons: list = field(default_factory=list)


@dataclass(frozen=True)
class Admission:
    entity_id: str
    occurrence_id: str
    action: str
    reason: str
    retired_entity_id: str = ''


class TemporalMemory:
    SCHEMA_VERSION = 1

    def __init__(self, *, epoch=0, motion_min_m=.12, independent_view_m=.25,
                 appearance_threshold=.88, appearance_margin=.08,
                 max_entities=128, max_observations=4096, defer_relocations=False, continuity_gap_sec=2.):
        if (motion_min_m <= 0 or independent_view_m < .25
                or not -1 < appearance_threshold <= 1 or not 0 < appearance_margin < 1):
            raise ValueError('invalid temporal association thresholds')
        self.epoch = int(epoch)
        self.motion_min_m = float(motion_min_m)
        self.independent_view_m = float(independent_view_m)
        self.appearance_threshold = float(appearance_threshold)
        self.appearance_margin = float(appearance_margin)
        self.max_entities = int(max_entities)
        self.max_observations = int(max_observations)
        self.defer_relocations = bool(defer_relocations)
        if not math.isfinite(continuity_gap_sec) or continuity_gap_sec<=0:
            raise ValueError('continuity gap must be finite and positive')
        self.continuity_gap_sec=float(continuity_gap_sec)
        self.entities = {}
        self.occurrences = {}
        self.observations = {}
        self.aliases = {}
        self.events = []
        self.version = 0
        self.map_geometry_version = 0
        self._observation_entities = {}
        self.legacy_data = None

    def _event(self, kind, **data):
        self.version += 1
        self.events.append(dict(kind=kind, version=self.version, **data))
        self.events = self.events[-512:]

    def _resolve(self, value):
        eid = self.aliases.get(value, value)
        seen=set()
        while eid in self.entities and self.entities[eid].merged_into:
            if eid in seen:
                raise ValueError('cyclic temporal identity aliases')
            seen.add(eid)
            eid = self.entities[eid].merged_into
        return self.entities.get(eid)

    def bind_alias(self, entity_id, alias, *, confirmed=None, category=None):
        entity = self._resolve(entity_id)
        if entity is None:
            raise KeyError(entity_id)
        previous = self._resolve(alias)
        if previous is not None and previous is not entity:
            old = self.occurrences[previous.current_occurrence_id]
            if old.epoch == self.epoch or old.status != 'incompatible_epoch':
                raise ValueError('alias already belongs to another accepted identity')
        if alias not in entity.aliases:
            entity.aliases.append(alias)
            self.aliases[alias] = entity.entity_id
        changed = False
        if confirmed is not None and entity.confirmed != bool(confirmed):
            entity.confirmed = bool(confirmed)
            changed = True
        if category is not None and entity.category != category:
            entity.category = category
            changed = True
        if changed:
            entity.evidence_version += 1
            self._event('class_evidence', entity_id=entity.entity_id)

    def _compatible(self, entity, observation):
        if entity.category != observation.category and 'object' not in (entity.category, observation.category):
            return False
        # Only independently measured attributes belong in this channel.
        for name, value in observation.measured_attributes.items():
            known = entity.measured_attributes.get(name)
            if known is not None and known != value:
                return False
        return entity.entity_id not in {e.entity_id for value in observation.visible_entity_ids
            if (e:=self._resolve(value)) is not None}

    def _similarity(self, first, second):
        return max((cosine(a, b) for a in first.appearance_bank
                    for b in second.appearance_bank), default=-1.)

    def _spatial_compatible(self, entity, occurrence, observation):
        if entity.entity_id in observation.visible_entity_ids:
            return False
        if self._compatible(entity, observation):
            return True
        # Physical surface continuity must expose a class/color disagreement,
        # not turn it into two conveniently non-conflicted semantic objects.
        old, new = occurrence.support_xyz, observation.support_xyz
        if len(old) < 3 or len(new) < 3:
            return False
        return (statistics.median(min(math.dist(p,q) for q in old) for p in new) <= .10
                and statistics.median(min(math.dist(p,q) for q in new) for p in old) <= .10)

    @staticmethod
    def _visibility(observation,occurrence):
        from .support_assessment import support_point_key
        states=observation.provenance.get('support_visibility',{}).get(occurrence.occurrence_id)
        keys=observation.provenance.get('support_visibility_keys',{}).get(occurrence.occurrence_id)
        if keys is None:return states  # Older archived evidence stays conservative.
        if states is None or len(keys)!=len(states):return ['invalid']*len(occurrence.support_xyz)
        indexed=dict(zip(keys,states))
        return [indexed.get(support_point_key(point),'invalid') for point in occurrence.support_xyz]

    def _stationary_assessment(self, prior, observation):
        """Zero transform only, with points and both visibility rays from one source.

        New exposures freeze the latest complete source before inference. Older
        source-bank archives use that same timestamp/quality rule over only
        the bounded sources whose exact visibility was recorded at exposure.
        Legacy synthetic/archive records keep their existing keyed-cloud path.
        """
        provenance=observation.provenance
        originals=provenance.get('original_support_visibility')
        if originals is None and 'stationary_reference_ids' not in provenance:
            return (assess_support(prior.support_xyz,observation.support_xyz,
                self._visibility(observation,prior),new_visibility=provenance.get(
                    'new_support_visibility_in_old',{}).get(prior.occurrence_id),
                uncertainty_m=max(prior.uncertainty_m,observation.uncertainty_m)),None)
        originals=originals or {}
        if 'stationary_reference_ids' in provenance:
            oid=provenance['stationary_reference_ids'].get(prior.occurrence_id,'')
        else:
            eligible=[self.observations[k] for k in originals if k in prior.observation_ids
                and k in self.observations and self._source_eligible(self.observations[k])
                and self.observations[k].stamp_ns<observation.stamp_ns]
            oid=max(eligible,key=lambda o:(o.stamp_ns,o.observation_id)).observation_id if eligible else ''
        source=self.observations.get(oid);visibility=originals.get(oid,{})
        if (source is None or oid not in prior.observation_ids or not self._source_eligible(source)
                or source.stamp_ns>=observation.stamp_ns or source.epoch!=observation.epoch
                or visibility.get('source_stamp_ns')!=source.stamp_ns or visibility.get('epoch')!=source.epoch
                or 'old_in_new' not in visibility or 'new_in_old' not in visibility):
            return SupportAssessment(INSUFFICIENT_EVIDENCE,'original stationary support/exposure unavailable'),oid
        return (assess_support(source.support_xyz,observation.support_xyz,visibility['old_in_new'],
            new_visibility=visibility['new_in_old'],uncertainty_m=max(source.uncertainty_m,observation.uncertainty_m)),oid)

    @staticmethod
    def _appearance_eligible(obs):
        return bool(obs.descriptor and not obs.provenance.get('crop_truncated',False)
            and not obs.provenance.get('appearance_error') and not obs.provenance.get('appearance_unavailable'))

    def _independent(self, occurrence, *, appearance_eligible=False):
        chosen = []
        for oid in sorted(occurrence.observation_ids,key=lambda k:(self.observations[k].stamp_ns,k)):
            obs = self.observations[oid]
            if appearance_eligible and not self._appearance_eligible(obs):
                continue
            if all(_distance(obs.camera_position, old.camera_position) >= self.independent_view_m
                   and obs.view_id != old.view_id for old in chosen):
                chosen.append(obs)
        return chosen

    def _new(self, observation, unresolved):
        if len(self.entities) >= self.max_entities:
            raise ValueError('temporal entity capacity exhausted; explicit new session required')
        eid = 'entity_%d' % len(self.entities)
        oid = 'occurrence_%d' % len(self.occurrences)
        entity = Entity(eid, observation.category, oid,
                        identity_status='unresolved' if unresolved else 'accepted')
        occurrence = Occurrence(oid, eid, observation.position, observation.stamp_ns,
                                observation.stamp_ns, self.epoch,
                                status='current',
                                uncertainty_m=observation.uncertainty_m)
        self.entities[eid], self.occurrences[oid] = entity, occurrence
        self._event('hypothesis' if unresolved else 'new_entity', entity_id=eid, occurrence_id=oid)
        return entity, occurrence

    def ingest(self, observation):
        """Choose the physical episode BEFORE any legacy coordinate averaging."""
        obs = observation
        if (obs.epoch != self.epoch or obs.stamp_ns <= 0 or not obs.observation_id
                or len(obs.position) != 2 or len(obs.camera_position) < 2
                or not all(math.isfinite(float(x)) for x in (*obs.position, *obs.camera_position,
                                                             obs.uncertainty_m, *obs.descriptor))
                or obs.uncertainty_m < 0 or len(obs.support_xyz) > 64):
            raise ValueError('invalid or incompatible temporal observation')
        if any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p) for p in obs.support_xyz):
            raise ValueError('source support requires finite odom XYZ triples')
        if obs.observation_id in self.observations:
            if self.observations[obs.observation_id] != obs:
                raise ValueError('observation ID reused for different immutable evidence')
            entity = self._resolve(self._observation_entities[obs.observation_id])
            return Admission(entity.entity_id, entity.current_occurrence_id, 'duplicate', 'same observation')
        if len(self.observations) >= self.max_observations:
            raise ValueError('temporal observation capacity exhausted; archive/new session required')
        # Persist a copy: a caller cannot mutate evidence after a certificate.
        obs = copy.deepcopy(obs)
        candidates = []
        for entity in self.entities.values():
            if entity.merged_into:
                continue
            occurrence = self.occurrences[entity.current_occurrence_id]
            if not self._spatial_compatible(entity, occurrence, obs):
                continue
            if occurrence.epoch != self.epoch or occurrence.status in ('vacated', 'historical', 'incompatible_epoch'):
                continue
            threshold = max(self.motion_min_m, 3*max(occurrence.uncertainty_m, obs.uncertainty_m))
            distance = _distance(occurrence.position, obs.position)
            assessment,_=self._stationary_assessment(occurrence,obs)
            registered=assessment.state==STATIONARY_SUPPORTED
            if assessment.state==MOTION_SUPPORTED:
                continue
            if distance <= threshold or registered:
                candidates.append((distance, entity, occurrence, registered))
        # A near-tie never arbitrarily assigns an observation to one identity.
        candidates.sort(key=lambda item: item[0])
        if candidates and (len(candidates) == 1 or candidates[1][0]-candidates[0][0] > .05):
            distance, entity, occurrence, registered = candidates[0]
            self._assess_continuity_gap(entity,occurrence,obs)
            action = 'stationary' if registered else 'provisional_spatial'
        else:
            plausible = []
            for old in self.entities.values():
                if old.merged_into or old.identity_status != 'accepted' or not self._compatible(old, obs):
                    continue
                old_occ = self.occurrences[old.current_occurrence_id]
                if old_occ.epoch != self.epoch:
                    continue
                similarity = max((cosine(obs.descriptor, d) for d in old.appearance_bank), default=-1.)
                # Broad correspondence remains reconsiderable independently of
                # a poor first descriptor. Strict acceptance is separate.
                plausible.append(old)
            entity, occurrence = self._new(obs, bool(plausible or candidates))
            registered = False
            action = 'hypothesis' if entity.identity_status == 'unresolved' else 'new'
            # A compatible object elsewhere is a predecessor hypothesis, not
            # evidence that every earlier same-class location became empty.
            if plausible:
                self._event('predecessor_hypotheses',entity_id=entity.entity_id,
                            candidate_ids=[old.entity_id for old in plausible])
        self.observations[obs.observation_id] = obs
        self._observation_entities[obs.observation_id] = entity.entity_id
        occurrence.observation_ids.append(obs.observation_id)
        occurrence.last_seen_ns = max(occurrence.last_seen_ns, obs.stamp_ns)
        self._refresh_support_bank(occurrence)
        if action in ('new', 'hypothesis'):
            self._freeze_motion_references(occurrence)
        # Estimate only within THIS episode; never blend old/new occurrences.
        sources = [self.observations[i] for i in occurrence.observation_ids[-9:]]
        position = (occurrence.position if registered or (action in ('stationary','provisional_spatial') and entity.identity_status=='accepted') else
                    tuple(statistics.median(o.position[k] for o in sources) for k in (0, 1)))
        if position != occurrence.position:
            occurrence.geometry_version += 1
        occurrence.position = position
        uncertainty = max(o.uncertainty_m for o in sources)
        if uncertainty != occurrence.uncertainty_m:
            occurrence.geometry_version += 1
        occurrence.uncertainty_m = uncertainty
        if obs.support_xyz:
            support = _bounded_xyz(occurrence.support_xyz,obs.support_xyz)
            if support != occurrence.support_xyz:
                occurrence.geometry_version += 1
            occurrence.support_xyz = support
        occurrence.version += 1
        entity.confirmed = entity.confirmed or obs.confirmed
        if self._appearance_eligible(obs) and all(cosine(obs.descriptor, d) < .99999 for d in entity.appearance_bank):
            entity.appearance_bank = (entity.appearance_bank+[list(obs.descriptor)])[-8:]
        for name, value in obs.measured_attributes.items():
            old = entity.measured_attributes.get(name)
            if old is not None and old != value:
                entity.measured_attributes.pop(name, None)
            else:
                entity.measured_attributes[name] = value
        for visible in obs.visible_entity_ids:
            other = self._resolve(visible)
            if other and other is not entity:
                if other.entity_id not in entity.cannot_link:
                    entity.cannot_link.append(other.entity_id)
                if entity.entity_id not in other.cannot_link:
                    other.cannot_link.append(entity.entity_id)
        entity.evidence_version += 1
        self._event('observation', entity_id=entity.entity_id, observation_id=obs.observation_id)
        if registered:
            self._event('stationary_surface_overlap',entity_id=entity.entity_id,
                        observation_id=obs.observation_id,representative_shift_m=distance)
        # A direct fresh observation clears a mistaken vacancy hypothesis only
        # at the old physical location, never at its displaced candidate.
        if action == 'stationary' and entity.identity_status == 'accepted':
            occurrence.status = 'current'
            occurrence.vacancy_views.clear()
        elif action == 'provisional_spatial':
            self._event('provisional_spatial_association',entity_id=entity.entity_id,
                observation_id=obs.observation_id,reason='nearby point without mutual visibility proof; no physical continuity conclusion')
        result = None if self.defer_relocations else self._try_relocation(entity)
        return result or Admission(entity.entity_id, occurrence.occurrence_id, action,
                                   'mutually visible stationary surfaces' if action == 'stationary' else
                                   'provisional current spatial association' if action == 'provisional_spatial' else 'new spatial episode')

    def finalize_view(self, view_id):
        """Resolve only after all current-frame rival detections were admitted."""
        candidates = [e for e in self.entities.values() if not e.merged_into
                      and e.identity_status == 'unresolved']
        results = []
        for candidate in candidates:
            result = self._try_stationary_consolidation(candidate) or self._try_relocation(candidate)
            if result is not None:
                results.append(result)
        return results

    def _assess_continuity_gap(self,entity,occurrence,observation):
        if observation.stamp_ns-occurrence.last_seen_ns<=self.continuity_gap_sec*1e9:
            return
        rivals=[]
        for other in self.entities.values():
            if (other is entity or other.merged_into or other.identity_status!='accepted'
                    or other.category!=entity.category):
                continue
            second=self.occurrences[other.current_occurrence_id]
            if second.epoch!=occurrence.epoch:
                continue
            if any(other.measured_attributes.get(k,v)!=v for k,v in entity.measured_attributes.items()):
                continue
            if self._similarity(entity,other)>=.98:
                rivals.append(other)
        if not rivals:
            return
        group=sorted({entity.entity_id,*entity.ambiguity_group,
            *(o.entity_id for o in rivals),*(v for o in rivals for v in o.ambiguity_group)})
        for eid in group:
            member=self.entities[eid]
            if member.continuity_status!='ambiguous' or member.ambiguity_group!=group:
                member.continuity_status='ambiguous';member.ambiguity_group=group
                reason=dict(kind='unobserved_indistinguishable',entity_ids=group,stamp_ns=observation.stamp_ns)
                if reason not in member.continuity_reasons:member.continuity_reasons.append(reason)
                member.evidence_version+=1
        self._event('physical_identity_ambiguous',entity_ids=group,stamp_ns=observation.stamp_ns,
            reason='indistinguishable appearance after an unobserved interval; spatial tracks remain usable',
            gap_policy_sec=self.continuity_gap_sec)

    def _graph_checkpoint(self):
        return dict(entities={k:asdict(v) for k,v in self.entities.items()},
            occurrences={k:asdict(v) for k,v in self.occurrences.items()},
            aliases=dict(self.aliases),observation_entities=dict(self._observation_entities))

    def _restore_graph(self,undo):
        self.entities={k:Entity(**copy.deepcopy(v)) for k,v in undo['entities'].items()}
        self.occurrences={k:Occurrence(**copy.deepcopy(v)) for k,v in undo['occurrences'].items()}
        self.aliases=copy.deepcopy(undo['aliases'])
        self._observation_entities=copy.deepcopy(undo['observation_entities'])

    def _canonicalize_graph(self):
        """Normalize all dependent references atomically; never drop self-conflict."""
        canonical={eid:self._resolve(eid).entity_id for eid in self.entities}
        links={eid:set() for eid,e in self.entities.items() if not e.merged_into}
        groups={eid:set() for eid in links};reasons={eid:[] for eid in links}
        unknown={eid:False for eid in links}
        for eid,e in self.entities.items():
            owner=canonical[eid]
            for other in e.cannot_link:
                target=canonical.get(other,other)
                if target==owner:
                    raise ValueError('canonical identity self cannot-link')
                links[owner].add(target)
                if target in links:links[target].add(owner)
            group={canonical.get(v,v) for v in e.ambiguity_group}|({owner} if e.ambiguity_group else set())
            if len(group)>1:groups[owner].update(group)
            for cause in e.continuity_reasons:
                c=copy.deepcopy(cause)
                if 'entity_ids' in c:
                    c['entity_ids']=sorted({canonical.get(v,v) for v in c['entity_ids']})
                    if len(c['entity_ids'])<2 and c.get('kind')=='unobserved_indistinguishable':
                        continue  # Only this proven duplicate-fragment ambiguity collapses.
                if c not in reasons[owner]:reasons[owner].append(c)
            if e.continuity_status=='ambiguous' and not e.ambiguity_group and not e.continuity_reasons:
                unknown[owner]=True
        for eid,e in self.entities.items():
            if e.merged_into:continue
            before=asdict(e)
            e.cannot_link=sorted(links[eid]);e.ambiguity_group=sorted(groups[eid])
            e.continuity_reasons=reasons[eid]
            e.continuity_status='ambiguous' if groups[eid] or reasons[eid] or unknown[eid] else 'observed'
            e.aliases=sorted({a for v in self.entities.values() if canonical[v.entity_id]==eid for a in v.aliases})
            if asdict(e)!=before:e.evidence_version+=1
        self.aliases={a:e.entity_id for e in self.entities.values() if not e.merged_into for a in e.aliases}
        self._observation_entities={oid:canonical.get(eid,eid) for oid,eid in self._observation_entities.items()}
        for occurrence in self.occurrences.values():
            owner=canonical.get(occurrence.entity_id,occurrence.entity_id)
            if owner!=occurrence.entity_id:
                occurrence.entity_id=owner;occurrence.version+=1

    def undo_stationary_consolidation(self,version):
        event=next((e for e in self.events if e['version']==version and e['kind']=='stationary_consolidated'),None)
        if event is None or version!=self.version:
            raise ValueError('rollback requires the latest consolidation with no dependent evidence')
        self._restore_graph(event['undo'])
        self._event('stationary_consolidation_reversed',association_version=version,
                    entity_id=event['entity_id'],fragment_entity_id=event['retired_entity_id'])

    def current_track_supported(self,entity):
        occurrence=self.occurrences[entity.current_occurrence_id]
        return (entity.confirmed and occurrence.status=='current' and occurrence.epoch==self.epoch
                and bool(occurrence.support_xyz) and len(self._independent(occurrence))>=2)

    def _try_stationary_consolidation(self,candidate):
        if candidate.identity_status!='unresolved' or candidate.merged_into:
            return None
        current=self.occurrences[candidate.current_occurrence_id]
        # Independent newer views may belong to either side of a static
        # fragment hypothesis. A fragment image used as the reference is not
        # counted as another independent positive observation.
        matches=[];match_evidence={}
        for old in self.entities.values():
            if old is candidate or old.merged_into or old.identity_status!='accepted':
                continue
            prior=self.occurrences[old.current_occurrence_id]
            if (prior.epoch!=current.epoch or prior.status in ('vacated','historical','incompatible_epoch')
                    or old.entity_id in candidate.cannot_link or candidate.entity_id in old.cannot_link
                    or old.category!=candidate.category
                    or any(old.measured_attributes.get(k,v)!=v for k,v in candidate.measured_attributes.items())):
                continue
            assessed=[]
            for o in (self.observations[k] for k in current.observation_ids):
                assessment,source=self._stationary_assessment(prior,o)
                assessed.append((o,assessment,source,'candidate_view'))
            # The fixed latest-four accepted source bank also supplies newer
            # independent views of an earlier fragment. Inspect every chosen
            # source and preserve contradictions; never select frames by fit.
            for oid in prior.original_support_ids:
                o=self.observations[oid]
                assessment,source=self._stationary_assessment(current,o)
                if source:assessed.append((o,assessment,source,'accepted_entity_view'))
            eligible=[row for row in assessed if row[1].state==STATIONARY_SUPPORTED]
            chosen=[]
            for row in sorted(eligible,key=lambda item:(item[0].stamp_ns,item[0].observation_id)):
                o=row[0]
                if all(o.view_id!=p[0].view_id and _distance(o.camera_position,p[0].camera_position)>=self.independent_view_m for p in chosen):
                    chosen.append(row)
            if len(chosen)>=2 and not any(a.state==MOTION_SUPPORTED for o,a,source,direction in assessed):
                matches.append(old)
                match_evidence[old.entity_id]=[dict(observation_id=o.observation_id,view_id=o.view_id,
                    camera_position=o.camera_position,source_observation_id=source,direction=direction,
                    assessment=a.to_dict()) for o,a,source,direction in chosen[:8]]
        if len(matches)!=1:
            return None
        old=matches[0];prior=self.occurrences[old.current_occurrence_id]
        rivals=[e for e in self.entities.values() if e is not candidate and e is not old and not e.merged_into
            and e.category==old.category and _distance(
                self.occurrences[e.current_occurrence_id].position,prior.position)<=self.motion_min_m]
        if rivals:
            return None
        undo=self._graph_checkpoint()
        prior.observation_ids=list(dict.fromkeys(prior.observation_ids+current.observation_ids))
        prior.last_seen_ns=max(prior.last_seen_ns,current.last_seen_ns)
        prior.original_support_ids=sorted(set(prior.original_support_ids+current.original_support_ids),
            key=lambda oid:(self.observations[oid].stamp_ns,oid))[-self.SOURCE_BANK_SIZE:]
        prior.support_xyz=_bounded_xyz(prior.support_xyz,current.support_xyz)
        prior.status='current';prior.version+=1
        old.confirmed=old.confirmed or candidate.confirmed
        old.evidence_version+=1
        old.appearance_bank=(old.appearance_bank+candidate.appearance_bank)[-8:]
        candidate.merged_into=old.entity_id;candidate.identity_status='retired'
        for alias in candidate.aliases:
            self.aliases[alias]=old.entity_id
            if alias not in old.aliases: old.aliases.append(alias)
        current.status='retired_fragment';current.version+=1
        try:
            self._canonicalize_graph()
        except ValueError as exc:
            self._restore_graph(undo)
            self._event('association_blocked',entity_id=candidate.entity_id,reason=str(exc))
            return None
        self._event('stationary_consolidated',entity_id=old.entity_id,retired_entity_id=candidate.entity_id,
                    occurrence_id=prior.occurrence_id,undo=undo,
                    reason='multiple independent zero-motion support views; no covisible or rival conflict',
                    source_support_policy='latest_valid_complete_before_each_newer_exposure; bounded reverse source bank',
                    support_views=match_evidence[old.entity_id])
        return Admission(old.entity_id,prior.occurrence_id,'stationary_consolidated',
                         'reversible same-occurrence fragment association',candidate.entity_id)

    SOURCE_BANK_SIZE = 4

    def _source_eligible(self, observation):
        p = observation.provenance
        return (observation.epoch == self.epoch and len(observation.support_xyz) >= 12
                and p.get('support_valid') is True and not p.get('crop_truncated', True)
                and p.get('depth_stamp_ns', 0) > 0 and bool(p.get('camera_to_odom'))
                and bool(p.get('odom_frame')))

    def _refresh_support_bank(self, occurrence, *, rebuild=False):
        # Temporal/quality selection only: never inspect a fit score here.
        sources=occurrence.observation_ids if rebuild else set(occurrence.original_support_ids+occurrence.observation_ids[-1:])
        ids = [oid for oid in sources
               if self._source_eligible(self.observations[oid])]
        occurrence.original_support_ids = sorted(ids,
            key=lambda oid: (self.observations[oid].stamp_ns, oid))[-self.SOURCE_BANK_SIZE:]

    def select_motion_reference(self, prior, before_ns):
        ids = [oid for oid in prior.original_support_ids
               if self.observations[oid].stamp_ns < before_ns
               and self._source_eligible(self.observations[oid])]
        return max(ids, key=lambda oid: (self.observations[oid].stamp_ns, oid), default='')

    def _freeze_motion_references(self, occurrence):
        # Called on new-candidate admission, before any motion matching. Even a
        # missing reference is frozen; later images cannot rewrite old evidence.
        for prior in self.occurrences.values():
            if prior is occurrence or prior.epoch != occurrence.epoch:
                continue
            if prior.occurrence_id not in occurrence.motion_reference_ids:
                oid = self.select_motion_reference(prior, occurrence.first_seen_ns)
                occurrence.motion_reference_ids[prior.occurrence_id] = oid
                self._event('motion_reference_selected', candidate_occurrence_id=occurrence.occurrence_id,
                    old_occurrence_id=prior.occurrence_id, source_observation_id=oid,
                    before_stamp_ns=occurrence.first_seen_ns, policy='latest_valid_complete_pre_candidate',
                    bank_capacity=self.SOURCE_BANK_SIZE)

    def _partial_motion_evidence(self,prior,new,eligible):
        """Pure translation can overlap its old occupied volume. Match actual
        surfaces rather than subtracting visibility-dependent representatives.
        This only opens a NEW occurrence, never excuses zero-motion failures.
        """
        import numpy as np
        from .motion_geometry import coherent_support_displacement
        supported=[];checks=[]
        source_id = new.motion_reference_ids.get(prior.occurrence_id, '')
        source = self.observations.get(source_id)
        if source is None or not self._source_eligible(source) or source.stamp_ns >= new.first_seen_ns:
            return dict(supported=False, reason='missing_frozen_original_support',
                        source_observation_id=source_id, views=[])
        for obs in eligible:
            visibility = obs.provenance.get('original_support_visibility', {}).get(source_id, {})
            states = visibility.get('old_in_new', [])
            reverse = visibility.get('new_in_old', [])
            check=dict(view_id=obs.view_id,observation_id=obs.observation_id,stamp_ns=obs.stamp_ns,
                       source_observation_id=source_id,source_view_id=source.view_id,
                       source_stamp_ns=source.stamp_ns,visibility=visibility)
            old_free=[p for p,state in zip(source.support_xyz,states) if state=='farther']
            new_free=[p for p,state in zip(obs.support_xyz,reverse) if state=='farther']
            geometry_ok=(visibility.get('source_stamp_ns') == source.stamp_ns
                and visibility.get('epoch') == source.epoch == obs.epoch
                and len(states)==len(source.support_xyz) and len(reverse)==len(obs.support_xyz))
            for points,labels in ((old_free,states),(new_free,reverse)):
                valid=sum(s in ('farther','retained') for s in labels)
                if len(points)<max(6,.2*valid):geometry_ok=False;continue
                if np.linalg.eigvalsh(np.cov(np.array(points).T))[1]<.0025:geometry_ok=False
            if not geometry_ok:
                checks.append(dict(check,state='INSUFFICIENT_EVIDENCE',reason='insufficient distributed old/new free-space evidence'))
                continue
            result=coherent_support_displacement(source.support_xyz,obs.support_xyz,
                uncertainty_m=max(source.uncertainty_m,obs.uncertainty_m))
            checks.append(dict(check,**result))
            if result['state']==MOTION_SUPPORTED:supported.append(result)
        if len(supported)<2:
            return dict(supported=False,reason='two independent motion-supported views required',views=checks)
        uncertainty=max(prior.uncertainty_m,new.uncertainty_m)
        if any(math.dist(a['displacement'],b['displacement'])>2*uncertainty
               for a in supported for b in supported):
            return dict(supported=False,reason='high-quality displacement evidence conflicts',views=checks)
        return dict(supported=True,reason='independent coherent displacement with both exposed old/new surfaces',
                    displacement=np.median([r['displacement'] for r in supported],axis=0).tolist(),
                    source_observation_id=source_id,views=checks)

    def _partial_motion_supported(self,prior,new,eligible):
        return self._partial_motion_evidence(prior,new,eligible)['supported']

    def _appearance_assessment(self,candidate,old):
        """Per-frame evidence with fixed positive/margin thresholds. Low alone is UNKNOWN."""
        current=self.occurrences[candidate.current_occurrence_id]
        competitors=[e for e in self.entities.values() if e is not candidate and e is not old
            and not e.merged_into and e.category==old.category and e.identity_status=='accepted']
        rows=[];support=[];contra=[]
        for oid in current.observation_ids:
            obs=self.observations[oid];eligible=self._appearance_eligible(obs)
            bank=[dict(bank_index=i,cosine=cosine(obs.descriptor,d)) for i,d in enumerate(old.appearance_bank)]
            scores={e.entity_id:max((cosine(obs.descriptor,d) for d in e.appearance_bank),default=-1.) for e in competitors}
            score=max((b['cosine'] for b in bank),default=-1.)
            compatible_scores={e.entity_id:scores[e.entity_id] for e in competitors if self._compatible(e,obs)}
            rival=max(compatible_scores.values(),default=-1.)
            conflict=any(k in old.measured_attributes and old.measured_attributes[k]!=v for k,v in obs.measured_attributes.items())
            state=('CONTRADICTED' if conflict else 'SUPPORTED' if eligible and score>=self.appearance_threshold
                   and score-rival>=self.appearance_margin else 'UNKNOWN')
            # A rival needs repeat independent support before becoming a veto.
            if eligible and rival>=self.appearance_threshold and rival-score>=self.appearance_margin:
                contra.append(obs)
            if state=='SUPPORTED':support.append(obs)
            rows.append(dict(observation_id=oid,view_id=obs.view_id,stamp_ns=obs.stamp_ns,
                camera_position=list(obs.camera_position),box=list(obs.box),position=list(obs.position),
                camera_relative_to_object=[obs.camera_position[k]-obs.position[k] for k in (0,1)],
                eligible=eligible,provenance=copy.deepcopy(obs.provenance),old_bank_scores=bank,
                competitor_scores=scores,compatible_competitor_scores=compatible_scores,score=score,margin=score-rival,state=state,
                reason='measured_attribute_conflict' if conflict else 'fixed_positive_and_margin' if state=='SUPPORTED'
                    else 'insufficient_positive_or_comparable_evidence'))
        def independent(items):
            chosen=[]
            for obs in sorted(items,key=lambda o:(o.stamp_ns,o.observation_id)):
                if all(obs.view_id!=p.view_id and _distance(obs.camera_position,p.camera_position)>=self.independent_view_m for p in chosen):chosen.append(obs)
            return chosen
        chosen=independent(support);contradiction=any(row['state']=='CONTRADICTED' for row in rows) or len(independent(contra))>=2
        selected_scores=[row['score'] for row in rows if row['observation_id'] in {o.observation_id for o in chosen}]
        return dict(old_entity_id=old.entity_id,views=rows,
            supported_observation_ids=[o.observation_id for o in chosen],
            independent_support_count=len(chosen),contradicted=contradiction,
            score=min(selected_scores) if len(chosen)>=2 else -1.)

    def _need(self, candidate, old, kind, gates):
        new=self.occurrences[candidate.current_occurrence_id]
        prior=self.occurrences[old.current_occurrence_id]
        source_id=new.motion_reference_ids.get(prior.occurrence_id, '')
        need=dict(need_id='association:'+prior.occurrence_id+':'+new.occurrence_id+':'+kind,
            kind=kind,old_entity_id=old.entity_id,old_occurrence_id=prior.occurrence_id,
            candidate_entity_id=candidate.entity_id,candidate_occurrence_id=new.occurrence_id,
            source_observation_id=source_id,map_epoch=self.epoch,created_stamp_ns=new.first_seen_ns,
            missing_gates=list(gates))
        if len(new.association_needs)<8:new.association_needs.append(need)

    def association_needs(self):
        return tuple(copy.deepcopy(n) for o in self.occurrences.values()
            if o.epoch==self.epoch and not self.entities[o.entity_id].merged_into
            and self.entities[o.entity_id].identity_status=='unresolved'
            for n in o.association_needs)[:64]

    def _try_relocation(self, candidate):
        if candidate.identity_status != 'unresolved' or candidate.merged_into:
            return None
        new=self.occurrences[candidate.current_occurrence_id]
        new.association_needs=[]
        predecessors=[old for old in self.entities.values() if old is not candidate
            and not old.merged_into and old.identity_status=='accepted' and old.category==candidate.category
            and self.occurrences[old.current_occurrence_id].epoch==self.epoch
            and old.entity_id not in candidate.cannot_link and candidate.entity_id not in old.cannot_link
            and not any(k in old.measured_attributes and old.measured_attributes[k]!=v
                        for k,v in candidate.measured_attributes.items())]
        eligible=self._independent(new,appearance_eligible=True)
        if not candidate.confirmed or len(eligible)<2:
            for old in predecessors:self._need(candidate,old,'comparable_view',['class_or_independent_eligible_views'])
            self._event('association_blocked',entity_id=candidate.entity_id,reason='class_or_independent_eligible_views',eligible_views=len(eligible))
            return None
        scores=[];diagnostics=[]
        for old in self.entities.values():
            if old is candidate or old.merged_into or old.identity_status!='accepted':continue
            prior=self.occurrences[old.current_occurrence_id]
            if (prior.epoch!=self.epoch or old.category!=candidate.category
                    or old.entity_id in candidate.cannot_link or candidate.entity_id in old.cannot_link):continue
            evidence=self._appearance_assessment(candidate,old)
            diagnostics.append(evidence)
            if evidence['independent_support_count']>=2 and not evidence['contradicted']:
                scores.append((evidence['score'],old,evidence))
        self._event('appearance_assessment',entity_id=candidate.entity_id,assessments=diagnostics,
                    positive_threshold=self.appearance_threshold,competitor_margin=self.appearance_margin)
        scores.sort(key=lambda item:item[0],reverse=True)
        if len(scores)!=1:
            for old in predecessors:self._need(candidate,old,'comparable_view',['independent_appearance_support_or_rival_conflict'])
            self._event('association_blocked',entity_id=candidate.entity_id,
                reason='independent_appearance_support_or_rival_conflict',supported_ids=[e.entity_id for _,e,_ in scores])
            return None
        score,old,appearance=scores[0];prior=self.occurrences[old.current_occurrence_id]
        rivals=[self._similarity(other,old) for other in self.entities.values()
            if other is not candidate and not other.merged_into and other.identity_status=='unresolved'
            and other.category==old.category and old.entity_id not in other.cannot_link
            and other.entity_id not in old.cannot_link
            and self.occurrences[other.current_occurrence_id].epoch==prior.epoch
            and not any(k in old.measured_attributes and old.measured_attributes[k]!=v for k,v in other.measured_attributes.items())]
        if rivals and score-max(rivals)<self.appearance_margin:
            self._need(candidate,old,'comparable_view',['competing_new_hypothesis'])
            self._event('association_blocked',entity_id=candidate.entity_id,reason='competing_new_hypothesis',scores=rivals)
            return None
        partial_evidence=self._partial_motion_evidence(prior,new,eligible)
        partial=partial_evidence['supported']
        last_stamp=max([o.stamp_ns for o in self.observations.values()]+
                       [v['stamp_ns'] for occ in self.occurrences.values() for v in occ.visibility_events])
        vacancy_fresh=bool(len(prior.vacancy_views)>=2 and
            0<=last_stamp-max(v['stamp_ns'] for v in prior.vacancy_views)<=90_000_000_000)
        if not partial and (prior.status != 'vacated' or not vacancy_fresh):
            kind='vacancy' if math.dist(prior.position,new.position)>.60 else 'comparable_view'
            self._need(candidate,old,kind,['old_site_geometry',partial_evidence['reason']])
            self._event('association_blocked',entity_id=candidate.entity_id,reason='old_site_geometry',old_entity_id=old.entity_id,partial_motion=partial_evidence)
            return None
        undo=self._graph_checkpoint()
        prior.status, prior.closed_ns = 'historical', new.first_seen_ns
        prior.version += 1
        new.entity_id, new.status = old.entity_id, 'current'
        new.version += 1
        old.current_occurrence_id = new.occurrence_id
        old.evidence_version += 1
        old.appearance_bank = (old.appearance_bank+candidate.appearance_bank)[-8:]
        old.measured_attributes.update(candidate.measured_attributes)
        candidate.merged_into = old.entity_id
        candidate.identity_status = 'retired'
        for alias in candidate.aliases:
            self.aliases[alias] = old.entity_id
            if alias not in old.aliases:
                old.aliases.append(alias)
        try:
            self._canonicalize_graph()
        except ValueError as exc:
            self._restore_graph(undo)
            self._event('association_blocked',entity_id=candidate.entity_id,reason=str(exc))
            return None
        self._event('relocated', entity_id=old.entity_id, old_occurrence_id=prior.occurrence_id,
                    occurrence_id=new.occurrence_id, similarity=score, retired_entity_id=candidate.entity_id,
                    geometry_reason='partial_overlap_motion' if partial else 'repeated_vacancy',
                    appearance=appearance,
                    partial_motion=partial_evidence if partial else None,
                    old_vacancy_evidence=copy.deepcopy(prior.vacancy_history))
        return Admission(old.entity_id, new.occurrence_id, 'relocated',
                         'mutual distinctive appearance, independent eligible views and supported old/new geometry',
                         candidate.entity_id)

    def observe_vacancy(self, entity_id, *, depth, intrinsics, odom_to_camera,
                        stamp_ns, depth_stamp_ns, view_id, camera_position,
                        epoch=None, pose_reliable=True, source_observation_id=None):
        entity = self._resolve(entity_id)
        if entity is None:
            raise KeyError(entity_id)
        occurrence = self.occurrences[entity.current_occurrence_id]
        source=self.observations.get(source_observation_id) if source_observation_id else None
        if source_observation_id and (source is None or source.observation_id not in occurrence.observation_ids
                or not self._source_eligible(source)):
            return dict(state='NOT_CHECKED',reason='invalid_original_vacancy_support')
        points=source.support_xyz if source else occurrence.support_xyz
        result = check_support_rays(points, depth, intrinsics, odom_to_camera,
                                    support_epoch=occurrence.epoch,
                                    view_epoch=self.epoch if epoch is None else epoch,
                                    stamp_ns=stamp_ns, depth_stamp_ns=depth_stamp_ns,
                                    pose_reliable=pose_reliable)
        if stamp_ns <= occurrence.last_seen_ns:
            return dict(state='NOT_CHECKED', reason='view is not newer than object evidence')
        admitted = False
        if result.state == 'VACATED':
            if all(v['view_id'] != view_id and _distance(v['camera_position'], camera_position) >= self.independent_view_m
                   for v in occurrence.vacancy_views):
                occurrence.vacancy_views.append(dict(view_id=view_id, stamp_ns=stamp_ns,
                                                     camera_position=list(camera_position), source_observation_id=source_observation_id, evidence=result.to_dict()))
                occurrence.vacancy_views = occurrence.vacancy_views[-4:]
                admitted = True
                occurrence.version += 1
                occurrence.status = 'vacated' if len(occurrence.vacancy_views) >= 2 else 'suspected_moved'
                self._event('vacancy', entity_id=entity.entity_id, occurrence_id=occurrence.occurrence_id,
                            state=occurrence.status, evidence=result.to_dict())
        # Visibility now and a previously witnessed departure are different
        # facts. Occlusion cannot erase timestamped historical vacancy proof.
        occurrence.visibility_events.append(dict(view_id=view_id,stamp_ns=stamp_ns,source_observation_id=source_observation_id,evidence=result.to_dict()))
        occurrence.visibility_events=occurrence.visibility_events[-32:]
        if result.state=='VACATED':
            occurrence.vacancy_history=copy.deepcopy(occurrence.vacancy_views)
        return dict(result.to_dict(), admitted=admitted, source_observation_id=source_observation_id)

    def reset_epoch(self, epoch):
        if int(epoch) == self.epoch:
            return
        self.epoch = int(epoch)
        for occurrence in self.occurrences.values():
            if occurrence.status != 'historical':
                occurrence.status = 'incompatible_epoch'
                occurrence.version += 1
        self._event('epoch_reset', epoch=self.epoch)

    def map_correction(self):
        """A changed map<-odom transform invalidates map geometry, not identity."""
        self.map_geometry_version += 1
        self._event('map_correction', geometry_version=self.map_geometry_version)

    def current(self, entity_or_alias):
        entity = self._resolve(entity_or_alias)
        if entity is None:
            return None
        occurrence = self.occurrences[entity.current_occurrence_id]
        return dict(entity_id=entity.entity_id, occurrence_id=occurrence.occurrence_id,
                    category=entity.category, aliases=list(entity.aliases), confirmed=entity.confirmed,
                    identity_status=entity.identity_status, location_status=occurrence.status,
                    current_track_supported=self.current_track_supported(entity),
                    predecessor_status='SUPPORTED' if entity.identity_status=='accepted' and entity.continuity_status!='ambiguous' else 'UNKNOWN',
                    continuity_status=entity.continuity_status,ambiguity_group=list(entity.ambiguity_group),
                    position=list(occurrence.position), uncertainty_m=occurrence.uncertainty_m,
                    map_epoch=occurrence.epoch, evidence_version=entity.evidence_version,
                    occurrence_version=occurrence.version,
                    geometry_version=occurrence.geometry_version+self.map_geometry_version,
                    observation_ids=list(occurrence.observation_ids),
                    stamp_ns=occurrence.last_seen_ns, measured_attributes=copy.deepcopy(entity.measured_attributes),
                    support_xyz=[list(p) for p in occurrence.support_xyz])

    def history_near(self, target_entity_ids, anchor_entity_ids, near_m, *,
                     max_observation_gap_ns=30_000_000_000):
        """Return OLD endpoint occurrences with overlapping observation intervals.

        A <=30s cross-view time tolerance is an explicit quasi-static scene
        assumption, not continuous tracking. No old-to-current comparison.
        """
        matches = []
        for subject in self.occurrences.values():
            if subject.entity_id not in target_entity_ids or subject.epoch != self.epoch or subject.status=='retired_fragment':
                continue
            for reference in self.occurrences.values():
                if (reference.entity_id not in anchor_entity_ids or reference.epoch != subject.epoch
                        or reference.entity_id == subject.entity_id or reference.status=='retired_fragment'):
                    continue
                start = max(subject.first_seen_ns, reference.first_seen_ns)
                end = min(subject.last_seen_ns, reference.last_seen_ns)
                if start > end:
                    continue
                pairs = [(a, b) for a in subject.observation_ids for b in reference.observation_ids
                         if abs(self.observations[a].stamp_ns-self.observations[b].stamp_ns) <= max_observation_gap_ns]
                if not pairs:
                    continue
                distance = _distance(subject.position, reference.position)
                uncertainty = subject.uncertainty_m+reference.uncertainty_m
                if distance+uncertainty <= near_m:
                    matches.append(dict(subject=asdict(subject), reference=asdict(reference),
                                        start_ns=start, end_ns=end, relation='near', distance_m=distance,
                                        uncertainty_m=uncertainty, version=self.version,
                                        observation_ids=sorted({x for pair in pairs for x in pair})))
        return matches

    def snapshot(self):
        return dict(schema_version=self.SCHEMA_VERSION, epoch=self.epoch, version=self.version,
                    map_geometry_version=self.map_geometry_version,
                    config=dict(motion_min_m=self.motion_min_m, independent_view_m=self.independent_view_m,
                                appearance_threshold=self.appearance_threshold, appearance_margin=self.appearance_margin,
                                max_entities=self.max_entities, max_observations=self.max_observations,
                                defer_relocations=self.defer_relocations,continuity_gap_sec=self.continuity_gap_sec),
                    entities=[asdict(e) for e in self.entities.values()],
                    occurrences=[asdict(o) for o in self.occurrences.values()],
                    observations=[asdict(o) for o in self.observations.values()],
                    observation_entities=dict(self._observation_entities),
                    events=copy.deepcopy(self.events), legacy_data=copy.deepcopy(self.legacy_data))

    @classmethod
    def restore(cls, data, *, compatible_epoch=None):
        """Restore only explicitly matching epochs; legacy records stay untrusted."""
        if 'schema_version' not in data:
            memory = cls(epoch=0 if compatible_epoch is None else compatible_epoch)
            memory.legacy_data = copy.deepcopy(data)
            memory._event('legacy_migration', reason='centroids/descriptions retained as provenance only')
            return memory
        if data['schema_version'] != cls.SCHEMA_VERSION:
            raise ValueError('unsupported temporal memory schema')
        memory = cls(epoch=data['epoch'], **data['config'])
        memory.entities = {e['entity_id']: Entity(**copy.deepcopy(e)) for e in data['entities']}
        memory.occurrences = {o['occurrence_id']: Occurrence(**copy.deepcopy(o)) for o in data['occurrences']}
        memory.observations = {o['observation_id']: Observation(**copy.deepcopy(o)) for o in data['observations']}
        for occurrence in memory.occurrences.values():
            if not occurrence.original_support_ids:
                memory._refresh_support_bank(occurrence,rebuild=True)
        memory._observation_entities = dict(data['observation_entities'])
        memory.aliases = {a: e.entity_id for e in memory.entities.values() for a in e.aliases if not e.merged_into}
        memory.version = data['version']
        memory.map_geometry_version = data['map_geometry_version']
        memory.events = copy.deepcopy(data['events'])
        memory.legacy_data = copy.deepcopy(data.get('legacy_data'))
        if compatible_epoch != memory.epoch:
            memory.reset_epoch(memory.epoch+1 if compatible_epoch is None else compatible_epoch)
        return memory
