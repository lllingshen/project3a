"""Development source-contract cases. These do not claim real reidentification."""
from dataclasses import replace
import copy
import threading
import time
import pytest
from test_temporal_memory import observation,entity,vacancy,SECOND
from test_semantic_memory_bridge import FakeNode,appearance_input
from tb3_locateanything.temporal_memory import TemporalMemory
from tb3_locateanything.semantic_memory_bridge import AppearancePending


def test_worker_returns_without_blocking_and_admits_only_on_executor():
    node=FakeNode();entered=threading.Event();release=threading.Event()
    def encode(*args):
        entered.set();release.wait(2.);return (1.,0.)
    from types import SimpleNamespace
    node.final_appearance=SimpleNamespace(encode=encode)
    view,box,geometry=appearance_input(node)
    started=time.monotonic()
    try:
        with pytest.raises(AppearancePending):node._final_evidence(view,box,geometry)
        assert time.monotonic()-started<.25
        assert entered.wait(1.) and not view.payload['final_evidence']
        assert not node.memory.temporal_memory.observations
        release.set()
        for record in node._final_appearance_pending.values():record[0].result(timeout=2.)
        result=node._final_evidence(view,box,geometry)
        assert result['descriptor']==(1.,0.) and result['appearance_valid']
        assert not node.memory.temporal_memory.observations
    finally:
        release.set();node._final_appearance_pool.shutdown(wait=True)


@pytest.mark.parametrize('poor',['missing','truncated'])
def test_poor_first_crop_cannot_block_later_independent_good_views(poor):
    m=TemporalMemory();old=entity(m);vacancy(m,old)
    first=observation(10,(2.,0.),descriptor=() if poor=='missing' else (0.,1.,0.),
                      provenance={'crop_truncated':poor=='truncated'})
    candidate=m.ingest(first)
    assert m.current(candidate.entity_id)['identity_status']=='unresolved'
    m.ingest(observation(11,(2.,0.)))
    result=m.ingest(observation(12,(2.,0.)))
    assert result.action=='relocated' and result.entity_id==old
    assert m.occurrences['occurrence_0'].position==(0.,0.)


def test_below_positive_score_alone_is_unknown_not_permanent_veto():
    m=TemporalMemory(defer_relocations=True);old=entity(m);vacancy(m,old)
    m.ingest(observation(10,(2.,0.)))
    m.ingest(observation(11,(2.,0.)))
    m.ingest(observation(12,(2.,0.),camera=(3.,0.),descriptor=(0.,1.,0.)))
    assert m.finalize_view('v12')[0].action=='relocated'
    assessment=[e for e in m.events if e['kind']=='appearance_assessment'][-1]
    assert assessment['assessments'][0]['views'][-1]['state']=='UNKNOWN'

@pytest.mark.parametrize('vacancy_first',[True,False])
def test_original_timestamp_evidence_order_has_same_final_association(vacancy_first):
    m=TemporalMemory(defer_relocations=True);old=entity(m)
    if vacancy_first:vacancy(m,old,start=5)
    m.ingest(observation(10,(2.,0.)));m.ingest(observation(11,(2.,0.)))
    if not vacancy_first:vacancy(m,old,start=5)
    outcomes=m.finalize_view('empty6')
    assert len(outcomes)==1 and outcomes[0].action=='relocated' and outcomes[0].entity_id==old


def test_later_occluder_preserves_timestamped_departure_proof():
    m=TemporalMemory();old=entity(m);vacancy(m,old,start=5)
    occ=m.occurrences[m.current(old)['occurrence_id']]
    proof=copy.deepcopy(occ.vacancy_history)
    vacancy(m,old,start=7,depth=1.)
    assert occ.vacancy_views==proof and occ.vacancy_history==proof
    assert occ.status=='vacated' and occ.visibility_events[-1]['evidence']['state']=='OCCLUDED'


def test_identical_gap_observations_make_swap_and_non_swap_equally_uncertain():
    def observed_sequence():
        m=TemporalMemory();a=entity(m);b=entity(m,start=3,position=(2,0),visible_entity_ids=(a,))
        m.ingest(observation(20,(0,0),visible_entity_ids=(b,)))
        m.ingest(observation(21,(2,0),visible_entity_ids=(a,)))
        return m,a,b
    # There is intentionally no simulator swap flag in either sensor stream.
    for _ in ('swap','no_swap'):
        m,a,b=observed_sequence()
        assert m.current(a)['continuity_status']=='ambiguous'
        assert m.current(b)['ambiguity_group']==[a,b]
        assert m.current(a)['location_status']=='current'
        assert m.current(b)['location_status']=='current'


def fragmented_stationary_memory(covisible=False):
    import json
    from pathlib import Path
    fixture=json.loads((Path(__file__).parent/'fixtures/stationary_partial_chair.json').read_text())
    points=tuple(map(tuple,fixture['old']['support_xyz']))
    origin=tuple(fixture['old']['position'])
    m=TemporalMemory(defer_relocations=True)
    old=m.ingest(replace(observation(1,origin),support_xyz=points)).entity_id
    m.ingest(replace(observation(2,origin),support_xyz=points))
    m.bind_alias(old,'chair_old',confirmed=True)
    shifted=(origin[0]+.25,origin[1])
    candidate=m.ingest(replace(observation(4,shifted,visible_entity_ids=(old,) if covisible else ()),support_xyz=())).entity_id
    m.bind_alias(candidate,'chair_fragment',confirmed=True)
    for n in (5,6):
        m.ingest(replace(observation(n,shifted),support_xyz=points,provenance={
            'support_visibility':{'occurrence_0':['retained']*len(points)},
            'new_support_visibility_in_old':{'occurrence_0':['retained']*len(points)}}))
    return m,old,candidate


def test_stationary_fragment_consolidation_keeps_occurrence_and_can_be_reversed():
    m,old,fragment=fragmented_stationary_memory()
    before=copy.deepcopy(m.current(old));out=m.finalize_view('v6')
    assert len(out)==1 and out[0].action=='stationary_consolidated'
    assert m.current('chair_fragment')['entity_id']==old
    assert m.current(old)['occurrence_id']==before['occurrence_id']
    assert m.current(old)['position']==before['position']
    version=m.version;m.undo_stationary_consolidation(version)
    assert m.current('chair_fragment')['entity_id']==fragment
    assert m.current('chair_old')['entity_id']==old


def test_covisible_fragment_never_consolidates():
    m,old,fragment=fragmented_stationary_memory(covisible=True)
    assert not m.finalize_view('v6')
    assert m.current(old)['entity_id']!=m.current(fragment)['entity_id']


def test_gallery_consolidation_failure_rolls_back_temporal_aliases(monkeypatch):
    from tb3_locateanything.visual_memory import Memory
    m,old,fragment=fragmented_stationary_memory()
    gallery=Memory();gallery.temporal_memory=m;view=gallery.add_view({},7*SECOND,0,0,0,dedicated_capture=True)
    before=m.snapshot()
    def fail(_):raise ValueError('gallery co-visible conflict')
    monkeypatch.setattr(gallery,'_apply_temporal_relocation',fail)
    with pytest.raises(ValueError,match='gallery co-visible'):gallery.finalize_temporal_view(view)
    assert m.snapshot()==before


def test_gallery_transaction_undo_preserves_monotonic_versions(monkeypatch):
    from tb3_locateanything.visual_memory import Memory
    m,old,fragment=fragmented_stationary_memory()
    gallery=Memory();gallery.temporal_memory=m;view=gallery.add_view({},7*SECOND,0,0,0,dedicated_capture=True)
    gallery.finalize_temporal_view(view);version=m.version
    assert m.current(fragment)['entity_id']==old
    gallery.undo_stationary_consolidation(version)
    assert m.current(fragment)['entity_id']==fragment and m.version>version


def test_support_visibility_is_bound_to_points_not_mutable_cloud_indices():
    from tb3_locateanything.support_assessment import support_point_key
    m=TemporalMemory();old=entity(m);occ=m.occurrences[m.current(old)['occurrence_id']]
    points=list(occ.support_xyz)
    obs=observation(8,provenance={'support_visibility':{occ.occurrence_id:['farther']+['retained']*(len(points)-1)},
        'support_visibility_keys':{occ.occurrence_id:[support_point_key(p) for p in points]}})
    occ.support_xyz=list(reversed(points))
    assert m._visibility(obs,occ)[-1]=='farther' and m._visibility(obs,occ)[0]=='retained'
    occ.support_xyz[0]=(999.,999.,999.)
    assert m._visibility(obs,occ)[0]=='invalid'


def test_mutual_visibility_does_not_penalize_newly_revealed_static_back_surface():
    from tb3_locateanything.support_assessment import assess_support,STATIONARY_SUPPORTED
    # Nonplanar separated measured support; added back surface was occluded in
    # the first image, not a correspondence failure or free-space proof.
    old=tuple((x,y,z) for x in (-.3,0,.3) for y in (-.3,0,.3) for z in (1.,1.3))
    extra=tuple((x,y,z+.6) for x,y,z in old)
    result=assess_support(old,old+extra,['retained']*len(old),
        new_visibility=['retained']*len(old)+['nearer']*len(extra))
    assert result.state==STATIONARY_SUPPORTED
    moved=assess_support(old,old+extra,['retained']*len(old),
        new_visibility=['retained']*len(old)+['farther']*len(extra))
    assert moved.state!='STATIONARY_SUPPORTED'
