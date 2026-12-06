"""Synthetic state/geometry checks, not visual re-identification acceptance."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest

from tb3_locateanything.temporal_memory import Observation, TemporalMemory, registered_support_stationary
from tb3_locateanything.vacancy import check_support_rays
from tb3_locateanything.visual_memory import Memory
from tb3_locateanything.appearance_encoder import foreground_crop


SECOND = 1_000_000_000
SUPPORT = tuple((x, y, 2.) for x in (-.4, -.2, 0, .2, .4) for y in (-.4, -.2, 0, .2, .4))


def observation(n, position=(0., 0.), camera=None, descriptor=(1., 0., 0.), category='chair', **kw):
    return Observation(category+':'+str(n), 'v'+str(n), n*SECOND, 0, category, position,
                       camera or (n*.3, 0.),
                       support_xyz=tuple((x+position[0],y+position[1],z) for x,y,z in SUPPORT),
                       descriptor=descriptor, confirmed=True, **kw)


def entity(memory, start=1, position=(0., 0.), descriptor=(1., 0., 0.), category='chair', **kw):
    a = memory.ingest(observation(start, position, descriptor=descriptor, category=category, **kw))
    memory.ingest(observation(start+1, position, descriptor=descriptor, category=category, **kw))
    memory.bind_alias(a.entity_id, category+'_'+str(start), confirmed=True)
    return a.entity_id


def vacancy(memory, eid, start=5, depth=4.):
    outputs = []
    matrix = np.eye(4)
    matrix[0,3],matrix[1,3] = [-p for p in memory.current(eid)['position']]
    for n in (start, start+1):
        outputs.append(memory.observe_vacancy(eid, depth=np.full((100,100), depth),
            intrinsics=(100,100,50,50), odom_to_camera=matrix, stamp_ns=n*SECOND,
            depth_stamp_ns=n*SECOND, view_id='empty'+str(n), camera_position=(n*.3,0)))
    return outputs


@pytest.mark.parametrize('displacement', [.25, 2.])
def test_distinctive_relocation_has_new_episode_no_old_new_average(displacement):
    memory = TemporalMemory()
    old = entity(memory)
    old_occ = memory.current(old)['occurrence_id']
    vacancy(memory, old)
    first = memory.ingest(observation(10, (displacement,0)))
    assert first.action == 'hypothesis'
    assert memory.current(first.entity_id)['identity_status'] == 'unresolved'
    moved = memory.ingest(observation(11, (displacement+.01,0)))
    assert moved.action == 'relocated'
    assert moved.entity_id == old
    assert memory.current('chair_1')['position'][0] == pytest.approx(displacement+.005)
    assert memory.current(old)['occurrence_id'] != old_occ
    assert memory.occurrences[old_occ].position == (0.,0.)
    assert memory.occurrences[old_occ].status == 'historical'
    assert sum(e.identity_status == 'accepted' and not e.merged_into for e in memory.entities.values()) == 1


def test_small_displacement_intercepted_before_vacancy_and_no_merge():
    memory = TemporalMemory()
    old = entity(memory)
    admission = memory.ingest(observation(10, (.25,0)))
    assert admission.entity_id != old
    assert memory.current(old)['position'] == [0.,0.]
    assert memory.current(old)['location_status'] == 'current'
    assert memory.current(admission.entity_id)['identity_status'] == 'unresolved'


def test_stationary_noise_does_not_create_motion():
    memory = TemporalMemory()
    eid = entity(memory)
    a = memory.ingest(observation(3,(.04,.02)))
    assert a.entity_id == eid and a.action == 'provisional_spatial'
    assert len(memory.occurrences) == 1


def test_development_partial_surface_shift_keeps_episode_without_averaging():
    fixture=json.loads((Path(__file__).parent/'fixtures/stationary_partial_chair.json').read_text())
    memory=TemporalMemory()
    old=fixture['old'];new=fixture['new']
    first=replace(observation(1),position=tuple(old['position']),support_xyz=tuple(map(tuple,old['support_xyz'])))
    second=replace(observation(2),position=tuple(new['position']),support_xyz=tuple(map(tuple,new['support_xyz'])))
    eid=memory.ingest(first).entity_id
    second=replace(second,provenance={'support_visibility':{'occurrence_0':['retained']*len(first.support_xyz)},
        'new_support_visibility_in_old':{'occurrence_0':['retained']*len(second.support_xyz)}})
    result=memory.ingest(second)
    assert result.entity_id==eid and result.action=='stationary'
    assert memory.current(eid)['position']==old['position']
    assert len(memory.occurrences)==1
    assert len(memory.current(eid)['support_xyz'])<=64


@pytest.mark.parametrize('shift', [.15,.25,.4])
@pytest.mark.parametrize('axis', [0,1])
def test_partial_support_rule_does_not_align_away_small_motion(shift,axis):
    fixture=json.loads((Path(__file__).parent/'fixtures/stationary_partial_chair.json').read_text())
    old=fixture['old']['support_xyz']
    new=[[v+(shift if k==axis else 0) for k,v in enumerate(point)] for point in fixture['new']['support_xyz']]
    assert not registered_support_stationary(old,new)


def test_same_supported_surface_class_disagreement_is_not_split_into_clean_objects():
    memory = TemporalMemory()
    eid = entity(memory)
    result = memory.ingest(observation(3,category='table'))
    assert result.entity_id == eid
    assert len(memory.entities) == 1


def test_opt_in_memory_retains_lifetime_class_conflict_rejection():
    temporal = TemporalMemory()
    memory = Memory(confirm_classes=True, class_labels=('chair','table'), temporal_memory=temporal)
    objects = []
    for n,label in ((1,'chair'),(2,'chair'),(3,'table'),(4,'table')):
        view=memory.add_view({},n*SECOND,n*.3,0,0,dedicated_capture=True)
        objects.append(memory.remember(view,label,[10,10,80,80],0,0,
            temporal_evidence={'support_xyz':SUPPORT,'provenance':dict(support_valid=True,
                view_id=view.view_id,stamp_ns=view.stamp_ns,depth_stamp_ns=view.stamp_ns,epoch=0)}))
    assert objects[0] is objects[1] is objects[2] is objects[3]
    assert len(memory.landmarks)==1 and objects[-1].conflicted


def test_occlusion_unchanged_never_proves_vacancy():
    memory = TemporalMemory()
    eid = entity(memory)
    assert {r['state'] for r in vacancy(memory,eid,depth=1.)} == {'OCCLUDED'}
    assert memory.current(eid)['location_status'] == 'current'
    assert not memory.occurrences[memory.current(eid)['occurrence_id']].vacancy_views


@pytest.mark.parametrize('reason', ['same_view','same_pose'])
def test_repeated_image_or_pose_does_not_count_as_independent_vacancy(reason):
    memory = TemporalMemory()
    eid = entity(memory)
    for n in (5,6):
        memory.observe_vacancy(eid,depth=np.full((100,100),4.),intrinsics=(100,100,50,50),
            odom_to_camera=np.eye(4),stamp_ns=n*SECOND,depth_stamp_ns=n*SECOND,
            view_id='same' if reason=='same_view' else str(n),
            camera_position=(0,0) if reason=='same_pose' else (n*.3,0))
    assert memory.current(eid)['location_status'] == 'suspected_moved'


def test_identical_swap_is_ambiguous_no_forced_identity():
    memory = TemporalMemory()
    first = entity(memory,position=(0,0))
    second = entity(memory,start=3,position=(2,0),visible_entity_ids=(first,))
    vacancy(memory,first,start=6)
    vacancy(memory,second,start=8)
    a = memory.ingest(observation(12,(1,1)))
    b = memory.ingest(observation(13,(1,1)))
    assert a.entity_id == b.entity_id
    assert memory.current(b.entity_id)['identity_status'] == 'unresolved'
    assert not any(e['kind']=='relocated' for e in memory.events)


def test_covisible_objects_cannot_link_even_with_same_descriptor():
    memory = TemporalMemory()
    first = entity(memory)
    second = entity(memory,start=3,position=(2,0),visible_entity_ids=(first,))
    assert first in memory.entities[second].cannot_link
    assert second in memory.entities[first].cannot_link
    assert memory.entities[second].identity_status == 'accepted'


def test_one_view_appearance_not_sufficient():
    memory = TemporalMemory()
    first = entity(memory)
    vacancy(memory,first)
    new = memory.ingest(observation(10,(2,0),camera=(0,0)))
    memory.ingest(observation(11,(2,0),camera=(.1,0)))
    assert memory.current(new.entity_id)['identity_status'] == 'unresolved'


def test_missing_descriptor_does_not_claim_reidentification():
    memory = TemporalMemory()
    old = entity(memory)
    vacancy(memory,old)
    a = memory.ingest(observation(10,(.25,0),descriptor=()))
    memory.ingest(observation(11,(.25,0),descriptor=()))
    assert memory.current(a.entity_id)['identity_status'] == 'unresolved'
    assert not any(e['kind']=='relocated' for e in memory.events)


def test_mutual_best_rejects_competing_new_tracks():
    memory = TemporalMemory()
    old = entity(memory)
    first = memory.ingest(observation(5,(2,0)))
    second = memory.ingest(observation(6,(3,0)))
    vacancy(memory,old,start=7)
    memory.ingest(observation(10,(2,0)))
    memory.ingest(observation(11,(3,0)))
    assert memory.current(first.entity_id)['identity_status'] == 'unresolved'
    assert memory.current(second.entity_id)['identity_status'] == 'unresolved'


def test_catalog_batch_waits_for_later_same_frame_competitor():
    memory = TemporalMemory(defer_relocations=True)
    old = entity(memory)
    vacancy(memory,old)
    first = memory.ingest(observation(10,(2,0)))
    first2 = memory.ingest(replace(observation(11,(2,0)),view_id='batch'))
    assert first2.action != 'relocated'
    memory.ingest(replace(observation(12,(3,0)),view_id='batch'))
    assert memory.finalize_view('batch') == []
    assert memory.current(first.entity_id)['identity_status'] == 'unresolved'


def test_map_correction_invalidates_geometry_but_never_moves_object():
    memory = TemporalMemory()
    eid = entity(memory)
    before = memory.current(eid)
    memory.map_correction()
    after = memory.current(eid)
    assert before['position'] == after['position']
    assert before['occurrence_id'] == after['occurrence_id']
    assert after['geometry_version'] > before['geometry_version']
    memory.reset_epoch(1)
    assert memory.current(eid)['location_status'] == 'incompatible_epoch'
    with pytest.raises(ValueError):memory.ingest(observation(5))


def test_motion_after_selection_changes_certificate_fields_immediately():
    memory = TemporalMemory()
    eid = entity(memory)
    before = memory.current(eid)
    memory.ingest(observation(5,(.25,0)))
    after = memory.current(eid)
    assert before['occurrence_version'] == after['occurrence_version']
    assert after['location_status'] == 'current'
    assert any(e['kind']=='predecessor_hypotheses' for e in memory.events)


def test_history_uses_both_old_positions_when_both_objects_move():
    memory = TemporalMemory()
    chair = entity(memory,position=(0,0))
    table = entity(memory,start=1,position=(.5,0),descriptor=(0,1,0),category='table')
    assert chair != table
    vacancy(memory,chair,start=5)
    vacancy(memory,table,start=7)
    memory.ingest(observation(10,(3,0)))
    memory.ingest(observation(11,(3,0)))
    memory.ingest(observation(12,(6,0),descriptor=(0,1,0),category='table'))
    memory.ingest(observation(13,(6,0),descriptor=(0,1,0),category='table'))
    history=memory.history_near([chair],[table],.8)
    assert len(history)==1
    assert history[0]['subject']['position']==(0.,0.)
    assert history[0]['reference']['position']==(.5,0.)
    assert memory.current(chair)['position']==[3.,0.]
    assert memory.current(table)['position']==[6.,0.]


def test_serialization_roundtrip_and_safe_legacy_migration():
    memory = TemporalMemory()
    eid = entity(memory)
    state = json.loads(json.dumps(memory.snapshot()))
    restored = TemporalMemory.restore(state,compatible_epoch=0)
    assert restored.current('chair_1') == memory.current(eid)
    assert TemporalMemory.restore(state).current(eid)['location_status'] == 'incompatible_epoch'
    legacy={'landmarks':[{'object_id':'chair_0','x':1,'y':2,'descriptions':['purple chair']}]}
    migrated=TemporalMemory.restore(legacy,compatible_epoch=0)
    assert migrated.legacy_data == legacy and not migrated.entities


def test_memory_adapter_preserves_alias_and_removes_old_active_gallery_on_relocation():
    temporal=TemporalMemory()
    memory=Memory(temporal_memory=temporal)
    def remember(n,position):
        view=memory.add_view({},n*SECOND,n*.3,0,0,dedicated_capture=True)
        return memory.remember(view,'chair',[10,10,80,80],position,0,
            temporal_evidence={'descriptor':[1,0,0],'appearance_valid':True,
             'support_xyz':tuple((x+position,y,z) for x,y,z in SUPPORT),'provenance':{'support_valid':True,'view_id':view.view_id,
                'stamp_ns':view.stamp_ns,'depth_stamp_ns':view.stamp_ns,'epoch':0}})
    old=remember(1,0)
    remember(2,0)
    vacancy(temporal,old.object_id)
    remember(10,.25)
    new=remember(11,.25)
    assert new.object_id == old.object_id
    assert new.x == .25 and len(memory.landmarks)==1
    assert all(v.stamp_ns >= 10*SECOND or not v.observations for v in memory.views)
    assert memory.serialize()['landmarks'][0]['temporal']['identity_status']=='accepted'


@pytest.mark.parametrize('mode,expected', [('empty','VACATED'),('near','OCCLUDED'),('same','INCONCLUSIVE'),
    ('invalid','NOT_CHECKED'),('fov','NOT_CHECKED'),('epoch','NOT_CHECKED'),('clock','NOT_CHECKED'),('one','NOT_CHECKED')])
def test_support_ray_outcomes(mode,expected):
    depth=np.full((100,100),{'near':1.,'same':2.}.get(mode,4.))
    tf=np.eye(4)
    if mode=='invalid':depth[:]=np.nan
    if mode=='fov':tf[0,3]=10
    result=check_support_rays(SUPPORT[:1] if mode=='one' else SUPPORT,depth,(100,100,50,50),tf,
        support_epoch=0,view_epoch=int(mode=='epoch'),stamp_ns=SECOND,
        depth_stamp_ns=SECOND+(10_000_000 if mode=='clock' else 0))
    assert result.state==expected


def test_partial_surface_is_not_absence():
    depth=np.full((100,100),4.)
    depth[:50,:]=2.
    result=check_support_rays(SUPPORT,depth,(100,100,50,50),np.eye(4),
        support_epoch=0,view_epoch=0,stamp_ns=SECOND,depth_stamp_ns=SECOND)
    assert result.state=='INCONCLUSIVE'


def test_appearance_mask_quality_and_fixed_crop():
    image=np.full((80,100,3),200,np.uint8)
    mask=np.zeros((80,100),bool)
    with pytest.raises(ValueError):foreground_crop(image,mask,(10,10,70,70))
    mask[20:60,20:60]=True
    assert foreground_crop(image,mask,(10,10,70,70)).startswith(b'\x89PNG')
