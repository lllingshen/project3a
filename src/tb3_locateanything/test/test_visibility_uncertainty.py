"""Source regressions for uncertainty propagation and compatible rival scope."""
import numpy as np
import pytest
from tb3_locateanything.support_assessment import support_visibility
from tb3_locateanything.vacancy import check_support_rays
from tb3_locateanything.temporal_memory import TemporalMemory
from test_temporal_memory import entity,observation,vacancy,SUPPORT


def scene(kind):
    depth=np.full((100,100),4.)
    if kind=='edge':
        for x,y,z in SUPPORT:
            depth[int(round(100*y/z+50)),int(round(100*x/z+50))+2]=z
    elif kind=='hole':
        for x,y,z in SUPPORT:depth[int(round(100*y/z+50)),int(round(100*x/z+50))]=np.nan
    elif kind=='occluded':depth[:]=1.
    return depth

@pytest.mark.parametrize('kind,expected',[('edge','retained'),('empty','farther'),('hole','invalid'),('occluded','nearer')])
def test_projected_pose_bound_keeps_depth_edges_distinct_from_empty_space(kind,expected):
    states=support_visibility(SUPPORT,scene(kind),(100,100,50,50),np.eye(4))
    assert set(states)=={expected}

@pytest.mark.parametrize('kind,vacated',[('edge',False),('hole',False),('occluded',False),('empty',True)])
def test_vacancy_adapter_uses_same_uncertainty_footprint(kind,vacated):
    result=check_support_rays(SUPPORT,scene(kind),(100,100,50,50),np.eye(4),
        support_epoch=0,view_epoch=0,stamp_ns=1,depth_stamp_ns=1)
    assert (result.state=='VACATED') is vacated


def test_wrong_measured_color_cannot_block_mutual_identity_association():
    memory=TemporalMemory(defer_relocations=True)
    green=entity(memory,start=1,category='table',measured_attributes={'color':'green'})
    blue=entity(memory,start=3,position=(3.,0.),category='table',measured_attributes={'color':'blue'})
    vacancy(memory,green,start=10);vacancy(memory,blue,start=12)
    for n,xy,color in [(20,(1.,0.),'green'),(21,(1.,0.),'green'),(22,(4.,0.),'blue'),(23,(4.,0.),'blue')]:
        memory.ingest(observation(n,xy,category='table',measured_attributes={'color':color}))
    results=memory.finalize_view('frame_complete')
    assert {a.entity_id for a in results if a.action=='relocated'}=={green,blue}


def test_compatible_indistinguishable_rival_still_blocks_association():
    memory=TemporalMemory(defer_relocations=True)
    old=entity(memory,measured_attributes={'color':'green'});vacancy(memory,old,start=10)
    for n,xy in [(20,(1.,0.)),(21,(1.,0.)),(22,(2.,0.)),(23,(2.,0.))]:
        memory.ingest(observation(n,xy,measured_attributes={'color':'green'}))
    assert not memory.finalize_view('frame_complete')
    assert memory.current(old)['occurrence_id']=='occurrence_0'


def test_real_static_depth_edge_retains_episode_through_visibility_and_ingest():
    from pathlib import Path
    from tb3_locateanything.support_assessment import assess_support,support_point_key,STATIONARY_SUPPORTED
    from tb3_locateanything.temporal_memory import Observation
    data=np.load(Path(__file__).parent/'fixtures/static_edge_regression.npz')
    old,new=data['old_support'],data['new_support']
    forward=support_visibility(old,data['new_depth'],data['new_intrinsics'],data['new_matrix'])
    reverse=support_visibility(new,data['old_depth'],data['old_intrinsics'],data['old_matrix'])
    assert assess_support(old,new,forward,new_visibility=reverse).state==STATIONARY_SUPPORTED
    memory=TemporalMemory()
    first=memory.ingest(Observation('old','old_view',1,0,'table',tuple(data['old_position']),(0.,0.),support_xyz=tuple(map(tuple,old))))
    proof=dict(support_visibility={first.occurrence_id:forward},support_visibility_keys={first.occurrence_id:[support_point_key(p) for p in old]},new_support_visibility_in_old={first.occurrence_id:reverse})
    second=memory.ingest(Observation('new','new_view',2,0,'table',tuple(data['new_position']),tuple(data['camera_position']),support_xyz=tuple(map(tuple,new)),provenance=proof))
    assert second.entity_id==first.entity_id and second.occurrence_id==first.occurrence_id
    assert len(memory.entities)==1
