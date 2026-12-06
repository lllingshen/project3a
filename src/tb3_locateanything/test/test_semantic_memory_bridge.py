"""Thin adapter checks with synthetic sensor data; no ROS/model/runtime claims."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from tb3_locateanything.geometry import Vector3,Quaternion,Transform3D,CameraCalibration
from tb3_locateanything.semantic_memory_bridge import SemanticMemoryMixin,inverse_camera_matrix
from tb3_locateanything.temporal_memory import TemporalMemory,Observation
from tb3_locateanything.visual_memory import Memory


def completed_evidence(node,view,box,geometry):
    from concurrent.futures import wait
    from tb3_locateanything.semantic_memory_bridge import AppearancePending
    try:
        return node._final_evidence(view,box,geometry)
    except AppearancePending:
        wait([record[0] for record in node._final_appearance_pending.values()],timeout=3.)
        return node._final_evidence(view,box,geometry)


def test_camera_inverse_maps_odom_support_to_optical_frame():
    matrix=inverse_camera_matrix(Transform3D(Vector3(1,2,3),Quaternion(0,0,0,1)))
    assert np.allclose(matrix @ [1,2,5,1],[0,0,2,1])


class FakeNode(SemanticMemoryMixin):
    def __init__(self):
        self.p={'semantic_near_distance_m':1.0}
        self.epoch=0
        self.memory=Memory(temporal_memory=TemporalMemory())
        self.odoms=[NS(header=NS(stamp=NS(sec=100,nanosec=0)),pose=NS(pose=NS(position=NS(x=1.,y=2.,z=0.))))]
        self.map_x=10.
        self.events=[]
        self.bridge=NS(imgmsg_to_cv2=lambda image,encoding:image)
        self._init_final_memory()

    def _current_projection(self,frame):
        return NS(transform=NS(translation=NS(x=self.map_x,y=0.,z=0.),rotation=NS(x=0.,y=0.,z=0.,w=1.)))

    def get_clock(self):
        return NS(now=lambda:NS(nanoseconds=100_000_000_000))

    def _status(self,*args,**kwargs):
        self.events.append((args,kwargs))

    def _identity_depth_proof(self,view,box,geometry):
        return dict(surface_group=geometry['surface_group'],depth_stamp_ns=view.stamp_ns,odom_frame='odom')


def add(node,n,xy=(2,3),color='green',label='table'):
    view=node.memory.add_view({'odom_frame':'odom'},n*1_000_000_000,n*.3,0,0,dedicated_capture=True)
    points=[(xy[0]+x*.05,xy[1]+y*.05,2.) for x in range(5) for y in range(5)]
    obj=node.memory.remember(view,label,[10,10,80,80],*xy,temporal_evidence={
        'position_odom':xy,'support_xyz':points,'measured_attributes':{'color':color},
        'provenance':dict(support_valid=True,epoch=0,view_id=view.view_id,stamp_ns=view.stamp_ns,
            depth_stamp_ns=view.stamp_ns,color_evidence=dict(state='SUPPORTED',color=color))})
    return obj


def test_snapshot_projects_temporal_odom_not_mutable_legacy_average():
    node=FakeNode()
    obj=add(node,1)
    add(node,2)
    obj.x,obj.y=999,999
    first=node._final_snapshot()
    assert first.objects[0].position==(12.,3.)
    assert first.robot_position==(11.,2.)
    assert first.objects[0].attribute_evidence[0].observed=='green'
    assert first.objects[0].geometry_valid
    assert node._final_snapshot().geometry_version==first.geometry_version
    node.map_x+=.00001
    assert node._final_snapshot().geometry_version==first.geometry_version
    assert node._final_snapshot().objects[0].position==first.objects[0].position
    node.map_x+=.01
    assert node._final_snapshot().objects[0].position==first.objects[0].position
    node.map_x+=.5
    later=node._final_snapshot()
    assert later.geometry_version==first.geometry_version+1
    assert later.objects[0].occurrence_id==first.objects[0].occurrence_id
    from tb3_query.semantic_codec import snapshot_to_dict,snapshot_from_dict
    assert snapshot_from_dict(snapshot_to_dict(later))==later


def test_old_request_descriptions_never_become_attribute_evidence():
    node=FakeNode()
    obj=add(node,1,color='black',label='chair')
    obj.descriptions.add('go to the purple chair')
    snapshot=node._final_snapshot()
    assert all(e.observed=='black' for e in snapshot.objects[0].attribute_evidence)


def test_epoch_change_invalidates_geometry_and_location():
    node=FakeNode()
    add(node,1)
    node.epoch=1
    obj=node._final_snapshot().objects[0]
    assert obj.location_status=='incompatible_epoch'
    assert not obj.geometry_valid


def test_evidence_returns_cached_odom_and_keeps_palette_per_view_box():
    node=FakeNode()
    image=np.zeros((100,100,3),np.uint8)
    image[10:90,10:90]=(0,150,0)
    box=[10.,10.,90.,90.]
    geometry={'localization_source':'aligned_depth','depth_m':2.,
              'surface_group':{'pixels':[[40,40],[60,60]],'odom_xyz':[[1,2,3],[2,3,4]]}}
    payload={'image':image,'depth_m':np.full((100,100),2.),
       'camera_to_odom':Transform3D(Vector3(0,0,0),Quaternion(0,0,0,1)),
       'depth_geometry':{tuple(box):(Vector3(7,8,9),geometry)}}
    view=node.memory.add_view(payload,1_000_000_000,0,0,0,dedicated_capture=True)
    evidence=completed_evidence(node,view,box,geometry)
    assert evidence['position_odom']==(7,8)
    assert evidence['measured_attributes']=={'color':'green'}
    assert not evidence['appearance_valid']
    evidence['measured_attributes']['color']='purple'
    assert node._final_evidence(view,box,geometry)['measured_attributes']['color']=='green'


def test_historical_snapshot_retains_old_attribute_and_old_both_endpoint_geometry():
    node=FakeNode()
    first=add(node,1,xy=(0,0),color='white',label='chair')
    add(node,2,xy=(.5,0),color='green',label='table')
    add(node,3,xy=(0,0),color='white',label='chair')
    add(node,4,xy=(.5,0),color='green',label='table')
    snapshot=node._final_snapshot()
    assert snapshot.history
    relation=next(h for h in snapshot.history if h.subject.category=='chair')
    assert relation.subject.position==(10.,0.) and relation.reference.position==(10.5,0.)
    assert relation.subject.attribute_evidence[0].observed=='white'
    assert relation.reference.attribute_evidence[0].observed=='green'


def appearance_input(node, sparse=False):
    image=np.full((100,100,3),(0,150,0),np.uint8)
    depth=np.full((100,100),2.)
    if sparse:
        depth[:]=np.nan
        depth[30:59,30:59]=2.  # Palette admits >10%; appearance needs >=15%.
    box=[10.,10.,90.,90.]
    geometry={'localization_source':'aligned_depth','depth_m':2.,
              'surface_group':{'pixels':[[40,40]],'odom_xyz':[[1,2,3],[2,3,4]]}}
    payload={'image':image,'depth_m':depth,
       'camera_to_odom':Transform3D(Vector3(0,0,0),Quaternion(0,0,0,1)),
       'depth_geometry':{tuple(box):(Vector3(7,8,9),geometry)}}
    return node.memory.add_view(payload,1_000_000_000,0,0,0,dedicated_capture=True),box,geometry


def test_sparse_valid_foreground_abstains_without_poisoning_worker_health(monkeypatch):
    from tb3_locateanything.appearance_encoder import FrozenAppearanceEncoder
    node=FakeNode()
    node.final_appearance=FrozenAppearanceEncoder('/unused/python','/unused/model')
    monkeypatch.setattr(node.final_appearance,'_start',lambda:pytest.fail('quality-rejected crop started worker'))
    view,box,geometry=appearance_input(node,sparse=True)
    evidence=completed_evidence(node,view,box,geometry)
    assert evidence['measured_attributes']=={'color':'green'}
    assert evidence['descriptor']==() and not evidence['appearance_valid']
    assert 'appearance_unavailable' in evidence['provenance']
    assert 'appearance_error' not in evidence['provenance']
    assert node._final_appearance_error is None
    assert node.events[-1][0]==('appearance_unavailable',)
    assert node._final_evidence(view,box,geometry)==evidence  # Cached abstention.


@pytest.mark.parametrize('error',[RuntimeError('worker protocol'),ValueError('malformed model response'),
                                  OSError('worker pipe'),TimeoutError('worker timeout')])
def test_appearance_worker_and_malformed_result_errors_remain_infrastructure_errors(error):
    node=FakeNode()
    def fail(*args):raise error
    node.final_appearance=NS(encode=fail)
    view,box,geometry=appearance_input(node)
    evidence=completed_evidence(node,view,box,geometry)
    assert not evidence['appearance_valid'] and evidence['descriptor']==()
    assert evidence['provenance']['appearance_error']==str(error)
    assert node._final_appearance_error==str(error)
    assert node.events[-1][0]==('appearance_error',)


@pytest.mark.parametrize('box',[(-1,0,60,60),(0,0,120,60),(0,0,20,60)])
def test_clipped_and_small_valid_appearance_crops_are_unavailable(box):
    from tb3_locateanything.appearance_encoder import AppearanceUnavailable,foreground_crop
    with pytest.raises(AppearanceUnavailable):
        foreground_crop(np.zeros((100,100,3),np.uint8),np.ones((100,100),bool),box)


@pytest.mark.parametrize('box',[(40,0,20,60),(0,0,float('nan'),60),(0,0,60),None])
def test_malformed_appearance_geometry_is_not_quality_abstention(box):
    from tb3_locateanything.appearance_encoder import AppearanceUnavailable,foreground_crop
    with pytest.raises(ValueError) as error:
        foreground_crop(np.zeros((100,100,3),np.uint8),np.ones((100,100),bool),box)
    assert not isinstance(error.value,AppearanceUnavailable)
