"""Production arrival-verification callback units with synthetic RGB-D evidence.

Uses the existing real motion-check method and fake admitted/categorized views;
these checks do not validate the camera, model, or navigation in Gazebo.
"""
from pathlib import Path
from types import MethodType, SimpleNamespace
import sys
import time

import pytest
pytest.importorskip('rclpy')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/tb3_locateanything/test'))
from test_visual_memory_node import node
from tb3_locateanything import locateanything_node as module
from tb3_locateanything.semantic_query_bridge import SemanticQueryBridge
from tb3_query.task_spec import parse_task
from tb3_query.evidence_contract import (ObjectSnapshot,MemorySnapshot,ConstraintEvidence,SUPPORTED)


def prepare_verification(node,fresh_color='white',fresh_identity='chair_0'):
    spec=parse_task('go to white chair',task_id='verify')
    old=99_000_000_000;now=99_950_000_000
    proofs=[ConstraintEvidence('color',SUPPORTED,observed='white',entity_id='entity_0',occurrence_id='occ_0',
        observation_ids=('old',),stamp_ns=old,source_kind='rgbd_palette')]
    if fresh_color is not None:
        proofs.append(ConstraintEvidence('color',SUPPORTED,observed=fresh_color,entity_id='entity_0',occurrence_id='occ_0',
            observation_ids=('fresh',),stamp_ns=now,source_kind='rgbd_palette'))
    item=ObjectSnapshot('entity_0','occ_0','chair',(1.,0.),aliases=('chair_0',),
        observation_ids=('old','fresh'),image_ids=('old_view','fresh_view'),stamp_ns=now,
        attribute_evidence=tuple(proofs))
    snapshot=MemorySnapshot((item,),stamp_ns=node.now_ns)
    view=SimpleNamespace(view_id='fresh_view',stamp_ns=now,payload={'final_catalog_complete':True},
                         observations=[{'object_id':fresh_identity}])
    node.memory=SimpleNamespace(temporal_memory=SimpleNamespace(observations={
        'old':SimpleNamespace(view_id='old_view'),'fresh':SimpleNamespace(view_id='fresh_view')}))
    node.p.update(semantic_near_distance_m=1.5,relation_distance_margin_m=.15)
    node.pending=dict(task_spec=spec,robot_moved=False,query_pose=module.odom_pose(node.odoms[-1]),stamp_ns=old,
                      wall_start=time.monotonic(),final_fresh_view=view,verify_entity_id='entity_0')
    node._final_snapshot=lambda:snapshot
    replies=[]
    node._final_reply=lambda action,reason,**kw:replies.append((action,reason,kw))
    node._final_step_query=MethodType(SemanticQueryBridge._final_step_query,node)
    return replies


def test_fresh_stationary_same_identity_and_attributes_can_verify(node):
    replies=prepare_verification(node)
    node._final_step_query()
    assert replies[-1][0]=='VERIFIED'
    proof=node.pending['verification']
    assert proof['fresh_view_id']=='fresh_view' and proof['stationary'] is True
    assert {oid for p in proof['constraints'] for oid in p['observation_ids']}=={'fresh'}

@pytest.mark.parametrize('color,identity',[(None,'chair_0'),('black','chair_0'),('white','chair_1')])
def test_old_color_or_new_wrong_color_or_other_identity_cannot_verify(node,color,identity):
    replies=prepare_verification(node,color,identity)
    node._final_step_query()
    assert replies[-1][0]=='LOOK' and 'verification' not in node.pending
    assert replies[-1][2]['resolution'].candidate_ids==('entity_0',)


def test_existing_motion_check_still_rejects_moved_robot_during_verify(node):
    replies=prepare_verification(node)
    from copy import deepcopy
    moved=deepcopy(node.odoms[-1])
    moved.pose.pose.position.x+=1.
    node._odom_cb(moved)
    with pytest.raises(ValueError,match='moved'):
        node._final_step_query()
    assert not replies


def test_verify_waits_for_stationary_odometry_before_capture(node):
    replies=prepare_verification(node)
    node.pending['query_pose']=None
    node.stationary_since=None
    node._capture=lambda:pytest.fail('must not capture while robot is not stationary')
    node._final_step_query()
    assert not replies and node.pending['query_pose'] is None


def test_coverage_adapter_converts_actual_ros_numpy_calibration(node,monkeypatch):
    """CameraInfo.k and transformed optical coordinates are NumPy in live ROS."""
    import numpy as np
    from sensor_msgs.msg import CameraInfo
    from tb3_locateanything.geometry import Vector3,Quaternion,Transform3D
    from tb3_locateanything.semantic_search_planner import coverage_visibility
    import json
    camera=CameraInfo();camera.k=[100.,0.,80.,0.,100.,60.,0.,0.,1.]
    identity=Transform3D(Vector3(0.,0.,0.),Quaternion(0.,0.,0.,1.))
    optical=Transform3D(Vector3(0.,0.,0.),Quaternion(-2**-.5,0.,0.,2**-.5))
    stamp=node.get_clock().now().nanoseconds
    node.final_search_context=dict(task_id='coverage',task_revision=0,map_epoch=node.epoch,
        started_stamp_ns=stamp-1,geometry_version=7,reference_status='SUPPORTED',reference=dict(position=[0.,3.],geometry_version=1))
    node.final_semantic_capture_positions={}
    published=[]
    node.final_perception_pub=SimpleNamespace(publish=lambda msg:published.append(json.loads(msg.data)))
    node._current_projection=lambda frame:identity
    monkeypatch.setattr(module,'tf_geometry',lambda transform:transform)
    node._status=lambda *args,**kwargs:None
    view=SimpleNamespace(view_id='coverage_live_types',stamp_ns=stamp,x=0.,y=0.,payload=dict(
        final_search_context=dict(node.final_search_context),final_map_projection=identity,
        odom_frame='odom',odom_pose=(0.,0.,0.),camera_to_odom=optical,
        depth_m=np.full((120,160),4.,dtype=np.float32),
        calibration=SimpleNamespace(fx=camera.k[0],fy=camera.k[4],cx=camera.k[2],cy=camera.k[5])))
    # Strict external JSON validation deliberately rejects NumPy types.
    assert not coverage_visibility(view.payload['depth_m'],tuple(camera.k[i] for i in (0,4,2,5)))['camera_usable']
    SemanticQueryBridge._final_perception_complete(node,view)
    assert published[-1]['camera_usable'] and not published[-1]['occluded']
    assert published[-1]['geometry_version']==7
    assert published[-1]['visibility']['measurements']['reference_u']==pytest.approx(80.)


def test_arrival_preserves_new_supported_target_ambiguity_as_ask(node):
    from dataclasses import replace
    replies=prepare_verification(node)
    snapshot=node._final_snapshot()
    original=snapshot.objects[0]
    second=replace(original,entity_id='entity_1',occurrence_id='occ_1',aliases=('chair_1',),
        position=(2.,0.),observation_ids=('second',),attribute_evidence=tuple(
            replace(proof,entity_id='entity_1',occurrence_id='occ_1',observation_ids=('second',))
            for proof in original.attribute_evidence))
    node._final_snapshot=lambda:replace(snapshot,objects=snapshot.objects+(second,))
    node._final_step_query()
    assert replies[-1][0]=='ASK'
    assert replies[-1][2]['resolution'].role=='target'
    assert set(replies[-1][2]['resolution'].candidate_ids)=={'entity_0','entity_1'}
    assert 'verification' not in node.pending
