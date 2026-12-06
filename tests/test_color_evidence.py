import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]/'src/tb3_locateanything'))
import numpy as np
import pytest
from tb3_locateanything.color_evidence import measure_color, constraint_state, aggregate_color


def observed(bgr=(0,0,0), depth_valid=True):
    image=np.full((100,100,3),255,np.uint8)
    image[20:80,20:80]=bgr
    depth=np.full((100,100),4.,np.float32)
    depth[20:80,20:80]=2. if depth_valid else np.nan
    g={'localization_source':'aligned_depth','depth_m':2.,
       'surface_group':{'pixels':[[40,40],[60,60]]}}
    return measure_color(image,depth,[15,15,85,85],g,
                         observation_id='view1:chair0',stamp_ns=123,epoch=0)


@pytest.mark.parametrize('bgr,color', [((10,10,10),'black'),((230,230,230),'white'),
    ((180,30,150),'purple'),((40,190,40),'green'),((200,40,30),'blue')])
def test_surface_palette_and_veto(bgr,color):
    r=observed(bgr)
    assert r['color']==color
    assert constraint_state(r,color)=='SUPPORTED'
    assert constraint_state(r,'white' if color!='white' else 'black')=='CONTRADICTED'


def test_invalid_depth_and_request_echo_cannot_supply_color():
    assert observed(depth_valid=False)['state']=='UNKNOWN'
    assert constraint_state({'source_kind':'request_history','state':'SUPPORTED','color':'white'},'white')=='UNKNOWN'


def test_gray_is_unknown_and_conflicting_views_abstain():
    assert observed((110,110,110))['state']=='UNKNOWN'
    assert aggregate_color([observed(),observed((230,230,230))])['state']=='UNKNOWN'


def test_white_background_is_rejected_by_depth_surface():
    assert observed()['color']=='black'
    assert observed()['fractions']['white']==0.


@pytest.mark.parametrize('bgr,color', [((0,0,210),'red'),((0,210,210),'yellow'),
    ((120,120,120),'white'),((8,61,8),'green')])
def test_remaining_palette_and_development_shadow_range(bgr,color):
    assert observed(bgr)['color']==color


def test_substantial_colored_tabletop_with_neutral_legs_is_measured():
    image=np.full((100,100,3),90,np.uint8)
    image[20:45,20:80]=(8,61,8)
    depth=np.full((100,100),4.,np.float32);depth[20:80,20:80]=2.
    geometry={'localization_source':'aligned_depth','depth_m':2.,'surface_group':{'pixels':[[40,40],[60,60]]}}
    r=measure_color(image,depth,[15,15,85,85],geometry,observation_id='table',stamp_ns=1,epoch=0)
    assert r['color']=='green' and r['reason']=='substantial connected colored surface'
    assert r['largest_color_component_fraction']>=.18


def test_small_colored_patch_and_mixed_hues_abstain():
    image=np.full((100,100,3),90,np.uint8)
    depth=np.full((100,100),4.,np.float32);depth[20:80,20:80]=2.
    geometry={'localization_source':'aligned_depth','depth_m':2.,'surface_group':{'pixels':[[40,40],[60,60]]}}
    image[20:28,20:80]=(0,180,0)
    r=measure_color(image,depth,[15,15,85,85],geometry,observation_id='patch',stamp_ns=1,epoch=0)
    assert r['state']=='UNKNOWN'
    image[20:50,20:80]=(0,180,0);image[50:80,20:80]=(180,0,0)
    r=measure_color(image,depth,[15,15,85,85],geometry,observation_id='mixed',stamp_ns=1,epoch=0)
    assert r['state']=='UNKNOWN'


def test_colored_background_cannot_make_an_achromatic_foreground_green():
    image=np.full((100,100,3),(0,200,0),np.uint8);image[20:80,20:80]=120
    depth=np.full((100,100),4.,np.float32);depth[20:80,20:80]=2.
    geometry={'localization_source':'aligned_depth','depth_m':2.,'surface_group':{'pixels':[[40,40],[60,60]]}}
    r=measure_color(image,depth,[5,5,95,95],geometry,observation_id='background',stamp_ns=1,epoch=0)
    assert r['color']=='white' and r['fractions']['green']==0


def test_bright_foreground_with_small_red_patch_remains_white():
    image=np.full((100,100,3),120,np.uint8);image[20:30,20:80]=(0,0,210)
    depth=np.full((100,100),4.,np.float32);depth[20:80,20:80]=2.
    geometry={'localization_source':'aligned_depth','depth_m':2.,'surface_group':{'pixels':[[40,40],[60,60]]}}
    r=measure_color(image,depth,[15,15,85,85],geometry,observation_id='patch',stamp_ns=1,epoch=0)
    assert r['color']=='white'
