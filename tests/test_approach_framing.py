"""Synthetic calibrated geometry and real safe-selector boundary, no runtime claims."""
import math
import numpy as np
import pytest
from tb3_nav_adapter.approach_framing import framing_filter
from tb3_nav_adapter.safe_approach import CostGrid,select_safe_approach


def payload():
    # Optical z forward, x right, y down; camera 20 cm above base ground.
    return dict(camera_in_base=[[0,0,1,0],[-1,0,0,0],[0,-1,0,.2],[0,0,0,1]],
        support_map=[[x,y,z] for x in (-.2,.2) for y in (-.6,0,.6) for z in (0.,.8)],
        calibration=[640,480,500,500,320,240],xy_tolerance_m=.25,yaw_tolerance_rad=.25,
        support_uncertainty_m=.04)


def test_close_table_rejected_but_calibrated_farther_facing_view_fits():
    fits=framing_filter(payload())
    assert not fits(-.5,0,0) and fits(-3.,0,0)
    assert not fits(-3.,0,math.pi)


def test_reachable_parking_uses_framing_without_clearing_unknown_or_obstacles():
    g=CostGrid(80,80,.1,-4,-4,0,[0]*6400)
    fits=framing_filter(payload())
    result=select_safe_approach(g,(0,0),(-3.5,0),.5,.3,4,60,pose_filter=fits)
    assert fits(result.x,result.y,result.yaw) and result.target_distance>1
    g.data[g.cell(result.x,result.y)]=-1
    other=select_safe_approach(g,(0,0),(-3.5,0),.5,.3,4,60,pose_filter=fits)
    assert g.data[g.cell(other.x,other.y)]==0


@pytest.mark.parametrize('field,value',[('support_map',[[1,2,3]]),('xy_tolerance_m',2),('yaw_tolerance_rad',2)])
def test_malformed_framing_fails_closed(field,value):
    item=payload();item[field]=value
    with pytest.raises(ValueError):framing_filter(item)
