"""Calibrated 3-D support framing for final-project approach candidates."""
import math
import numpy as np


def framing_filter(payload):
    camera=np.asarray(payload['camera_in_base'],dtype=float)
    support=np.asarray(payload['support_map'],dtype=float)
    width,height,fx,fy,cx,cy=payload['calibration']
    if (camera.shape!=(4,4) or support.ndim!=2 or support.shape[1]!=3 or not 12<=len(support)<=64
            or not np.isfinite(camera).all() or not np.isfinite(support).all()
            or min(width,height,fx,fy)<=0 or not np.allclose(camera[:3,:3].T@camera[:3,:3],np.eye(3),atol=.01)):
        raise ValueError('invalid measured final approach framing')
    camera_inverse=np.linalg.inv(camera)
    # Nav2 arrival tolerance and measured-support uncertainty are explicit;
    # they are margins, never a relaxation of the detector's clipping guard.
    error=float(payload['xy_tolerance_m'])+float(payload['support_uncertainty_m'])
    yaw_error=float(payload['yaw_tolerance_rad'])
    if not 0<=error<=.5 or not 0<=yaw_error<=.5:
        raise ValueError('invalid final approach uncertainty')
    xyz=np.c_[support,np.ones(len(support))]
    def fits(x,y,yaw):
        c,s=math.cos(yaw),math.sin(yaw)
        inverse=np.array([[c,s,0,-c*x-s*y],[-s,c,0,s*x-c*y],[0,0,1,0],[0,0,0,1]])
        optical=(camera_inverse@inverse@xyz.T).T
        z=optical[:,2]
        if np.any(z<=error+.1):return False
        horizontal=np.arctan2(optical[:,0],z)
        vertical=np.arctan2(optical[:,1],z)
        margin=yaw_error+np.arcsin(np.minimum(1.,error/z))
        vertical_margin=np.arcsin(np.minimum(1.,error/z))
        return bool(np.all(horizontal-margin>math.atan((2-cx)/fx)) and
            np.all(horizontal+margin<math.atan((width-2-cx)/fx)) and
            np.all(vertical-vertical_margin>math.atan((2-cy)/fy)) and
            np.all(vertical+vertical_margin<math.atan((height-2-cy)/fy)))
    return fits
