"""Bounded motion evidence for bounded pure-translation motion evidence.

This is never used by zero-motion association. Reciprocal surface matches
propose a displacement; old/new exposure free-space checks and independent
views must still establish physical motion. No representative or GT offset is
an input. Rotations, planar surfaces and competing translations stay unknown.
"""
import math
import numpy as np


def coherent_support_displacement(old,new,*,uncertainty_m=.04,max_motion_m=.6):
    a=np.asarray(old,dtype=float);b=np.asarray(new,dtype=float)
    if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=3 or b.shape[1]!=3
            or not 12<=len(a)<=64 or not 12<=len(b)<=64
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        return dict(state='INSUFFICIENT_EVIDENCE',reason='invalid or insufficient support')
    delta=(b[None,:,:]-a[:,None,:]).reshape(-1,3)
    lengths=np.linalg.norm(delta[:,:2],axis=1)
    delta=delta[(lengths>.12)&(lengths<=max_motion_m)&(abs(delta[:,2])<=uncertainty_m)]
    if not len(delta):return dict(state='INSUFFICIENT_EVIDENCE',reason='no bounded displacement hypothesis')
    bins=np.round(delta/uncertainty_m).astype(int)
    cells,counts=np.unique(bins,axis=0,return_counts=True)
    ranked=[];diagnostics=[]
    required=max(12,math.ceil(.35*min(len(a),len(b))))
    # Bound calculation cost independently of the number of image pixels.
    for k in np.argsort(-counts,kind='stable')[:64]:
        shift=np.median(delta[np.all(bins==cells[k],axis=1)],axis=0)
        distance=np.linalg.norm((a+shift)[:,None,:]-b[None,:,:],axis=2)
        forward=distance.argmin(axis=1);reverse=distance.argmin(axis=0)
        pairs=[(i,int(j)) for i,j in enumerate(forward)
               if reverse[j]==i and distance[i,j]<=1.5*uncertainty_m]
        first=a[[i for i,j in pairs]]
        eigen=np.linalg.eigvalsh(np.cov(first.T)) if len(pairs)>=3 else np.zeros(3)
        residual=float(np.median([distance[i,j] for i,j in pairs])) if pairs else None
        diagnostics.append(dict(displacement=shift.tolist(),inliers=len(pairs),required_inliers=required,
            eigenvalues=eigen.tolist(),distribution_pass=bool(eigen[0]>=.0001 and eigen[1]>=.0025),residual_m=residual))
        if len(pairs)<required or eigen[0]<.0001 or eigen[1]<.0025:continue
        if residual>uncertainty_m:continue
        ranked.append(dict(displacement=shift.tolist(),inliers=len(pairs),residual_m=residual))
    if not ranked:return dict(state='INSUFFICIENT_EVIDENCE',reason='no distributed nonplanar reciprocal consensus',
        required_inliers=required,diagnostics=sorted(diagnostics,key=lambda r:-r['inliers'])[:3])
    ranked.sort(key=lambda r:(-r['inliers'],r['residual_m'],r['displacement']))
    best=ranked[0]
    rivals=[r for r in ranked[1:] if math.dist(r['displacement'],best['displacement'])>3*uncertainty_m]
    if rivals and best['inliers']-max(r['inliers'] for r in rivals)<max(4,math.ceil(.08*min(len(a),len(b)))):
        return dict(state='INSUFFICIENT_EVIDENCE',reason='competing displacement consensus',best=best,rivals=rivals)
    return dict(state='MOTION_SUPPORTED',reason='bounded distributed reciprocal translation consensus',required_inliers=required,
        diagnostics=sorted(diagnostics,key=lambda r:-r['inliers'])[:3],**best)
