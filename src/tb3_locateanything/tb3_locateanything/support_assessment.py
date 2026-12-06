"""Zero-transform geometry tests. No ICP, object names, or simulator truth."""
from dataclasses import dataclass, asdict
import math
import hashlib
import struct
import numpy as np

STATIONARY_SUPPORTED='STATIONARY_SUPPORTED'
MOTION_SUPPORTED='MOTION_SUPPORTED'
INSUFFICIENT_EVIDENCE='INSUFFICIENT_EVIDENCE'

@dataclass(frozen=True)
class SupportAssessment:
    state: str
    reason: str
    reciprocal_inliers: int=0
    old_coverage: float=0.
    new_coverage: float=0.
    median_shift_m: float=0.
    farther: int=0
    nearer: int=0
    unobservable: int=0
    def to_dict(self): return asdict(self)


def classify_projected_support(depth,x,y,z,fx,fy,cx,cy,*,uncertainty_m=.04,tolerance_m=.12):
    if not all(math.isfinite(v) for v in (x,y,z)) or z<=max(.1,uncertainty_m):return 'outside'
    u,v=int(round(fx*x/z+cx)),int(round(fy*y/z+cy))
    # Interval propagation for uncertain X/Z and Y/Z. This is a visibility
    # footprint only: it changes no 3-D correspondence or movement threshold.
    rx=max(1,math.ceil(fx*uncertainty_m*(z+abs(x))/(z*(z-uncertainty_m))))
    ry=max(1,math.ceil(fy*uncertainty_m*(z+abs(y))/(z*(z-uncertainty_m))))
    h,w=depth.shape
    if not rx<=u<w-rx or not ry<=v<h-ry:return 'outside'
    patch=depth[v-ry:v+ry+1,u-rx:u+rx+1]
    usable=patch[np.isfinite(patch)&(patch>.1)&(patch<30.)]
    if len(usable)<(7/9)*patch.size:return 'invalid'
    # A median behind an edge is not proof that every possible projection is
    # clear. Preserve any surface inside the existing depth tolerance.
    if usable.min()>z+tolerance_m:return 'farther' if len(usable)==patch.size else 'invalid'
    if usable.max()<z-tolerance_m:return 'nearer'
    if np.any(abs(usable-z)<=tolerance_m):return 'retained'
    return 'invalid'  # Mixed foreground/background with no resolved support.


def support_visibility(points,depth,intrinsics,odom_to_camera,*,tolerance_m=.12,projection_uncertainty_m=.04):
    """Classify exact exposure rays over the declared projection footprint.

    A possible retained surface at a depth edge vetoes free-space evidence;
    actual target agreement still requires reciprocal 3-D support matches.
    """
    depth=np.asarray(depth);matrix=np.asarray(odom_to_camera)
    return [classify_projected_support(depth,*(matrix@np.array([*point,1.]))[:3],*intrinsics,
                uncertainty_m=projection_uncertainty_m,tolerance_m=tolerance_m) for point in points]


def support_point_key(point):
    return hashlib.sha256(struct.pack('!3d',*point)).hexdigest()[:24]


def assess_support(old,new,visibility=None,*,uncertainty_m=.04,new_visibility=None):
    old=np.asarray(old,dtype=float); new=np.asarray(new,dtype=float)
    if min(len(old),len(new))<12:
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'fewer than twelve support samples')
    if old.ndim!=2 or new.ndim!=2 or old.shape[1]!=3 or new.shape[1]!=3:
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'invalid support dimensions')
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'nonfinite support')
    labels=list(visibility) if visibility is not None else ['invalid']*len(old)
    if len(labels)!=len(old):
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'visibility provenance does not match old support')
    farther=labels.count('farther'); nearer=labels.count('nearer')
    unknown=sum(s in ('outside','invalid') for s in labels)
    visible=[i for i,s in enumerate(labels) if s=='retained']
    common=dict(farther=farther,nearer=nearer,unobservable=unknown)
    if farther>=max(3,.15*(len(old)-nearer-unknown)):
        cleared=old[[i for i,s in enumerate(labels) if s=='farther']]
        if np.linalg.eigvalsh(np.cov(cleared.T))[1]>=.0025:
            return SupportAssessment(MOTION_SUPPORTED,'reliable depth clears distributed old occupied support',**common)
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'cleared rays are spatially concentrated',**common)
    if len(visible)<12:
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'too little mutually observable support',**common)
    # Require overlap only where both exposures could see the surface. New
    # surfaces hidden behind the old front face are not failed correspondences.
    reverse=list(new_visibility) if new_visibility is not None else ['invalid']*len(new)
    if len(reverse)!=len(new):return SupportAssessment(INSUFFICIENT_EVIDENCE,'reverse visibility provenance mismatch',**common)
    newly_occupied=[i for i,s in enumerate(reverse) if s=='farther']
    if len(newly_occupied)>=max(3,.15*sum(s in ('farther','retained') for s in reverse)):
        if len(newly_occupied)>=3 and np.linalg.eigvalsh(np.cov(new[newly_occupied].T))[1]>=.0025:
            return SupportAssessment(MOTION_SUPPORTED,'old exposure clears distributed new occupied support',**common)
    reverse_visible=[i for i,s in enumerate(reverse) if s=='retained']
    if len(reverse_visible)<12:return SupportAssessment(INSUFFICIENT_EVIDENCE,'too little reverse mutually observable support',**common)
    a=old[visible]; b=new[reverse_visible]
    distances=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    closest_new=distances.argmin(axis=1); closest_old=distances.argmin(axis=0)
    tolerance=min(.10,max(.04,2.5*uncertainty_m))
    pairs=[(i,int(j)) for i,j in enumerate(closest_new)
           if closest_old[j]==i and distances[i,j]<=tolerance]
    old_coverage=float(np.mean(distances.min(axis=1)<=3*uncertainty_m))
    new_coverage=float(np.mean(distances.min(axis=0)<=3*uncertainty_m))
    common.update(reciprocal_inliers=len(pairs),old_coverage=old_coverage,new_coverage=new_coverage)
    if len(pairs)<12 or old_coverage<.35 or new_coverage<.65:
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'insufficient reciprocal visible overlap',**common)
    first=np.array([a[i] for i,j in pairs]); second=np.array([b[j] for i,j in pairs])
    shift=float(np.linalg.norm(np.median(second-first,axis=0)[:2]));common['median_shift_m']=shift
    eigen=np.linalg.eigvalsh(np.cov(first.T))
    if eigen[0]<.0001 or eigen[1]<.0025:
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'planar/repetitive or spatially concentrated inliers',**common)
    if shift>min(.04,uncertainty_m):
        return SupportAssessment(INSUFFICIENT_EVIDENCE,'correspondence shift exceeds zero-motion uncertainty',**common)
    return SupportAssessment(STATIONARY_SUPPORTED,'distributed reciprocal visible surfaces agree without registration',**common)
