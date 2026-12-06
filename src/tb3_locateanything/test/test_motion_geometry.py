"""Source/contract tests; the saved failure is development evidence, not held out."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from tb3_locateanything.motion_geometry import coherent_support_displacement
from tb3_locateanything.temporal_memory import TemporalMemory


def cloud(seed=291,n=64):
    return np.random.default_rng(seed).uniform([-.5,-.5,.1],[.5,.5,1.2],(n,3))

@pytest.mark.parametrize('delta',[(-.25,0,0),(.18,.18,0),(0,-.4,0)])
@pytest.mark.parametrize('count',[40,64])
def test_nonplanar_full_partial_displacement_is_surface_based(delta,count):
    before=cloud();after=before[:count]+delta
    result=coherent_support_displacement(before,after)
    assert result['state']=='MOTION_SUPPORTED'
    assert np.allclose(result['displacement'],delta,atol=.04)

@pytest.mark.parametrize('case',['static','different','planar','too_far'])
def test_no_motion_or_insufficient_geometry_remains_unknown(case):
    before=cloud();after=before.copy()
    if case=='different':after=cloud(355)
    elif case=='planar':before[:,2]=after[:,2]=.5;after[:,:2]+=.25
    elif case=='too_far':after[:,0]+=2
    assert coherent_support_displacement(before,after)['state']=='INSUFFICIENT_EVIDENCE'


def test_repeated_shape_with_two_equal_displacements_is_unknown():
    half=cloud(n=32)*.3
    before=np.concatenate((half,half+[.4,0,0]));after=half+[.25,0,0]
    assert coherent_support_displacement(before,after)['state']=='INSUFFICIENT_EVIDENCE'


def restored():
    path=Path(__file__).parent/'fixtures/small_move_surface_regression.json'
    return TemporalMemory.restore(json.loads(path.read_text())['snapshot'],compatible_epoch=0)


def test_legacy_fused_only_record_cannot_replace_source_bound_motion_evidence():
    memory=restored();before=copy.deepcopy(memory.current('entity_1'))
    admissions=memory.finalize_view('reconsider_existing_sensor_evidence')
    # This older fixture contains pooled visibility, not visibility bound to a
    # preselected original support exposure. It is deliberately insufficient.
    assert not any(a.action=='relocated' for a in admissions)
    prior=memory.occurrences[before['occurrence_id']]
    assert list(prior.position)==before['position']
    assert memory.current('entity_1')['occurrence_id']==before['occurrence_id']


def test_same_sensor_record_without_free_space_cannot_accept_relocation():
    memory=restored()
    # Keep matching descriptors and source support, remove only the required
    # two-sided free-space proof. A shape match alone cannot assert movement.
    for obs in memory.observations.values():
        for key in ('support_visibility','new_support_visibility_in_old'):
            for occurrence,states in obs.provenance.get(key,{}).items():
                obs.provenance[key][occurrence]=['nearer']*len(states)
    out=memory.finalize_view('occlusion_control')
    assert not any(a.action=='relocated' for a in out)
    assert memory.current('entity_1')['occurrence_id']=='occurrence_1'
