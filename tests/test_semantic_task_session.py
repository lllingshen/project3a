"""Pure wall-clock/state ownership tests; no Nav2 idle claim."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/tb3_query'))
from tb3_query.task_spec import parse_task
from tb3_query.task_session import TaskSession

class Clock:
    now=0.
    def __call__(self): return self.now

def session(**kwargs):
    clock=Clock()
    return TaskSession(parse_task('go to white chair near green table',task_id='test'),clock=clock,**kwargs),clock

def ask(s):
    return s.ask(role='target',candidates=[dict(candidate_id='c0'),dict(candidate_id='c1')],reason='two',snapshot_version='sig')

def answer(q,candidate='c0'):
    return dict(task_id=q['task_id'],task_revision=q['task_revision'],question_id=q['question_id'],candidate_id=candidate)

@pytest.mark.parametrize('state',['STOPPING','CANCELLED','UNCONFIRMED','ERROR','VERIFIED','UNSUPPORTED'])
def test_stopped_or_terminal_task_cannot_restart(state):
    s,_=session();s.state=state
    assert not s.begin_query() and not s.begin_look() and ask(s) is None

@pytest.mark.parametrize('budget,advance',[('whole_budget',2.),('answer_budget',2.)])
def test_late_answers_cannot_refine_task_after_deadline(budget,advance):
    s,c= session(**{budget:1.})
    q=ask(s);c.now=advance
    with pytest.raises(ValueError,match='expired'):s.answer(answer(q))
    assert s.spec.task_revision==0


def test_expired_active_budget_does_not_open_a_new_question():
    s,c=session(active_budget=1.)
    c.now=1.
    assert ask(s) is None and s.question is None


def test_human_time_excluded_from_active_but_included_in_whole():
    s,c=session(active_budget=10.,whole_budget=100.,answer_budget=60.)
    c.now=5.;q=ask(s);c.now=25.
    assert s.timing()==dict(elapsed_wall_sec=25.,human_wait_sec=20.,active_sec=5.)
    refined=s.answer(answer(q))
    assert refined.task_revision==1 and refined.target.object_id=='c0'
    assert refined.target.attributes==(('color','white'),) and refined.reference.attributes==(('color','green'),)
    assert s.timing()['active_sec']==5.
    with pytest.raises(ValueError):s.answer(answer(q))


def test_question_payload_cannot_be_mutated_into_a_different_candidate():
    s,_=session();q=ask(s);q['candidates'][0]['candidate_id']='injected'
    with pytest.raises(ValueError,match='displayed'):s.answer(answer(q,'injected'))
    snapshot=s.snapshot();snapshot['question']['candidates'].clear()
    assert len(s.question['candidates'])==2


def test_new_ask_does_not_replace_live_question_and_stop_is_idempotent():
    s,_=session();q=ask(s)
    assert ask(s) is None and s.question['question_id']==q['question_id']
    assert s.request_stop('CANCELLED','operator')
    assert not s.request_stop('VERIFIED','late callback')
    assert s.busy and s.state=='STOPPING'
    final=s.confirm_idle()
    assert final['state']=='CANCELLED' and not s.busy
