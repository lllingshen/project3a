"""Bounded task/dialogue ownership, independent of ROS and navigation clients."""
from dataclasses import asdict
from copy import deepcopy
import math
import time
from uuid import uuid4

from .task_spec import refine_task


TERMINAL = {'VERIFIED', 'UNCONFIRMED', 'UNSUPPORTED', 'ERROR', 'CANCELLED'}
ACTIONS = {'QUERY', 'LOOK', 'SEARCH', 'ASK', 'NAVIGATE', 'VERIFY', 'EVIDENCE_WAIT', 'STOPPING'} | TERMINAL


class TaskSession:
    def __init__(self, spec, *, clock=time.monotonic, active_budget=240.,
                 whole_budget=420., answer_budget=60., max_questions=3,
                 max_looks=6, max_queries=12):
        if any(not math.isfinite(x) or x <= 0 for x in
               (active_budget, whole_budget, answer_budget)):
            raise ValueError('task budgets must be finite and positive')
        if any(type(x) is not int or x < 1 for x in (max_questions,max_looks,max_queries)):
            raise ValueError('task action limits must be positive integers')
        self.spec, self.clock = spec, clock
        self.active_budget, self.whole_budget, self.answer_budget = active_budget,whole_budget,answer_budget
        self.max_questions,self.max_looks,self.max_queries = max_questions,max_looks,max_queries
        self.started = clock()
        self.state = 'QUERY'
        self.question = None
        self.questions = self.looks = self.queries = 0
        self.human_wait = 0.
        self.wait_started = None
        self.pending_terminal = None
        self.seen_answers = set()

    @property
    def busy(self):
        return self.state not in TERMINAL

    def timing(self):
        now=self.clock()
        human=self.human_wait+(now-self.wait_started if self.wait_started is not None else 0.)
        return dict(elapsed_wall_sec=now-self.started,human_wait_sec=human,
                    active_sec=now-self.started-human)

    def budget_reason(self):
        t=self.timing()
        if t['elapsed_wall_sec'] >= self.whole_budget:
            return 'whole session wall budget exhausted'
        if t['active_sec'] >= self.active_budget:
            return 'active autonomy budget exhausted'
        if self.question and self.clock() >= self.question['deadline_wall']:
            return 'clarification answer deadline expired'
        return None

    def owns(self, item):
        return (self.busy and isinstance(item,dict)
                and item.get('task_id') == self.spec.task_id
                and type(item.get('task_revision')) is int
                and item['task_revision'] == self.spec.task_revision)

    def begin_query(self):
        if not self.busy or self.state == 'STOPPING' or self.budget_reason() or self.queries >= self.max_queries:
            return False
        self.queries+=1
        self.state='QUERY'
        return True

    def begin_look(self):
        if not self.busy or self.state == 'STOPPING' or self.budget_reason() or self.looks >= self.max_looks:
            return False
        self.looks+=1
        self.state='LOOK'
        return True

    def ask(self, *, role, candidates, reason, snapshot_version):
        if role not in ('target','reference') or len(candidates)<2:
            raise ValueError('clarification must distinguish at least two plausible candidates')
        if not self.busy or self.state in ('ASK','STOPPING') or self.questions >= self.max_questions or self.budget_reason():
            return None
        ids=[c['candidate_id'] for c in candidates]
        if len(set(ids))!=len(ids) or not all(isinstance(x,str) and x for x in ids):
            raise ValueError('invalid clarification candidate IDs')
        self.questions+=1
        self.wait_started=self.clock()
        self.state='ASK'
        self.question=dict(task_id=self.spec.task_id,task_revision=self.spec.task_revision,
            question_id=uuid4().hex,role=role,candidates=deepcopy(candidates),reason=reason,
            snapshot_version=snapshot_version,deadline_wall=self.clock()+self.answer_budget)
        return deepcopy(self.question)

    def answer(self, item):
        if not self.owns(item) or self.state!='ASK' or not self.question:
            raise ValueError('wrong or inactive task/revision')
        q=self.question
        if item.get('question_id')!=q['question_id'] or q['question_id'] in self.seen_answers:
            raise ValueError('wrong or duplicate question')
        if self.budget_reason():
            raise ValueError('expired answer or task budget')
        candidate=item.get('candidate_id')
        if candidate not in [c['candidate_id'] for c in q['candidates']]:
            raise ValueError('answer does not identify a displayed candidate')
        self.spec=refine_task(self.spec,role=q['role'],candidate_id=candidate)
        self.seen_answers.add(q['question_id'])
        self.human_wait+=self.clock()-self.wait_started
        self.wait_started=None
        self.question=None
        self.state='QUERY'
        return self.spec

    def request_stop(self, terminal, reason):
        if terminal not in TERMINAL:
            raise ValueError('unknown terminal outcome')
        if not self.busy or self.state == 'STOPPING':
            return False
        if self.wait_started is not None:
            self.human_wait+=self.clock()-self.wait_started
            self.wait_started=None
        self.question=None
        self.pending_terminal=(terminal,reason)
        self.state='STOPPING'
        return True

    def confirm_idle(self):
        if self.state!='STOPPING' or not self.pending_terminal:
            raise ValueError('no stopped terminal is pending')
        self.state,reason=self.pending_terminal
        self.pending_terminal=None
        return dict(state=self.state,reason=reason,task_id=self.spec.task_id,
                    task_revision=self.spec.task_revision,**self.timing())

    def snapshot(self):
        return dict(task=asdict(self.spec),state=self.state,question=deepcopy(self.question),
                    questions=self.questions,looks=self.looks,queries=self.queries,**self.timing())
