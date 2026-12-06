"""Opt-in bounded search using project3a's existing exploration and query paths.

Behavioral inspiration: YiyuchenHu/TurtleBot3-semantic-navigation @184eaacb9bbc
(retain request, explore, requery, stop). No upstream patrol or confirmation
implementation is copied. Confirmation remains the RGB-D memory's responsibility.
"""
import json
import math
import time
from uuid import uuid4


class RetainedSearch:
    def __init__(self, *, clock=time.monotonic, budget_sec=240., max_attempts=6,
                 min_explore_sec=10., session_id=None):
        if (not math.isfinite(budget_sec) or budget_sec <= 0
                or not math.isfinite(min_explore_sec) or min_explore_sec <= 0
                or type(max_attempts) is not int or max_attempts < 1):
            raise ValueError('search requires finite positive budgets')
        self.clock, self.budget_sec = clock, budget_sec
        self.max_attempts, self.min_explore_sec = max_attempts, min_explore_sec
        self.session_id = session_id or uuid4().hex
        self.number, self.phase, self.command, self.token = 0, 'idle', '', None
        self.started = self.last_miss = 0.
        self.attempts = 0

    @property
    def busy(self):
        return self.phase != 'idle'

    def start(self, command):
        if self.busy:
            raise ValueError('busy; wait for current command')
        self.number += 1
        self.command, self.started, self.attempts = command, self.clock(), 0
        return self._attempt()

    def _attempt(self):
        self.attempts += 1
        self.token = f'{self.session_id}:{self.number}:{self.attempts}'
        self.phase = 'querying'
        return self.token

    def expired(self):
        return self.busy and self.clock()-self.started >= self.budget_sec

    def next_attempt(self):
        if (self.phase != 'searching' or self.expired()
                or self.attempts >= self.max_attempts
                or self.clock()-self.last_miss < self.min_explore_sec):
            return None
        return self._attempt()

    def accept_result(self, token, outcome):
        if self.phase != 'querying' or token != self.token:
            return 'stale'
        if outcome not in ('selected', 'no_target', 'error', 'unsupported'):
            raise ValueError('unknown query outcome')
        if outcome in ('selected', 'no_target') and self.expired():
            self.phase = 'exhausted'
            return self.phase
        if outcome == 'no_target':
            self.phase = ('exhausted' if self.expired() or self.attempts >= self.max_attempts
                          else 'searching')
            self.last_miss = self.clock()
        else:
            self.phase = outcome
        return self.phase

    def finish(self):
        self.phase, self.token = 'idle', None


class RetainedSearchMixin:
    """Coordinator extensions; original behavior is bypassed only when enabled."""

    def _init_retained_search(self):
        from rclpy.clock import Clock, ClockType
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from std_msgs.msg import String
        from tb3_query.msg import SemanticQueryResult
        self._search = None
        if not self.get_parameter('retained_search').value:
            return
        self._search = RetainedSearch(
            budget_sec=self.get_parameter('search_budget_sec').value,
            max_attempts=self.get_parameter('search_max_attempts').value,
            min_explore_sec=self.get_parameter('search_min_explore_sec').value)
        self._search_request_pub = self.create_publisher(String, '/locateanything/retained_query', 10)
        self._accepted_target_pub = self.create_publisher(SemanticQueryResult, '/locateanything/accepted_target', 10)
        self.create_subscription(String, '/locateanything/query_ack', self._search_ack_cb, 10)
        self.create_subscription(String, '/locateanything/retained_goal', self._search_goal_cb, 10)
        self.create_subscription(String, '/locateanything/status', self._search_health_cb, 10)
        self._search_memory = None
        self._search_memory_wall = None
        self._search_retry_context = None
        self.create_subscription(String, '/locateanything/memory', self._search_memory_cb,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._search_stop_reason = None
        self._search_acked = False
        self._search_goal_deadline = None
        self._search_heartbeat = self.create_timer(.1, self._search_tick,
                                                 clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _search_user_command(self, msg):
        from .coordinator_node import Mode
        from geometry_msgs.msg import Twist
        command = msg.data.strip()
        if not command:
            return
        if self._search.busy:
            self._publish_status('busy; wait for the current retained command to finish')
            return
        self._search.start(command)
        self._active_command = command
        self._command_id += 1
        self._selected_target = None
        self._goal_dispatched = False
        self._early_goal = None
        self._command_started_ns = self.get_clock().now().nanoseconds
        self._search_stop_reason = None
        self._search_sensor_wait = None
        self._search_retry_context = None
        if self._resume_timer is not None:
            self._resume_timer.cancel()
            self._resume_timer = None
        if self._sweep_timer is not None:
            self._sweep_timer.cancel()
            self._sweep_timer = None
            self._cmd_vel_pub.publish(Twist())
        self._cancel_nav_goal()
        self._set_mode(Mode.SEMANTIC_QUERYING)
        self._search_begin_handoff()
        self._publish_status('retained request accepted; configured inventory only; '
                             f'budget={self._search.budget_sec}s attempts={self._search.max_attempts}')

    def _search_begin_handoff(self):
        self._set_exploration(False)
        self._command_forwarded = False
        self._handoff_cancel_future = None
        self._handoff_cancel_ack = False
        self._handoff_quiet_since_ns = None
        self._canceling_goal_ids.clear()
        self._search_handoff_wall = time.monotonic()
        self._search_quiet_wall = None
        self._search_acked = False
        self._search_goal_deadline = None

    def _search_send_query(self):
        from std_msgs.msg import String
        self._search_request_pub.publish(String(data=json.dumps({
            'v': 1, 'action': 'query', 'token': self._search.token,
            'command': self._active_command})))
        self._search_last_send = time.monotonic()

    def _search_handoff_tick(self):
        from action_msgs.srv import CancelGoal
        from .coordinator_node import Mode
        if self._handoff_cancel_future is None:
            if self._cancel_all_client.service_is_ready():
                self._handoff_cancel_future = self._cancel_all_client.call_async(CancelGoal.Request())
            return
        if not self._handoff_cancel_ack:
            if not self._handoff_cancel_future.done():
                return
            try:
                response = self._handoff_cancel_future.result()
                if response.return_code != CancelGoal.Response.ERROR_NONE:
                    raise ValueError('Nav2 cancel was not acknowledged')
                self._canceling_goal_ids = {tuple(g.goal_id.uuid) for g in response.goals_canceling}
                self._canceling_goal_ids.difference_update(self._terminal_nav_goals)
                self._handoff_cancel_ack = True
            except Exception as exc:
                self._search_stop('ERROR: cancellation handoff failed: '+str(exc))
                return
        if self._active_nav_goals or self._canceling_goal_ids:
            self._search_quiet_wall = None
            return
        now = time.monotonic()
        if self._search_quiet_wall is None:
            self._search_quiet_wall = now
        if now-self._search_quiet_wall < .3:
            return
        if self._search_stop_reason is not None:
            reason = self._search_stop_reason
            self._search.finish()
            self._search_stop_reason = None
            self._set_mode(Mode.TARGET_FAILED)
            self._publish_status(reason+'; exploration disabled; Nav2 idle confirmed')
            return
        # A reliable publication before discovery is still lost. Wait, then
        # resend the SAME token until the LA acknowledgment arrives.
        if self._search_request_pub.get_subscription_count() < 1:
            return
        self._command_forwarded = True
        self._search_query_started = now
        self._search_send_query()
        self._publish_status(f'retained query attempt={self._search.attempts} token={self._search.token}')

    def _search_ack_cb(self, msg):
        if self._search.busy and msg.data == self._search.token:
            self._search_acked = True

    def _search_health_cb(self, msg):
        if not self._search.busy:
            return
        try:
            event = json.loads(msg.data)
            if not isinstance(event, dict):
                return
            if event.get('state') == 'observation_waiting':
                if getattr(self, '_search_sensor_wait', None) is None:
                    self._search_sensor_wait = (time.monotonic(), event.get('reason'))
            elif event.get('state') in ('observation_ready', 'view_stored', 'observation_capture_stored'):
                self._search_sensor_wait = None
            if (event.get('state') in ('worker_error', 'perception_error', 'memory_reset')
                    or (getattr(self, '_final_enabled', False) and event.get('state') == 'appearance_error')):
                self._search_stop('ERROR: '+event['state']+': '+str(event.get('reason')))
        except (ValueError, TypeError):
            pass

    def _search_memory_cb(self, msg):
        try:
            summary = json.loads(msg.data)
            if (isinstance(summary, dict) and isinstance(summary.get('landmarks'), list)
                    and isinstance(summary.get('views'), list) and type(summary.get('epoch')) is int):
                self._search_memory = summary
                self._search_memory_wall = time.monotonic()
        except (ValueError, TypeError):
            pass

    def _search_evidence_changed(self):
        from tb3_query.retained_protocol import retry_evidence
        context = getattr(self, '_search_retry_context', None)
        memory = getattr(self, '_search_memory', None)
        if context is None or memory is None:
            return False
        if memory['epoch'] != context['epoch']:
            self._search_stop('ERROR: memory epoch changed while waiting for retry evidence')
            return False
        try:
            return retry_evidence(memory, context['category']) != context
        except (KeyError, TypeError, ValueError):
            self._search_stop('ERROR: invalid memory evidence for retained retry')
            return False

    def _search_tick(self):
        from .coordinator_node import Mode
        if not self._search.busy:
            return
        now = time.monotonic()
        if self._search_stop_reason is not None:
            self._search_handoff_tick()
            if self._search.busy and now-self._search_handoff_wall > 15.:
                # Do not accept another task while motion ownership is unknown.
                self._publish_status('ERROR: stop acknowledgment timeout; new commands remain blocked')
                self._search_handoff_wall = now
            return
        sensor_wait = getattr(self, '_search_sensor_wait', None)
        if (self._search.phase == 'searching' and sensor_wait
                and (now-sensor_wait[0] >= 15. or self._search.expired())):
            self._search_stop('ERROR: sensor acquisition unavailable: '+str(sensor_wait[1]))
            return
        if self._search.phase == 'searching':
            last_memory = getattr(self, '_search_memory_wall', None)
            # A healthy unchanged 1 Hz heartbeat is liveness, not new evidence.
            # Query suppression must not hide a dead LA/memory publisher.
            if now-(self._search.last_miss if last_memory is None else last_memory) >= 15.:
                self._search_stop('ERROR: memory evidence heartbeat unavailable during retained search')
                return
        if self._search.phase in ('querying', 'searching') and self._search.expired():
            reason = ('ERROR: memory evidence topic unavailable during retained search'
                      if self._search.phase == 'searching' and getattr(self, '_search_memory', None) is None
                      else 'SEARCH_EXHAUSTED: finite wall-time budget; no target confirmed within coverage')
            self._search_stop(reason)
            return
        if self._mode == Mode.SEMANTIC_QUERYING:
            if not self._command_forwarded:
                if now-self._search_handoff_wall > 30.:
                    self._search_stop('ERROR: query-discovery/Nav2 handoff timeout')
                else:
                    self._search_handoff_tick()
            elif now-self._search_query_started > 105.:
                self._search_stop('ERROR: stationary query response timeout')
            elif not self._search_acked and now-self._search_last_send > 2.:
                self._search_send_query()
        elif self._mode == Mode.SEARCHING:
            if self._search_evidence_changed() and self._search.next_attempt():
                self._set_mode(Mode.SEMANTIC_QUERYING)
                self._search_begin_handoff()
        elif self._mode == Mode.SEMANTIC_NAV and self._search_goal_deadline is not None:
            if now > self._search_goal_deadline:
                self._search_stop('ERROR: safe approach adapter did not return a usable correlated goal')

    def _search_stop(self, reason):
        from std_msgs.msg import String
        from .coordinator_node import Mode
        if self._search_stop_reason is not None:
            return
        self._search_stop_reason = reason
        self._search_request_pub.publish(String(data=json.dumps({
            'v': 1, 'action': 'cancel', 'token': self._search.token})))
        self._cancel_nav_goal()
        self._set_mode(Mode.SEARCH_STOPPING)
        self._search_begin_handoff()
        self._publish_status(reason+'; stopping and waiting for Nav2 idle')

    def _search_result_cb(self, msg):
        from copy import deepcopy
        from tb3_query.retained_protocol import read_metadata
        from .coordinator_node import Mode
        context = read_metadata(msg.status_message)
        if (self._mode != Mode.SEMANTIC_QUERYING or not self._command_forwarded
                or msg.query_text != self._active_command or context is None
                or bool(msg.success) != (context['outcome'] == 'selected')):
            return
        phase = self._search.accept_result(context['token'], context['outcome'])
        if phase == 'stale':
            return
        self._search_acked = True
        if phase == 'selected':
            self._selected_target = deepcopy(msg)
            self._set_mode(Mode.SEMANTIC_NAV)
            self._search_goal_deadline = time.monotonic()+5.
            self._accepted_target_pub.publish(msg)
            self._publish_status(f'target selected: {msg.object_id}; awaiting correlated safe approach')
        elif phase == 'searching':
            if context.get('retry') is None:
                self._search_stop('ERROR: no-target result omitted evaluated retry evidence')
                return
            self._search_retry_context = context['retry']
            self._command_forwarded = False
            self._set_mode(Mode.SEARCHING)
            self._set_exploration(True)
            self._publish_status('no confirmed matching target yet; retained full command; exploring until relevant visual evidence changes')
        else:
            prefix = 'SEARCH_EXHAUSTED' if phase == 'exhausted' else phase.upper()
            reason = ('finite search budget exhausted; no target accepted within budget'
                      if phase == 'exhausted' else str(context.get('reason', '')))
            self._search_stop(prefix+': '+reason)

    def _search_goal_cb(self, msg):
        from geometry_msgs.msg import PoseStamped
        from .coordinator_node import Mode
        if self._mode != Mode.SEMANTIC_NAV or self._goal_dispatched:
            return
        try:
            item = json.loads(msg.data)
            if not isinstance(item, dict):
                return
            if item.get('token') != self._search.token or self._search.phase != 'selected':
                return
            if item.get('outcome') != 'goal':
                self._search_stop('ERROR: safe approach rejected: '+str(item.get('reason')))
                return
            if (item.get('frame') != 'map' or len(item['position']) != 3 or len(item['orientation']) != 4
                    or not all(math.isfinite(v) for v in item['position']+item['orientation'])):
                raise ValueError('invalid correlated goal geometry')
            goal = PoseStamped()
            goal.header.frame_id = item['frame']
            goal.header.stamp.sec, goal.header.stamp.nanosec = item['stamp']
            goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = item['position']
            q = goal.pose.orientation
            q.x, q.y, q.z, q.w = item['orientation']
            self._goal_dispatched = True
            self._search_goal_deadline = None
            self._send_nav2_goal(goal)
        except (ValueError, TypeError, KeyError) as exc:
            self._search_stop('ERROR: malformed adapter goal: '+str(exc))
