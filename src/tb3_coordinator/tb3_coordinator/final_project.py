"""Task-correlated bounded dialogue and verified navigation, opt-in only.

Uses the coordinator's existing Nav2 client and cancellation/status channel.
No second motion owner is introduced. STOPPING is not a terminal state.
"""
from copy import deepcopy
from dataclasses import asdict,replace
import json
import math
import time
from uuid import uuid4

from std_msgs.msg import String
from tb3_query.task_spec import parse_task, TaskSpec, ObjectSpec, UnsupportedTask
from tb3_query.task_session import TaskSession
from tb3_query.evidence_availability import EvidenceUnavailable, TransformAvailability
from tb3_query.evidence_contract import task_evidence_signature, validate_certificate,ConstraintEvidence,evidence_state,SUPPORTED,project_xy,project_xyz
from tb3_query.semantic_codec import snapshot_from_dict, certificate_from_dict
from tb3_query.relation_resolver import resolve_task


class FinalProjectMixin:
    def _init_retained_search(self):
        super()._init_retained_search()
        self._final_enabled=bool(self.get_parameter('final_project').value)
        if not self._final_enabled:
            return
        if self._search is None:
            raise ValueError('final_project requires retained_search')
        from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._task=None
        self._final_certificate=None
        self._final_outstanding=set()
        self._final_seen_requests=set()
        self._final_after_idle=None
        self._final_query_signature=None
        self._final_resolution=None
        self._final_context_started=0
        self._final_verify_entity=None
        self._final_verify_looks=0
        self._task_events=self.create_publisher(String,'/semantic_tasks/events',qos)
        self._semantic_context=self.create_publisher(String,'/semantic_task/search_context',qos)
        self.create_subscription(String,'/semantic_tasks/control',self._final_control,10)
        from nav_msgs.msg import OccupancyGrid
        self._final_costmap=None
        self.create_subscription(OccupancyGrid,'/global_costmap/costmap',self._final_costmap_cb,qos)

    def _final_event(self,event,**fields):
        item=dict(event=event,**fields)
        if self._task:
            item.update(task_id=self._task.spec.task_id,task_revision=self._task.spec.task_revision,
                        state=self._task.state,timing=self._task.timing())
        self._task_events.publish(String(data=json.dumps(item,allow_nan=False)))
        self.get_logger().info('semantic_task '+json.dumps(item,allow_nan=False))

    def _final_control(self,msg):
        try:
            item=json.loads(msg.data)
            if not isinstance(item,dict):
                raise ValueError('control must be a JSON object')
            action=item.get('action')
            if action=='request':
                tid=item.get('task_id')
                if not isinstance(tid,str) or not 1<=len(tid)<=80 or not all(c.isalnum() or c in '_-' for c in tid):
                    raise ValueError('task_id must be 1-80 safe characters')
                if tid in self._final_seen_requests:
                    self._final_event('request_already_seen',received_task_id=tid)
                    return
                if item.get('task_revision')!=0 or not isinstance(item.get('text'),str):
                    raise ValueError('new request requires revision 0 and text')
                if self._task and self._task.busy:
                    self._final_event('busy',rejected_task_id=tid)
                    return
                self._final_start(item['text'],tid)
            elif action=='cancel':
                if not self._task or not self._task.owns(item):
                    raise ValueError('cancel does not own current task/revision')
                self._final_stop('CANCELLED','operator cancelled active task')
            elif action=='answer':
                if not self._task or not self._task.owns(item):
                    raise ValueError('answer does not own current task/revision')
                snapshot=self._final_snapshot_current()
                if self._task.question and not self._final_question_valid(snapshot):
                    self._final_requery('question evidence changed; old answer rejected')
                    return
                self._task.answer(item)
                # A clarified target/reference can change the selected entity
                # or its approach. Evaluate the refined task from selection,
                # rather than carrying the previous arrival identity forward.
                self._final_verify_entity=None
                self._final_verify_looks=0
                self._final_event('answer_accepted',refined_task=asdict(self._task.spec))
                self._final_requery('answer binds one displayed identity while preserving constraints')
            else:
                raise ValueError('control action must be request, answer or cancel')
        except EvidenceUnavailable as exc:
            self._final_evidence_unavailable(exc)
        except (ValueError,TypeError,KeyError) as exc:
            self._final_event('control_rejected',reason=str(exc))

    def _search_user_command(self,msg):
        if not getattr(self,'_final_enabled',False):
            return super()._search_user_command(msg)
        if self._task and self._task.busy:
            self._final_event('busy',reason='ordinary commands do not answer or cancel an active task')
            return
        self._final_start(msg.data.strip(),uuid4().hex)

    def _final_start(self,text,tid):
        if not text:
            return
        error=None
        try:
            spec=parse_task(text,task_id=tid,categories=self.get_parameter('memory_classes').value)
        except UnsupportedTask as exc:
            error=str(exc)
            spec=TaskSpec(tid,0,text,ObjectSpec(object_id='unsupported'))
        self._task=TaskSession(spec,
            active_budget=float(self.get_parameter('search_budget_sec').value),
            whole_budget=float(self.get_parameter('task_wall_budget_sec').value),
            answer_budget=float(self.get_parameter('task_answer_budget_sec').value),
            max_questions=int(self.get_parameter('task_max_questions').value),
            max_looks=int(self.get_parameter('task_max_looks').value),
            max_queries=int(self.get_parameter('search_max_attempts').value))
        self._final_seen_requests.add(tid)
        self._final_wait_episodes=0
        self._final_wait_deadline=None
        self._final_arrival=None
        self._final_decision_snapshot=None
        self._final_task_epoch=None
        self._final_certificate=None
        self._final_verify_entity=None
        self._final_verify_looks=0
        self._final_resolution=None
        self._task.begin_query()
        super()._search_user_command(String(data=text))
        self._final_after_idle='QUERY'
        self._final_event('accepted',task=asdict(spec))
        if error:
            self._final_stop('UNSUPPORTED',error)

    def _final_snapshot_current(self):
        if self._search_memory is None or 'semantic_snapshot' not in self._search_memory:
            unavailable=(self._search_memory or {}).get('semantic_snapshot_unavailable')
            if unavailable:
                raise EvidenceUnavailable(TransformAvailability(**unavailable))
            reason=(self._search_memory or {}).get('semantic_snapshot_error','typed semantic memory is unavailable')
            raise ValueError(reason)
        snapshot=snapshot_from_dict(self._search_memory['semantic_snapshot'])
        if getattr(self,'_task',None) is not None:
            epoch=getattr(self,'_final_task_epoch',None)
            if epoch is not None and epoch!=snapshot.map_epoch:
                raise EvidenceUnavailable(TransformAvailability('EPOCH_RESET','map',snapshot.odom_frame,
                    0,0,snapshot.stamp_ns,snapshot.map_epoch,'semantic map epoch changed during active task'))
            self._final_task_epoch=snapshot.map_epoch
        return snapshot

    def _search_send_query(self):
        if not getattr(self,'_final_enabled',False):
            return super()._search_send_query()
        item=dict(v=1,action='query',token=self._search.token,command=self._active_command,
                  task=asdict(self._task.spec),verify_entity_id=self._final_verify_entity)
        self._search_request_pub.publish(String(data=json.dumps(item)))
        self._search_last_send=time.monotonic()

    def _final_clear_question(self):
        if self._task.wait_started is not None:
            self._task.human_wait+=time.monotonic()-self._task.wait_started
            self._task.wait_started=None
        self._task.question=None

    def _final_pause(self,after_idle):
        from .coordinator_node import Mode
        self._final_after_idle=after_idle
        self._search_request_pub.publish(String(data=json.dumps(dict(v=1,action='cancel',token=self._search.token))))
        self._cancel_nav_goal()
        self._set_mode(Mode.SEARCH_STOPPING)
        self._search_begin_handoff()
        self._final_publish_context(False)

    def _final_stop(self,outcome,reason):
        if not self._task or not self._task.busy or self._task.state=='STOPPING':
            return
        self._task.request_stop(outcome,reason)
        self._final_event('stopping',pending_outcome=outcome,reason=reason)
        self._final_pause('TERMINAL')

    def _search_stop(self,reason):
        if not getattr(self,'_final_enabled',False):
            return super()._search_stop(reason)
        self._final_stop('ERROR' if reason.startswith('ERROR') else 'UNCONFIRMED',reason)

    def _final_requery(self,reason):
        self._final_clear_question()
        self._final_certificate=None
        if not self._task.begin_query():
            self._final_stop('UNCONFIRMED','finite query/active/wall budget exhausted')
            return
        if self._final_verify_entity:
            self._task.state='VERIFY'
        self._goal_dispatched=False
        self._final_event('reevaluate',reason=reason)
        self._final_pause('QUERY')
        self._search._attempt()  # Cancel old ownership before issuing a new token.

    def _final_policy(self,name,default):
        try:
            return self.get_parameter(name).value
        except (KeyError,AttributeError):
            return default

    def _final_evidence_unavailable(self,exc):
        if not self._task or not self._task.busy or self._task.state=='STOPPING':
            return
        evidence=exc.evidence
        if not evidence.recoverable:
            self._final_event('evidence_fault',evidence=evidence.to_dict())
            self._final_stop('ERROR',str(exc))
            return
        if self._task.state=='EVIDENCE_WAIT':
            if evidence.map_epoch!=self._final_wait_epoch:
                self._final_stop('ERROR','map epoch changed during evidence wait')
            return  # Do not extend the monotonic deadline.
        episodes=getattr(self,'_final_wait_episodes',0)
        if episodes>=int(self._final_policy('evidence_wait_episodes',2)):
            self._final_stop('ERROR','transient evidence recovery episode budget exhausted')
            return
        self._final_clear_question()
        self._final_certificate=None
        self._final_wait_episodes=episodes+1
        self._final_wait_epoch=evidence.map_epoch
        self._final_wait_evidence=evidence
        self._final_wait_deadline=time.monotonic()+float(self._final_policy('evidence_wait_sec',3.))
        self._task.state='EVIDENCE_WAIT'
        self._final_pause('EVIDENCE_WAIT')
        self._search._attempt()  # Old worker results cannot own the recovered task.
        self._final_event('evidence_wait',episode=self._final_wait_episodes,
            deadline_wall=self._final_wait_deadline,evidence=evidence.to_dict())

    def _final_revalidate(self,snapshot):
        cert=self._final_certificate
        valid,reason=validate_certificate(cert,self._task.spec,snapshot)
        if valid:
            return True,reason
        if cert is None or cert.map_epoch!=snapshot.map_epoch:
            return False,reason
        prior=getattr(self,'_final_decision_snapshot',None)
        live=resolve_task(self._task.spec,snapshot,
                         near_distance_m=self.get_parameter('semantic_near_distance_m').value)
        renewed=live.certificate
        if (prior is None or live.action!='NAVIGATE' or renewed is None
                or renewed.entity_id!=cert.entity_id or renewed.occurrence_id!=cert.occurrence_id
                or renewed.reference_ids!=cert.reference_ids
                or renewed.historical_occurrence_ids!=cert.historical_occurrence_ids):
            return False,reason
        reprojected=renewed.position!=cert.position
        if reprojected and not self._final_same_odom(cert.position,renewed.position,prior,snapshot):
            return False,'measured object geometry changed in odometry'
        updated_framing=self._final_reprojected_goal_safe(prior,snapshot) if reprojected else None
        if reprojected and not updated_framing:
            return False,'current dispatched approach cannot be revalidated after map correction'
        # An unchanged support representative preserves the actual safe approach.
        # A changed reference position/episode is decisive, even if it currently
        # happens to rank the same winner. Replan instead of using a pose epsilon.
        for eid in cert.reference_ids:
            before=next((o for o in prior.objects if o.entity_id==eid),None)
            after=next((o for o in snapshot.objects if o.entity_id==eid),None)
            if (before is None or after is None or before.occurrence_id!=after.occurrence_id
                    or not self._final_same_odom(before.position,after.position,prior,snapshot)):
                return False,'decisive reference geometry changed'
        self._final_certificate=renewed
        self._final_decision_snapshot=snapshot
        if reprojected and self._final_arrival:
            self._final_framing=updated_framing
            self._final_arrival['object_position']=renewed.position
            self._final_arrival.setdefault('map_revalidations',[]).append(dict(
                projection=snapshot.odom_projection,geometry_version=snapshot.geometry_version,
                object_position=renewed.position))
        self._final_event('certificate_renewed',certificate=asdict(renewed),
                          reason='deterministic constraints and ranking still support the unchanged approach')
        return True,'consistent supporting evidence extended'

    def _final_question_valid(self,snapshot):
        question=self._task.question
        if not question:return False
        signature=task_evidence_signature(self._task.spec,snapshot)
        if question['snapshot_version']==signature:return True
        live=resolve_task(self._task.spec,snapshot,
            near_distance_m=self.get_parameter('semantic_near_distance_m').value)
        prior=getattr(self,'_final_question_snapshot',None)
        ids={c['candidate_id'] for c in question['candidates']}
        if (live.action!='ASK' or live.role!=question['role'] or set(live.candidate_ids)!=ids
                or prior is None or prior.map_epoch!=snapshot.map_epoch):return False
        for eid in ids:
            before=next((o for o in prior.objects if o.entity_id==eid),None)
            after=next((o for o in snapshot.objects if o.entity_id==eid),None)
            if (before is None or after is None or before.occurrence_id!=after.occurrence_id
                    or not self._final_same_odom(before.position,after.position,prior,snapshot)):
                return False
        # Question ID, displayed options, answer deadline and consumed budget stay fixed.
        question['snapshot_version']=signature
        self._final_question_snapshot=snapshot
        self._final_event('question_revalidated',question_id=question['question_id'])
        return True

    @staticmethod
    def _final_same_odom(before,after,old_snapshot,new_snapshot):
        if before==after and old_snapshot.odom_projection==new_snapshot.odom_projection:
            return True
        if (not old_snapshot.odom_projection or not new_snapshot.odom_projection
                or old_snapshot.odom_frame!=new_snapshot.odom_frame):return False
        a=project_xy(before,old_snapshot.odom_projection,True)
        b=project_xy(after,new_snapshot.odom_projection,True)
        # Numerical roundoff of two rigid transforms, not a movement threshold.
        return math.dist(a,b)<1e-7

    def _final_costmap_cb(self,msg):
        self._final_costmap=msg

    def _final_reprojected_goal_safe(self,prior,snapshot):
        arrival=getattr(self,'_final_arrival',None)
        framing=getattr(self,'_final_framing',None)
        grid=getattr(self,'_final_costmap',None)
        if not arrival or not framing or grid is None or grid.header.frame_id!='map':return False
        stamp=grid.header.stamp.sec*1_000_000_000+grid.header.stamp.nanosec
        if not 0<=self.get_clock().now().nanoseconds-stamp<=3_000_000_000:return False
        from tb3_nav_adapter.safe_approach import CostGrid
        from tb3_nav_adapter.approach_framing import framing_filter
        q=grid.info.origin.orientation;p=grid.info.origin.position
        cost=CostGrid(grid.info.width,grid.info.height,grid.info.resolution,p.x,p.y,
                     2*math.atan2(q.z,q.w),grid.data)
        cost.validate();goal=arrival['approach'];index=cost.cell(*goal)
        if index is None or not 0<=grid.data[index]<=60:return False
        updated=deepcopy(framing)
        updated['support_map']=[project_xyz(project_xyz(point,prior.odom_projection,True),
                snapshot.odom_projection) for point in framing['support_map']]
        if not framing_filter(updated)(*goal,arrival['yaw']):return False
        return updated

    def _final_bind_arrival(self,pose,key):
        cert=self._final_certificate
        self._final_arrival=dict(key=key,task_id=cert.task_id,task_revision=cert.task_revision,
            entity_id=cert.entity_id,occurrence_id=cert.occurrence_id,map_epoch=cert.map_epoch,
            object_position=cert.position,approach=(pose.pose.position.x,pose.pose.position.y),
            accepted=False,result_status=None,nav_goal_id=None,token=self._search.token,
            yaw=2*math.atan2(pose.pose.orientation.z,pose.pose.orientation.w))
        if not hasattr(self,'_final_goal_records'):
            self._final_goal_records={}
        self._final_goal_records[key]=self._final_arrival
        if len(self._final_goal_records)>256:
            self._final_goal_records.pop(next(iter(self._final_goal_records)))
        self._final_event('approach_dispatched',arrival_contract=self._final_arrival)

    def _final_arrival_valid(self,snapshot,cert):
        arrival=getattr(self,'_final_arrival',None)
        if not arrival or not arrival['accepted'] or arrival['result_status']!=4:
            return False,'no matching accepted successful Nav2 action'
        for name in ('task_id','task_revision','entity_id','occurrence_id','map_epoch'):
            if arrival[name]!=getattr(cert,name):
                return False,name+' differs from dispatched approach'
        if tuple(arrival['object_position'])!=cert.position:
            prior=getattr(self,'_final_decision_snapshot',None)
            updated=self._final_reprojected_goal_safe(prior,snapshot) if prior is not None else None
            if (prior is None or not self._final_same_odom(arrival['object_position'],cert.position,prior,snapshot)
                    or not updated):
                return False,'object geometry changed after dispatched approach'
            arrival['object_position']=cert.position
            self._final_framing=updated
            self._final_decision_snapshot=snapshot
        if math.dist(snapshot.robot_position,arrival['approach'])>float(self._final_policy('arrival_xy_tolerance_m',.25)):
            return False,'fresh robot position is outside the dispatched approach tolerance'
        return True,'matching navigation and fresh current approach'

    def _search_handoff_tick(self):
        if not getattr(self,'_final_enabled',False):
            return super()._search_handoff_tick()
        from action_msgs.srv import CancelGoal
        from .coordinator_node import Mode
        if self._handoff_cancel_future is None:
            if self._cancel_all_client.service_is_ready():
                self._handoff_cancel_future=self._cancel_all_client.call_async(CancelGoal.Request())
            return
        if not self._handoff_cancel_ack:
            if not self._handoff_cancel_future.done():
                return
            try:
                response=self._handoff_cancel_future.result()
                if response.return_code!=CancelGoal.Response.ERROR_NONE:
                    raise ValueError('Nav2 cancellation not acknowledged')
                self._canceling_goal_ids={tuple(g.goal_id.uuid) for g in response.goals_canceling}
                self._canceling_goal_ids.difference_update(self._terminal_nav_goals)
                self._handoff_cancel_ack=True
            except Exception as exc:
                self._final_event('stop_unconfirmed',reason=str(exc))
                return
        # Own in-flight send futures and accepted action results are barriers too:
        # a cancel-all response may predate a late goal acceptance.
        if self._active_nav_goals or self._canceling_goal_ids or self._final_outstanding:
            self._search_quiet_wall=None
            return
        now=time.monotonic()
        if self._search_quiet_wall is None:
            self._search_quiet_wall=now
        if now-self._search_quiet_wall<.3:
            return
        next_action=self._final_after_idle
        if next_action=='TERMINAL':
            event=self._task.confirm_idle()
            self._search.finish()
            self._final_after_idle=None
            if event['state']=='VERIFIED' and self._selected_target is not None:
                self._reached_target_pub.publish(self._selected_target)
            self._set_mode(Mode.TARGET_REACHED if event['state']=='VERIFIED' else Mode.TARGET_FAILED)
            self._final_event('terminal',**event,nav2_idle_confirmed=True)
        elif next_action=='EVIDENCE_WAIT':
            snapshot=self._final_snapshot_current()
            if snapshot.map_epoch!=self._final_wait_epoch:
                self._final_stop('ERROR','map epoch changed during evidence wait')
                return
            evidence=getattr(self,'_final_wait_evidence',None)
            if evidence and evidence.purpose.startswith('capture_'):
                probe=(self._search_memory or {}).get('capture_tf_probe') or {}
                original=probe.get('evidence') or {}
                fields=('target_frame','source_frame','requested_stamp_ns','map_epoch','fixed_frame','target_stamp_ns','purpose')
                if (not probe.get('available') or
                        any(original.get(k)!=getattr(evidence,k) for k in fields) or
                        not 0<=self.get_clock().now().nanoseconds-probe.get('probe_stamp_ns',0)<=1_000_000_000):
                    return
            self._final_event('evidence_recovered',episode=self._final_wait_episodes,
                              evidence=evidence.to_dict() if evidence else None,
                              fresh_query_required=True)
            self._final_wait_deadline=None
            self._final_requery('TF recovered after acknowledged stop; acquire a new stationary exposure')
        elif next_action=='ASK':
            resolution=self._final_resolution
            snapshot=self._final_snapshot_current()
            if self._final_query_signature!=task_evidence_signature(self._task.spec,snapshot):
                self._final_requery('clarification evidence changed before stopped prompt')
                return
            candidates=[]
            for o in snapshot.objects:
                if o.entity_id in resolution['candidate_ids']:
                    candidates.append(dict(candidate_id=o.entity_id,aliases=list(o.aliases),category=o.category,
                        measured_attributes=[asdict(e) for e in o.attribute_evidence],position=list(o.position),
                        observation_ids=list(o.observation_ids),image_ids=list(o.image_ids)))
            q=self._task.ask(role=resolution['role'],candidates=candidates,reason=resolution['reason'],
                             snapshot_version=self._final_query_signature)
            if q is None:
                self._final_stop('UNCONFIRMED','clarification budget exhausted')
                return
            self._final_after_idle=None
            self._final_question_snapshot=snapshot
            self._final_event('question',question=q,nav2_idle_confirmed=True)
        elif next_action=='QUERY':
            if self._search_request_pub.get_subscription_count()<1:
                return
            if self._task.spec.selection in ('nearest','farthest') and self._task.spec.robot_origin is None:
                try:
                    origin=self._final_snapshot_current().robot_position
                except EvidenceUnavailable:
                    raise
                except ValueError:
                    return  # finite handoff timeout owns malformed/absent geometry
                snapshot=self._final_snapshot_current()
                reference=project_xy(origin,snapshot.odom_projection,inverse=True) if snapshot.odom_projection else origin
                self._task.spec=replace(self._task.spec,robot_origin=reference,
                    robot_origin_frame=snapshot.odom_frame if snapshot.odom_projection else 'map')
                self._final_event('robot_reference_bound',robot_origin=list(origin))
            self._set_mode(Mode.SEMANTIC_QUERYING)
            self._command_forwarded=True
            self._search_query_started=now
            self._final_after_idle=None
            self._search_send_query()

    def _final_publish_context(self,active=True):
        if not self._task:
            return
        spec=self._task.spec
        item=dict(task_id=spec.task_id,task_revision=spec.task_revision,active=active,
                  started_stamp_ns=self._final_context_started)
        if active:
            snapshot=self._final_snapshot_current()
            result=self._final_resolution or {}
            refs=[o for o in snapshot.objects if o.entity_id in result.get('reference_ids',[])]
            ref=refs[0] if len(refs)==1 else None
            ref_tracking=next((o.get('temporal',{}) for o in
                self._search_memory.get('landmarks',[])+self._search_memory.get('pending_landmarks',[])
                if ref and o.get('temporal',{}).get('entity_id')==ref.entity_id),{})
            pending=[]
            if self._task.state=='LOOK':
                for o in snapshot.objects:
                    if o.entity_id in result.get('candidate_ids',[]):
                        pending.extend(o.aliases or (o.entity_id,))
            item.update(mode=self.get_parameter('semantic_search_mode').value,
                map_epoch=snapshot.map_epoch,geometry_version=snapshot.geometry_version,
                target=dict(category=spec.target.category,attributes=dict(spec.target.attributes)),
                reference_status='SUPPORTED' if ref else ('UNKNOWN' if spec.reference else 'NONE'),
                reference=(dict(object_id=ref.entity_id,position=list(ref.position),
                           geometry_version=ref.geometry_version,observation_ids=list(ref.observation_ids),
                           occurrence_id=ref.occurrence_id,position_odom=ref_tracking.get('position')) if ref else None),
                inspection_targets=[dict(entity_id=o.entity_id,occurrence_id=o.occurrence_id,aliases=list(o.aliases),
                    evidence_need=next((n for n in result.get('evidence_needs',[])
                        if o.entity_id==n['old_entity_id' if n['kind']=='vacancy' else 'candidate_entity_id']),None))
                    for o in snapshot.objects if o.entity_id in result.get('candidate_ids',[])],
                purpose='arrival' if getattr(self,'_final_verify_entity',None) else 'inspect',
                relation=spec.relation,search_class=(spec.reference.category if spec.reference and
                     result.get('role')=='reference' else spec.target.category) or '',pending_ids=pending)
        self._semantic_context.publish(String(data=json.dumps(item,allow_nan=False)))

    def _final_discard_arrival_for_association(self):
        if not self._final_verify_entity:
            return
        self._final_event('arrival_invalidated',
            reason='association evidence requires selection again before a new arrival',
            arrival_contract=deepcopy(getattr(self,'_final_arrival',None)))
        self._final_verify_entity=None
        self._final_arrival=None
        self._final_certificate=None

    def _final_association_redirect(self,snapshot):
        current=self._final_resolution or {}
        owned=set(current.get('candidate_ids',[]))
        if not any(n['old_entity_id'] in owned or n['candidate_entity_id'] in owned
                   for n in snapshot.association_needs):
            return None
        # Only the current constrained resolver can authorize a new candidate.
        # Same-category observations or unrelated needs cannot bypass near,
        # attributes, IDs or the original full comparison inventory.
        live=resolve_task(self._task.spec,snapshot,
            near_distance_m=self.get_parameter('semantic_near_distance_m').value)
        if (live.action=='LOOK' and live.evidence_needs and
                (set(live.candidate_ids)!=owned or
                 {n['need_id'] for n in live.evidence_needs}!=
                 {n['need_id'] for n in current.get('evidence_needs',[])})):
            return live
        return None

    def _search_result_cb(self,msg):
        if not getattr(self,'_final_enabled',False):
            return super()._search_result_cb(msg)
        from .coordinator_node import Mode
        try:
            item=json.loads(msg.status_message)
            if (not self._task or not self._task.owns(item) or item.get('task_v')!=1
                    or self._mode!=Mode.SEMANTIC_QUERYING or not self._command_forwarded
                    or item.get('token')!=self._search.token or msg.query_text!=self._active_command):
                return
            self._search_acked=True
            if self._task.budget_reason():
                self._final_stop('UNCONFIRMED',self._task.budget_reason())
                return
            outcome=item['outcome'].upper()
            if outcome=='EVIDENCE_UNAVAILABLE':
                raise EvidenceUnavailable(TransformAvailability(**item['unavailable']))
            snapshot=self._final_snapshot_current()
            self._final_query_signature=item.get('evidence_signature',task_evidence_signature(self._task.spec,snapshot))
            self._final_resolution=item.get('resolution')
            if outcome=='SELECTED':
                if not msg.success:
                    raise ValueError('selected message lacks success flag')
                cert=certificate_from_dict(item['certificate'])
                valid,reason=validate_certificate(cert,self._task.spec,snapshot)
                live=resolve_task(self._task.spec,snapshot,near_distance_m=self.get_parameter('semantic_near_distance_m').value)
                if not valid or live.action!='NAVIGATE' or live.selected_id!=cert.entity_id:
                    self._final_requery('selection became stale: '+reason)
                    return
                selected=next(o for o in snapshot.objects if o.entity_id==cert.entity_id)
                if (msg.object_id not in (selected.entity_id,*selected.aliases)
                        or not all(math.isfinite(v) for v in (msg.position.x,msg.position.y))
                        or math.dist((msg.position.x,msg.position.y),cert.position)>1e-5
                        or msg.frame_id!='map' or msg.header.frame_id!='map'):
                    raise ValueError('selected transport identity/position/frame differs from certificate')
                self._final_certificate=cert
                self._final_decision_snapshot=snapshot
                self._final_framing=item.get('approach_framing')
                self._selected_target=deepcopy(msg)
                self._task.state='NAVIGATE'
                self._search.phase='selected'
                self._set_mode(Mode.SEMANTIC_NAV)
                self._search_goal_deadline=time.monotonic()+5.
                self._final_event('action',action='NAVIGATE',certificate=asdict(cert))
                self._accepted_target_pub.publish(msg)
            elif outcome in ('SEARCH','LOOK'):
                if outcome=='LOOK' and (self._final_resolution or {}).get('evidence_needs'):
                    self._final_discard_arrival_for_association()
                if self._final_verify_entity:
                    if self._final_verify_looks>=2:
                        self._final_stop('UNCONFIRMED','two arrival recovery views did not verify the requested target')
                        return
                    self._final_verify_looks+=1
                if outcome=='LOOK' and not self._task.begin_look():
                    self._final_stop('UNCONFIRMED','finite LOOK budget exhausted')
                    return
                self._task.state=outcome
                self._final_phase_images={o.entity_id:set(o.image_ids) for o in snapshot.objects}
                self._search.phase='searching'
                self._search.last_miss=time.monotonic()
                self._final_context_started=self.get_clock().now().nanoseconds
                self._set_mode(Mode.SEARCHING)
                self._final_publish_context()
                self._set_exploration(True)
                self._final_event('action',action=outcome,reason=item['reason'])
            elif outcome=='ASK':
                self._final_pause('ASK')
            elif outcome=='VERIFIED':
                if self._task.state!='VERIFY' or not self._final_verify_entity:
                    raise ValueError('unsolicited verification result')
                proof=item.get('verification',{})
                cert=certificate_from_dict(item['resolution']['certificate'])
                valid,reason=validate_certificate(cert,self._task.spec,snapshot)
                observed=next((o for o in snapshot.objects if o.entity_id==cert.entity_id),None)
                constraints=tuple(ConstraintEvidence(**p) for p in proof.get('constraints',[]))
                if (not valid or cert.entity_id!=self._final_verify_entity or observed is None
                        or proof.get('entity_id')!=cert.entity_id or proof.get('stationary') is not True
                        or type(proof.get('stamp_ns')) is not int
                        or proof['stamp_ns']<=self._final_verify_started_ns
                        or proof.get('fresh_view_id') not in observed.image_ids
                        or evidence_state(constraints)!=SUPPORTED):
                    raise ValueError('fresh arrival verification proof is invalid: '+reason)
                valid,reason=self._final_arrival_valid(snapshot,cert)
                arrival=getattr(self,'_final_arrival',None)
                self._final_event('arrival_checked',valid=valid,reason=reason,
                    arrival_contract=deepcopy(arrival),fresh_view=proof.get('fresh_view_id'),
                    exposure_stamp_ns=proof.get('stamp_ns'),robot_pose=list(snapshot.robot_position),
                    robot_pose_stamp_ns=(self._search_memory or {}).get('semantic_robot_pose_stamp_ns'),
                    snapshot_stamp_ns=snapshot.stamp_ns,
                    xy_residual_m=math.dist(snapshot.robot_position,arrival['approach']) if arrival else None,
                    xy_threshold_m=float(self._final_policy('arrival_xy_tolerance_m',.25)),
                    verified_certificate=asdict(cert))
                if not valid:
                    self._final_verify_entity=None
                    self._final_arrival=None
                    self._final_requery('arrival contract requires a current approach: '+reason)
                    return
                self._final_stop('VERIFIED',item['reason'])
            elif outcome in ('UNCONFIRMED','UNSUPPORTED','ERROR'):
                self._final_stop(outcome,item.get('reason',''))
            else:
                raise ValueError('unexpected typed semantic decision')
        except EvidenceUnavailable as exc:
            self._final_evidence_unavailable(exc)
        except (ValueError,TypeError,KeyError) as exc:
            self._final_stop('ERROR','semantic protocol: '+str(exc))

    def _search_tick(self):
        try:
            return self._final_tick_body()
        except EvidenceUnavailable as exc:
            self._final_evidence_unavailable(exc)
        except (ValueError, KeyError, TypeError) as exc:
            self._final_stop('ERROR', 'semantic evidence unavailable: '+str(exc))

    def _final_tick_body(self):
        if not getattr(self,'_final_enabled',False):
            return super()._search_tick()
        if not self._task or not self._task.busy:
            return
        now=time.monotonic()
        if self._task.state!='STOPPING' and self._task.budget_reason():
            self._final_stop('UNCONFIRMED',self._task.budget_reason())
            return
        if (self._task.state=='EVIDENCE_WAIT' and now>=self._final_wait_deadline):
            self._final_stop('ERROR','transient evidence recovery deadline expired')
            return
        if self._final_after_idle is not None:
            self._search_handoff_tick()
            if now-self._search_handoff_wall>30.:
                if self._task.state!='STOPPING':
                    self._final_stop('ERROR','Nav2 idle/discovery handoff timeout')
                elif now-getattr(self,'_final_stop_warning',0)>15.:
                    self._final_stop_warning=now
                    self._final_event('stop_unconfirmed',reason='Nav2 idle acknowledgment timeout; new tasks remain blocked')
            return
        reason=self._task.budget_reason()
        if reason:
            self._final_stop('UNCONFIRMED',reason)
            return
        try:
            if self._search_memory_wall is None or now-self._search_memory_wall>15.:
                self._final_stop('ERROR','semantic memory publisher unavailable')
                return
            snapshot=self._final_snapshot_current()
            if self._task.state in ('NAVIGATE','ASK'):
                if self._task.state=='NAVIGATE':
                    valid,reason=self._final_revalidate(snapshot)
                else:
                    valid=self._final_question_valid(snapshot)
                    reason='question dependencies changed'
                if not valid:
                    self._final_requery(reason)
                    return
            if self._task.state in ('SEARCH','LOOK'):
                sensor=getattr(self,'_search_sensor_wait',None)
                if sensor and now-sensor[0]>15.:
                    self._final_stop('ERROR','sensor acquisition unavailable: '+str(sensor[1]))
                    return
                if now-getattr(self,'_final_context_wall',0)>1.:
                    self._final_publish_context()
                    self._final_context_wall=now
                signature=task_evidence_signature(self._task.spec,snapshot)
                changed=signature!=self._final_query_signature
                if self._task.state in ('SEARCH','LOOK'):
                    # Geometry/metadata heartbeats cannot interrupt a useful
                    # observation move. Wait for new target evidence, not time.
                    candidates=(self._final_resolution or {}).get('candidate_ids',[])
                    if self._task.state=='SEARCH':
                        categories={self._task.spec.target.category}
                        if self._task.spec.reference:categories.add(self._task.spec.reference.category)
                        candidates=[o.entity_id for o in snapshot.objects if o.category in categories]
                    changed=changed and any(o.entity_id in candidates and o.stamp_ns>self._final_context_started
                        and set(o.image_ids)-getattr(self,'_final_phase_images',{}).get(o.entity_id,set())
                        for o in snapshot.objects)
                if (self._task.state=='LOOK' and (self._final_resolution or {}).get('evidence_needs')
                        and signature!=self._final_query_signature):
                    needs=(self._final_resolution or {})['evidence_needs']
                    live={n['need_id'] for n in snapshot.association_needs}
                    changed=changed or any(n['need_id'] not in live for n in needs)
                redirect=(self._final_association_redirect(snapshot)
                    if self._task.state=='LOOK' and signature!=self._final_query_signature else None)
                changed=changed or redirect is not None
                if changed and now-self._search.last_miss>=self._search.min_explore_sec:
                    if redirect is not None:
                        self._final_discard_arrival_for_association()
                    self._final_requery('new association evidence changes the required inspection'
                        if redirect is not None else 'new task-relevant visual evidence')
            elif self._task.state in ('QUERY','VERIFY'):
                if now-self._search_query_started>105.:
                    self._final_stop('ERROR','stationary semantic query timed out')
                elif not self._search_acked and now-self._search_last_send>2.:
                    self._search_send_query()
            elif self._task.state=='NAVIGATE' and self._search_goal_deadline is not None and now>self._search_goal_deadline:
                self._final_stop('ERROR','safe approach adapter did not respond')
        except EvidenceUnavailable:
            raise
        except (ValueError,KeyError,TypeError) as exc:
            self._final_stop('ERROR','semantic evidence unavailable: '+str(exc))

    def _search_goal_cb(self,msg):
        if getattr(self,'_final_enabled',False):
            try:
                if not self._task or self._task.state!='NAVIGATE':
                    return
                if self._task.budget_reason():
                    self._final_stop('UNCONFIRMED',self._task.budget_reason())
                    return
                snapshot=self._final_snapshot_current()
                valid,reason=self._final_revalidate(snapshot)
                if not valid:
                    self._final_requery('certificate invalid before dispatch: '+reason)
                    return
            except EvidenceUnavailable as exc:
                self._final_evidence_unavailable(exc)
                return
            except (ValueError,KeyError,TypeError) as exc:
                self._final_stop('ERROR',str(exc))
                return
        return super()._search_goal_cb(msg)

    def _final_nav_goal_response(self,future,command_id,key):
        accepted=False
        try:
            handle=future.result()
            if not handle.accepted:
                self._final_outstanding.discard(key)
                if command_id==self._command_id and self._task.state=='NAVIGATE':
                    self._final_stop('ERROR','Nav2 rejected safe approach')
                return
            accepted=True
            record=getattr(self,'_final_goal_records',{}).get(key)
            if record is not None:
                record['accepted']=True
                record['nav_goal_id']=[int(v) for v in handle.goal_id.uuid]
                record['accepted_stamp_ns']=self.get_clock().now().nanoseconds
            self._final_event('navigation_accepted',goal_key=key,nav_goal_id=[int(v) for v in handle.goal_id.uuid],
                arrival_contract=record,callback_command_id=command_id)
            result=handle.get_result_async()
            result.add_done_callback(lambda done:self._final_nav_result(done,command_id,key))
            if command_id!=self._command_id or self._task.state!='NAVIGATE':
                handle.cancel_goal_async()
                return
            self._nav_goal_handle=handle
            if self._final_arrival and self._final_arrival['key']==key:
                self._final_arrival['accepted']=True
                self._final_arrival['nav_goal_id']=[int(v) for v in handle.goal_id.uuid]
            if self._nav_timeout>0:
                self._nav_timeout_timer=self.create_timer(self._nav_timeout,
                    lambda:self._final_stop('ERROR','navigation wall timeout'))
        except Exception as exc:
            # A failed send future proves no accepted handle; a result-channel
            # failure after acceptance remains unresolved in _final_nav_result.
            if not accepted:
                self._final_outstanding.discard(key)
            self._final_stop('ERROR','Nav2 send failure: '+str(exc))

    def _final_nav_result(self,future,command_id,key):
        try:
            status=future.result().status
        except Exception as exc:
            self._final_stop('ERROR','Nav2 result ownership unresolved: '+str(exc))
            return
        self._final_outstanding.discard(key)
        record=getattr(self,'_final_goal_records',{}).get(key)
        if record is not None:
            record['result_status']=status
            record['result_stamp_ns']=self.get_clock().now().nanoseconds
        self._final_event('navigation_result',goal_key=key,
            nav_goal_id=record.get('nav_goal_id') if record else None,result_status=status,
            arrival_contract=record,callback_command_id=command_id)
        if getattr(self,'_final_arrival',None) and self._final_arrival['key']==key:
            self._final_arrival['result_status']=status
        if command_id!=self._command_id or not self._task or self._task.state!='NAVIGATE':
            return
        self._cancel_nav_goal()
        if status!=4:
            self._final_stop('ERROR','navigation ended with status '+str(status))
            return
        self._final_verify_entity=self._final_certificate.entity_id
        self._final_verify_started_ns=self.get_clock().now().nanoseconds
        if not self._task.begin_query():
            self._final_stop('UNCONFIRMED','arrival verification budget exhausted')
            return
        self._task.state='VERIFY'
        self._final_event('arrival_verification',arrival_contract=self._final_arrival,reason='Nav2 success; waiting for fresh stationary semantic evidence')
        self._final_pause('QUERY')
        self._search._attempt()
