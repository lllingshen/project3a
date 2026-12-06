"""Opt-in TaskSpec query route over independently measured visual memory."""
from dataclasses import asdict, replace
import json
import math
import time
import copy

from std_msgs.msg import String
from tb3_query.msg import SemanticQueryResult
from tb3_query.task_spec import task_from_dict
from tb3_query.evidence_contract import (validate_certificate, task_evidence_signature,
    evaluate_object,evidence_state,SUPPORTED)
from tb3_query.relation_resolver import resolve_task


class SemanticQueryBridge:
    def _init_final_query(self):
        self.final_search_context = None
        self.final_semantic_capture_positions = {}
        self.final_perception_pub = self.create_publisher(String, '/semantic_task/perception_event', 10)
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        self.create_subscription(String, '/semantic_task/search_context', self._final_context_cb,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def _final_context_cb(self, msg):
        try:
            item=json.loads(msg.data)
            if not isinstance(item,dict) or type(item.get('active')) is not bool:
                return
            if not item['active']:
                self.final_search_context=None
                return
            if (not isinstance(item.get('task_id'),str)
                    or type(item.get('task_revision')) is not int
                    or item.get('map_epoch')!=self.epoch):
                return
            self.final_search_context=item
        except (ValueError,TypeError):
            pass

    @staticmethod
    def _final_context_identity(context):
        reference=context.get('reference') or {}
        return (context.get('task_id'),context.get('task_revision'),context.get('map_epoch'),
                context.get('geometry_version'),context.get('started_stamp_ns'),
                reference.get('object_id'),reference.get('geometry_version'),
                tuple(reference.get('position',[])))

    def _final_perception_complete(self, view):
        view.payload['final_catalog_complete']=True
        context=view.payload.get('final_search_context')
        live=self.final_search_context
        if (not context or not live or context.get('map_epoch')!=self.epoch
                or SemanticQueryBridge._final_context_identity(context)!=SemanticQueryBridge._final_context_identity(live)):
            self._status('semantic_perception_rejected',view_id=view.view_id,
                request_id=(view.payload.get('metadata',{}).get('observation_capture') or {}).get('request_id'),
                reason='capture ownership or geometry changed')
            return
        if not context or context.get('map_epoch')!=self.epoch:
            return
        now=self.get_clock().now().nanoseconds
        # A successful parse of an old in-flight catalog is not new coverage.
        if view.stamp_ns < context.get('started_stamp_ns',now) or now-view.stamp_ns>15_000_000_000:
            return
        from .geometry import Vector3,transform_point
        from .locateanything_node import tf_geometry
        projection=view.payload.get('final_map_projection')
        if projection is None:
            self._status('semantic_perception_rejected',view_id=view.view_id,reason='capture projection missing')
            return
        source=view.payload['odom_pose']
        point=transform_point(projection,Vector3(source[0],source[1],0.))
        q=projection.rotation
        yaw=source[2]+math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        from .semantic_memory_bridge import inverse_camera_matrix
        from .semantic_search_planner import coverage_visibility
        import numpy as np
        reference_camera=None
        if context.get('reference_status')=='SUPPORTED' and context.get('reference'):
            xy=context['reference']['position']
            odom=inverse_camera_matrix(projection)@np.array([xy[0],xy[1],0.,1.])
            optical=inverse_camera_matrix(view.payload['camera_to_odom'])@odom
            reference_camera=tuple(float(v) for v in optical[:3])
        calibration=view.payload['calibration']
        visibility=coverage_visibility(view.payload['depth_m'],
            tuple(float(v) for v in (calibration.fx,calibration.fy,calibration.cx,calibration.cy)),reference_camera)
        event=dict(task_id=context['task_id'],task_revision=context['task_revision'],
            map_epoch=self.epoch,geometry_version=context.get('geometry_version',0),
            stamp_ns=view.stamp_ns,observation_id=view.view_id,
            request_id=(view.payload.get('metadata',{}).get('observation_capture') or {}).get('request_id'),
            pose=[point.x,point.y,yaw],pose_odom=list(source),
            association_evidence=view.payload.get('association_evidence'),
            observation_owner=view.payload.get('metadata',{}).get('observation_capture'),camera_usable=visibility['camera_usable'],perception_success=True,
            occluded=visibility['occluded'],visibility=visibility,
            reference_geometry_version=(context.get('reference') or {}).get('geometry_version',0))
        self.final_perception_pub.publish(String(data=json.dumps(event)))
        # Ordinary frames may contribute coverage, never complete an owned
        # request or permanently exclude a new exposure at this XY.
        self._status('semantic_perception',**event)

    def _final_reply(self, action, reason, *, resolution=None, snapshot=None, unavailable=None):
        request=self.pending
        if request is None:
            return
        task=request['task_spec']
        context=dict(retained_v=1,task_v=1,token=request['retained_token'],
            task_id=task.task_id,task_revision=task.task_revision,
            outcome=action.lower(),reason=reason,task=asdict(task))
        if unavailable is not None:
            context['unavailable']=unavailable.to_dict()
            if unavailable.purpose.startswith('capture_'):
                # Pin the actual failure returned to this task. Ordinary
                # inventory failures must not replace its exact-time probe.
                self._capture_tf_task_failure=unavailable
        elif action!='EVIDENCE_UNAVAILABLE':
            self._capture_tf_task_failure=None
        if resolution is not None:
            context['resolution']=asdict(resolution)
        if snapshot is not None:
            context['evidence_signature']=task_evidence_signature(task,snapshot)
        if request.get('verification'):
            context['verification']=request['verification']
        msg=SemanticQueryResult()
        msg.query_text=request['command']
        msg.header.frame_id=msg.frame_id=self.p['output_frame']
        msg.success=False
        msg.status_message=json.dumps(context,allow_nan=False)
        self.result_pub.publish(msg)
        self._status('semantic_decision',**context)
        self.pending=None

    def _final_step_query(self):
        from .locateanything_node import stamp_ns, odom_pose
        request=self.pending
        task=request['task_spec']
        now=self.get_clock().now().nanoseconds
        if request['query_pose'] is None:
            settled=(self.stationary_since is not None and
                now-max(self.stationary_since,request['stamp_ns'])>=self.p['stationary_seconds']*1e9)
            if not settled or not self.odoms or now-stamp_ns(self.odoms[-1])>self.p['sensor_max_age_sec']*1e9:
                if time.monotonic()-request['wall_start']>self.p['capture_timeout_sec']:
                    raise ValueError('final task requires fresh stationary odometry')
                return
            request['query_pose']=odom_pose(self.odoms[-1])
        self._check_query_motion()
        # Every evaluated request has a new synchronized exposure. Verification
        # specifically requires that this exposure was taken after Nav2 arrival.
        if 'final_fresh_view' not in request:
            payload=self._capture()
            if stamp_ns(payload['image'])<=request['stamp_ns']:
                return
            x,y,yaw=payload['odom_pose']
            view=self.memory.add_view(payload,stamp_ns(payload['image']),x,y,yaw,dedicated_capture=True)
            self._save_view(view)
            request['final_fresh_view']=view
            self._infer(view,'catalog',None)
            return
        view=request['final_fresh_view']
        if not view.payload.get('final_catalog_complete'):
            return
        snapshot=self._final_snapshot()
        resolution=resolve_task(task,snapshot,near_distance_m=self.p['semantic_near_distance_m'],
                                tie_margin_m=self.p['relation_distance_margin_m'])
        request['final_resolution']=resolution
        self._status('semantic_evidence',task_id=task.task_id,task_revision=task.task_revision,
                     resolution=asdict(resolution),snapshot=asdict(snapshot))
        if request.get('verify_entity_id'):
            selected=next((o for o in snapshot.objects if o.entity_id==request['verify_entity_id']),None)
            fresh_ids={o.get('object_id') for o in view.observations}
            fresh=(selected is not None and bool(set((selected.entity_id,*selected.aliases))&fresh_ids))
            fresh_proofs=()
            if selected is not None:
                temporal=self.memory.temporal_memory
                observation_ids=tuple(oid for oid in selected.observation_ids
                    if oid in temporal.observations and temporal.observations[oid].view_id==view.view_id)
                attrs=tuple(p for p in selected.attribute_evidence
                    if set(p.observation_ids)&set(observation_ids))
                current_view_object=replace(selected,attribute_evidence=attrs,
                    observation_ids=observation_ids,image_ids=(view.view_id,),stamp_ns=view.stamp_ns)
                fresh_proofs=evaluate_object(task.target,current_view_object,task,snapshot)
                fresh=fresh and evidence_state(fresh_proofs)==SUPPORTED
            # Binding the same physical entity must survive the fresh observation;
            # all original target/reference constraints are reevaluated as well.
            if resolution.action=='NAVIGATE' and resolution.selected_id==request['verify_entity_id'] and fresh:
                request['verification']=dict(entity_id=selected.entity_id,fresh_view_id=view.view_id,
                    stamp_ns=view.stamp_ns,stationary=True,constraints=[asdict(p) for p in fresh_proofs])
                self._final_reply('VERIFIED','fresh stationary RGB-D observation supports selected entity and original constraints',
                                  resolution=resolution,snapshot=snapshot)
            elif resolution.action=='LOOK' and resolution.evidence_needs:
                # A new identity/location hypothesis needs its own bound
                # evidence request, not another view of the stale arrival ID.
                self._final_reply('LOOK',resolution.reason,resolution=resolution,snapshot=snapshot)
            elif resolution.action=='ASK':
                # New supported ambiguity is about intent, not a poor camera
                # view. Preserve independently evaluated target/reference roles.
                self._final_reply('ASK',resolution.reason,resolution=resolution,snapshot=snapshot)
            elif selected is not None and selected.geometry_valid and selected.identity_status in ('accepted','current_track_only'):
                look=replace(resolution,action='LOOK',selected_id=None,certificate=None,
                    candidate_ids=(selected.entity_id,),role='target',
                    reason='arrival view is inadequate; request a bounded independent view of the selected entity')
                self._final_reply('LOOK',look.reason,resolution=look,snapshot=snapshot)
            else:
                self._final_reply('UNCONFIRMED','arrival alone is insufficient; fresh observation did not verify the same constrained entity',
                                  resolution=resolution,snapshot=snapshot)
            return
        if resolution.action!='NAVIGATE':
            self._final_reply(resolution.action,resolution.reason,resolution=resolution,snapshot=snapshot)
            return
        current=next(o for o in snapshot.objects if o.entity_id==resolution.selected_id)
        obj=next((self.memory.landmarks[a] for a in current.aliases if a in self.memory.landmarks),None)
        if obj is None:
            raise ValueError('selected stable entity has no retained visual alias')
        candidates=self._memory_candidates(self.memory.views_for_query(now),[obj])
        if not candidates:
            self._final_reply('LOOK','selected entity lacks a usable retained view',resolution=resolution,snapshot=snapshot)
            return
        # Coordinates come from the current temporal occurrence, never averaging
        # its closed old occurrence with the new position.
        source,box,point,geometry,_=candidates[0]
        from .geometry import Vector3
        point=Vector3(current.position[0],current.position[1],0.)
        request['selection_certificate']=resolution.certificate
        request['approach_source_view']=source
        self._select(source,box,point,geometry,obj,
                     {'answer':'TaskSpec evidence resolver','prompt':'','inference_seconds':0.},'final_task')

    def _final_selection_metadata(self, request, old_metadata):
        cert=request.get('selection_certificate')
        valid,reason=validate_certificate(cert,request['task_spec'],self._final_snapshot())
        if not valid:
            raise ValueError('selection invalidated before publication: '+reason)
        item=json.loads(old_metadata)
        view=request['approach_source_view']
        from .semantic_memory_bridge import inverse_camera_matrix
        from .geometry import Vector3,transform_point
        from .locateanything_node import tf_geometry
        import numpy as np
        camera_to_odom=np.linalg.inv(inverse_camera_matrix(view.payload['camera_to_odom']))
        x,y,yaw=view.payload['odom_pose'];c,s=math.cos(yaw),math.sin(yaw)
        odom_to_base=np.array([[c,s,0,-c*x-s*y],[-s,c,0,s*x-c*y],[0,0,1,0],[0,0,0,1.]])
        camera_in_base=odom_to_base@camera_to_odom
        projection=tf_geometry(self._current_projection(view.payload['odom_frame']))
        occurrence=self.memory.temporal_memory.occurrences[cert.occurrence_id]
        points=[transform_point(projection,Vector3(*p)) for p in occurrence.support_xyz]
        cal=view.payload['calibration']
        item['approach_framing']=dict(camera_in_base=camera_in_base.tolist(),
            support_map=[[p.x,p.y,p.z] for p in points],
            calibration=[int(cal.width),int(cal.height),float(cal.fx),float(cal.fy),float(cal.cx),float(cal.cy)],
            xy_tolerance_m=.25,yaw_tolerance_rad=.10,support_uncertainty_m=occurrence.uncertainty_m,
            max_distance_m=4.,source_view_id=view.view_id,source_stamp_ns=view.stamp_ns,
            occurrence_id=cert.occurrence_id,map_epoch=cert.map_epoch)

        item.update(task_v=1,task_id=request['task_spec'].task_id,
                    task_revision=request['task_spec'].task_revision,certificate=asdict(cert),
                    task=asdict(request['task_spec']))
        return json.dumps(item,allow_nan=False)
