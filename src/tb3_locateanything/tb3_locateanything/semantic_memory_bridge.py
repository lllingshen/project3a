"""Thin opt-in sensor/temporal/shared-contract adapter for LocateAnythingNode.

The node owns synchronization, stationary capture, inference and motion. This
mixin only reads admitted views and never publishes navigation or uses GT.
"""
import copy
from collections import OrderedDict
import math
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor

from .geometry import Vector3, Transform3D, Quaternion, transform_point, quaternion_rotate_vector
from .color_evidence import measure_color, foreground_mask
from .appearance_encoder import AppearanceUnavailable, FrozenAppearanceEncoder


def _geometry(message):
    t = message.transform.translation
    q = message.transform.rotation
    return Transform3D(Vector3(t.x, t.y, t.z), Quaternion(q.x, q.y, q.z, q.w))


def inverse_camera_matrix(camera_to_odom):
    import numpy as np
    columns = [quaternion_rotate_vector(camera_to_odom.rotation, Vector3(*axis))
               for axis in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))]
    rotation = np.array([[p.x,p.y,p.z] for p in columns]).T
    translation = np.array(list(camera_to_odom.translation.as_dict().values()))
    inverse = np.eye(4)
    inverse[:3,:3] = rotation.T
    inverse[:3,3] = -rotation.T @ translation
    return inverse


class AppearancePending(Exception):
    """Pure appearance computation is pending; no memory admission yet."""


class SemanticMemoryMixin:
    def _init_final_memory(self):
        if self.memory.temporal_memory is not None:
            self.memory.temporal_memory.defer_relocations = True
        self.final_appearance = None
        self._final_appearance_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="appearance")
        self._final_appearance_pending={}
        self._final_catalog_wait=None
        self._final_projection_key = None
        self._final_projection_geometry = None
        self._final_vacancy_seen = set()
        self._final_support_exposures = OrderedDict()
        self._final_appearance_error = None
        if self.p.get('appearance_model_directory'):
            self.final_appearance = FrozenAppearanceEncoder(
                self.p.get('appearance_python', self.p.get('python_executable', '/usr/bin/python3')),
                self.p['appearance_model_directory'], device=self.p.get('appearance_device','cpu'),
                timeout_sec=float(self.p.get('appearance_timeout_sec',20.)))

    def _final_evidence(self, view, box, geometry):
        """Return immutable measured attributes, masked descriptor and odom XYZ."""
        key = tuple(float(v) for v in box)
        cache = view.payload.setdefault('final_evidence', {})
        if key in cache:
            return copy.deepcopy(cache[key])
        payload = view.payload
        proof = self._identity_depth_proof(view, box, geometry)
        if proof is None:
            raise ValueError('final-project evidence requires exact synchronized RGB-D provenance')
        point = payload['depth_geometry'][key][0]
        bgr = self.bridge.imgmsg_to_cv2(payload['image'], 'bgr8')
        observation_id = view.view_id+':'+','.join('%.3f'%v for v in box)
        color = measure_color(bgr,payload['depth_m'],box,geometry,
                              observation_id=observation_id,stamp_ns=view.stamp_ns,epoch=self.epoch)
        uncertainty=float(self.p.get('support_uncertainty_m',.04))
        if not math.isfinite(uncertainty) or not .005<=uncertainty<=.04:
            raise ValueError('support uncertainty must be explicit in [0.005,0.04] m')
        result = dict(position_odom=(point.x,point.y), uncertainty_m=uncertainty,
            measured_attributes={'color':color['color']} if color['state']=='SUPPORTED' else {},
            support_xyz=copy.deepcopy(proof['surface_group']['odom_xyz']),
            provenance=dict(support_valid=True,view_id=view.view_id,stamp_ns=view.stamp_ns,
                depth_stamp_ns=proof['depth_stamp_ns'],epoch=self.epoch,odom_frame=proof['odom_frame'],
                box=list(box),color_evidence=color,camera_to_odom={
                    'translation':payload['camera_to_odom'].translation.as_dict(),
                    'rotation':vars(payload['camera_to_odom'].rotation)}),
            descriptor=(),appearance_valid=False)
        # Explicit nominal RGB-D + pose support uncertainty, not object-center
        # uncertainty. Keep the original 4 cm bound; never inflate it to admit
        # a shifted surface representative. Exact exposure transforms are used.
        from .support_assessment import support_visibility,support_point_key
        memory=self.memory.temporal_memory
        result['provenance']['support_visibility']={
            o.occurrence_id:support_visibility(o.support_xyz,payload['depth_m'],
                (payload['calibration'].fx,payload['calibration'].fy,payload['calibration'].cx,payload['calibration'].cy),
                inverse_camera_matrix(payload['camera_to_odom']),tolerance_m=3*uncertainty)
            for o in memory.occurrences.values() if o.epoch==self.epoch and o.status!='historical'}
        result['provenance']['support_visibility_keys']={
            o.occurrence_id:[support_point_key(point) for point in o.support_xyz]
            for o in memory.occurrences.values() if o.epoch==self.epoch and o.status!='historical'}
        reverse={};reverse_sources={};original_visibility={};stationary_sources={}
        retained={v.view_id:dict(payload=v.payload,stamp_ns=v.stamp_ns,epoch=self.epoch)
                  for v in self.memory.views}
        retained.update(getattr(self, '_final_support_exposures', {}))
        for occurrence in memory.occurrences.values():
            if occurrence.epoch!=self.epoch or occurrence.status=='historical':continue
            # Bounded sources plus references already frozen for active candidates.
            source_ids=set(occurrence.original_support_ids)
            source_ids.update(o.motion_reference_ids.get(occurrence.occurrence_id, '')
                              for o in memory.occurrences.values() if o.epoch == self.epoch)
            for oid in sorted(source_ids):
                source=memory.observations.get(oid)
                if not source or source.stamp_ns>=view.stamp_ns:continue
                record=retained.get(source.view_id)
                detail=dict(source_stamp_ns=source.stamp_ns,epoch=source.epoch,
                            source_view_id=source.view_id,new_view_id=view.view_id,
                            old_in_new=support_visibility(source.support_xyz,payload['depth_m'],
                                (payload['calibration'].fx,payload['calibration'].fy,payload['calibration'].cx,payload['calibration'].cy),
                                inverse_camera_matrix(payload['camera_to_odom']),tolerance_m=3*uncertainty))
                if (record is None or record['epoch']!=self.epoch or record['stamp_ns']!=source.stamp_ns
                        or view.stamp_ns-source.stamp_ns>self.memory.max_age_ns):
                    detail['reason']='source_exposure_missing_expired_or_epoch_changed'
                else:
                    old=record['payload'];cal=old.get('calibration')
                    if all(k in old for k in ('depth_m','camera_to_odom')) and cal is not None:
                        detail['new_in_old']=support_visibility(result['support_xyz'],old['depth_m'],
                            (cal.fx,cal.fy,cal.cx,cal.cy),inverse_camera_matrix(old['camera_to_odom']),tolerance_m=3*uncertainty)
                        detail['reason']='same_original_support_and_exact_source_exposure'
                original_visibility[oid]=detail
            # Zero-motion association remains separate and uses its explicitly
            # named original source for the reverse visibility of new points.
            oid=memory.select_motion_reference(occurrence,view.stamp_ns)
            stationary_sources[occurrence.occurrence_id]=oid or ''
            detail=original_visibility.get(oid,{})
            if 'new_in_old' in detail:
                reverse[occurrence.occurrence_id]=detail['new_in_old']
                reverse_sources[occurrence.occurrence_id]=dict(observation_id=oid,
                    view_id=detail['source_view_id'],stamp_ns=detail['source_stamp_ns'])
        result['provenance']['original_support_visibility']=original_visibility
        result['provenance']['stationary_reference_ids']=stationary_sources
        result['provenance']['new_support_visibility_in_old']=reverse
        result['provenance']['reverse_visibility_sources']=reverse_sources
        height,width=bgr.shape[:2]
        result['provenance']['crop_truncated']=bool(box[0]<=2 or box[1]<=2 or box[2]>=width-2 or box[3]>=height-2)
        result['provenance']['uncertainty_model']=dict(kind='configured_nominal_support_and_pose_bound',
            meters=uncertainty,calibrated_confidence_interval=False,exact_image_transform=True)
        mask, reason = foreground_mask(bgr,payload['depth_m'],box,geometry)
        result['provenance']['foreground_quality']=dict(valid=mask is not None,reason=reason,
            foreground_pixels=int(np.count_nonzero(mask)) if mask is not None else 0,
            support_samples=len(result['support_xyz']),box=list(box))
        if self.final_appearance is not None and mask is not None:
            try:
                job_key=(self.epoch,view.view_id,key)
                pending=self._final_appearance_pending.get(job_key)
                if pending is None:
                    # Worker owns only copied RGB/mask/box and encoder state.
                    # Every temporal-memory admission stays on the ROS executor.
                    rgb,foreground,edges=bgr.copy(),mask.copy(),tuple(box)
                    def encode():
                        started=time.monotonic()
                        descriptor=self.final_appearance.encode(rgb,foreground,edges)
                        return descriptor,time.monotonic()-started
                    pending=(self._final_appearance_pool.submit(encode),time.monotonic(),
                             self.get_clock().now().nanoseconds)
                    self._final_appearance_pending[job_key]=pending
                future,submitted,ros_before=pending
                if not future.done():
                    raise AppearancePending()
                result['descriptor'],compute_seconds=future.result()
                self._final_appearance_pending.pop(job_key,None)
                self._status('appearance_worker_timing',view_id=view.view_id,source_stamp_ns=view.stamp_ns,
                    compute_wall_sec=compute_seconds,queue_plus_compute_sec=time.monotonic()-submitted,
                    ros_before_ns=ros_before,ros_admission_ns=self.get_clock().now().nanoseconds)
                result['appearance_valid'] = True
                result['provenance']['appearance_model'] = 'facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056'
            except AppearanceUnavailable as exc:
                # A valid but poorly visible crop supplies no descriptor. It
                # must not poison worker health or become a successful match.
                result['provenance']['appearance_unavailable'] = str(exc)
                self._status('appearance_unavailable',reason=str(exc),view_id=view.view_id)
            except (RuntimeError, ValueError, TimeoutError, OSError) as exc:
                # Appearance infrastructure failure is visible; never disguise
                # it as a successful no-match or supply a fabricated vector.
                result['provenance']['appearance_error'] = str(exc)
                self._final_appearance_error = str(exc)
                self._status('appearance_error',reason=str(exc),view_id=view.view_id)
        elif mask is None:
            result['provenance']['appearance_unavailable'] = reason
        self._final_appearance_pending.pop((self.epoch,view.view_id,key),None)
        cache[key] = copy.deepcopy(result)
        return result

    def _final_before_catalog(self, view):
        """Check old support once using this admitted fresh synchronized view."""
        memory = self.memory.temporal_memory
        if memory is None:
            return
        if memory.epoch != self.epoch:
            memory.reset_epoch(self.epoch)
        key = (self.epoch,view.view_id)
        if key in self._final_vacancy_seen:
            return
        self._final_vacancy_seen.add(key)
        # Only bounded retained-frame keys are useful for deduplication.
        retained = {v.view_id for v in self.memory.views}
        self._final_vacancy_seen = {k for k in self._final_vacancy_seen if k[0]==self.epoch and k[1] in retained}
        payload = view.payload
        if not all(k in payload for k in ('depth_m','camera_to_odom','calibration','metadata')):
            return
        exposures=getattr(self, '_final_support_exposures', None)
        if exposures is None:
            self._final_support_exposures=exposures=OrderedDict()
        for vid in list(exposures):
            if exposures[vid]['epoch']!=self.epoch or view.stamp_ns-exposures[vid]['stamp_ns']>self.memory.max_age_ns:
                del exposures[vid]
        exposures[view.view_id]=dict(stamp_ns=view.stamp_ns,epoch=self.epoch,
            payload={k:payload[k] for k in ('depth_m','camera_to_odom','calibration')})
        # Retain at most 64 source exposures. Eviction leaves an explicit UNKNOWN
        # gap; it can never cause a fallback to a different source after matching.
        needed={self.memory.temporal_memory.observations[oid].view_id
                for o in memory.occurrences.values()
                for oid in (*o.original_support_ids,*o.motion_reference_ids.values())
                if oid in memory.observations}
        while len(exposures)>64:
            victim=next((vid for vid in exposures if vid not in needed),next(iter(exposures)))
            del exposures[victim]
        camera = payload['camera_to_odom']
        matrix = inverse_camera_matrix(camera)
        calibration = payload['calibration']
        for entity in list(memory.entities.values()):
            if entity.merged_into or entity.identity_status != 'accepted':
                continue
            state = memory.current(entity.entity_id)
            if state['map_epoch'] != self.epoch or view.stamp_ns <= state['stamp_ns']:
                continue
            capture=payload.get('metadata',{}).get('observation_capture') or {}
            need=(capture.get('owner') or {}).get('evidence_need') or {}
            owned_vacancy=(need.get('kind')=='vacancy' and need.get('old_entity_id')==entity.entity_id
                and need.get('old_occurrence_id')==state['occurrence_id'] and need.get('map_epoch')==self.epoch)
            result = memory.observe_vacancy(entity.entity_id,depth=payload['depth_m'],
                intrinsics=(calibration.fx,calibration.fy,calibration.cx,calibration.cy),
                odom_to_camera=matrix,stamp_ns=view.stamp_ns,
                depth_stamp_ns=payload['metadata'].get('depth_stamp_ns',0),view_id=view.view_id,
                camera_position=(view.x,view.y),epoch=self.epoch,
                pose_reliable=payload['metadata'].get('localization_source')=='aligned_depth',
                source_observation_id=need.get('source_observation_id') if owned_vacancy else None)
            if owned_vacancy:
                payload['association_evidence']=dict(need_id=need['need_id'],kind='vacancy',
                    view_id=view.view_id,stamp_ns=view.stamp_ns,request_id=capture.get('request_id'),
                    consumed=result.get('state')=='VACATED' and result.get('admitted') is True,gate_result=result)
            self._status('vacancy_observation',entity_id=entity.entity_id,
                         occurrence_id=state['occurrence_id'],view_id=view.view_id,evidence=result)

    def _final_association_consumption(self, view):
        capture=view.payload.get('metadata',{}).get('observation_capture') or {}
        need=(capture.get('owner') or {}).get('evidence_need') or {}
        if need.get('kind')!='comparable_view':return
        memory=self.memory.temporal_memory
        consumed=[]
        for event in reversed(memory.events):
            if event.get('entity_id') not in (need['candidate_entity_id'],need['old_entity_id']):continue
            partial=event.get('partial_motion') or {}
            for row in partial.get('views',[]):
                if row.get('view_id')==view.view_id and row.get('source_observation_id')==need['source_observation_id']:
                    consumed.append(dict(gate='motion',state=row.get('state'),reason=row.get('reason'),
                        observation_id=row.get('observation_id'),inliers=row.get('inliers')))
            for row in event.get('support_views',[]):
                if row.get('view_id')==view.view_id and row.get('source_observation_id')==need['source_observation_id']:
                    consumed.append(dict(gate='zero_motion',state=row['assessment']['state'],
                        observation_id=row['observation_id'],reason=row['assessment']['reason']))
            for assessment in event.get('assessments',[]):
                if assessment.get('old_entity_id')!=need['old_entity_id']:continue
                for row in assessment.get('views',[]):
                    if row.get('view_id')==view.view_id and row.get('observation_id') in assessment.get('supported_observation_ids',[]):
                        consumed.append(dict(gate='independent_appearance',state=row['state'],
                            observation_id=row['observation_id'],reason=row['reason']))
            if len(consumed)>=4:break
        view.payload['association_evidence']=dict(need_id=need['need_id'],kind=need['kind'],
            request_id=capture.get('request_id'),view_id=view.view_id,stamp_ns=view.stamp_ns,
            consumed=any(r['state'] in ('SUPPORTED','MOTION_SUPPORTED','STATIONARY_SUPPORTED') for r in consumed),gates=consumed[:4])

    def _final_association_sources(self):
        """Bounded raw support references for the currently requested vacancy views."""
        memory=self.memory.temporal_memory
        rows=[]
        for need in memory.association_needs():
            source=memory.observations.get(need['source_observation_id'])
            if source is None or not memory._source_eligible(source):continue
            rows.append(dict(need_id=need['need_id'],source_observation_id=source.observation_id,
                occurrence_id=need['old_occurrence_id'],map_epoch=source.epoch,
                odom_frame=source.provenance['odom_frame'],stamp_ns=source.stamp_ns,
                support_xyz=source.support_xyz,camera_position=source.camera_position))
        return rows[:64]

    def _final_snapshot(self):
        """Freeze one current map transform and project all current/old episodes."""
        from tb3_query.evidence_contract import (
            ConstraintEvidence, ObjectSnapshot, MemorySnapshot, HistoricalRelation, SUPPORTED, UNKNOWN)
        memory = self.memory.temporal_memory
        if self._final_appearance_error:
            raise ValueError('appearance model infrastructure unavailable: '+self._final_appearance_error)
        if memory is None:
            raise ValueError('temporal memory is required by final-project profile')
        if memory.epoch != self.epoch:
            memory.reset_epoch(self.epoch)
        frames = {v.payload.get('odom_frame','odom') for v in self.memory.views}
        if len(frames)>1:
            raise ValueError('mixed odometry source frames in semantic memory')
        projection = _geometry(self._current_projection(next(iter(frames),'odom')))
        # Frame timestamps alone do not alter geometry; quantization avoids
        # meaningless floating-point TF jitter invalidating every certificate.
        key = tuple(round(v,3) for v in (*vars(projection.translation).values(),*vars(projection.rotation).values()))
        old_projection = self._final_projection_geometry
        meaningful_change = old_projection is None
        if old_projection is not None:
            translation = math.dist(tuple(vars(projection.translation).values()),
                                    tuple(vars(old_projection.translation).values()))
            first,second = tuple(vars(projection.rotation).values()),tuple(vars(old_projection.rotation).values())
            dot = abs(sum(a*b for a,b in zip(first,second)) /
                      math.sqrt(sum(a*a for a in first)*sum(b*b for b in second)))
            angle = 2*math.acos(min(1.,dot))
            meaningful_change = translation >= .02 or angle >= .01
        if meaningful_change:
            if self._final_projection_key is not None:
                memory.map_correction()
            self._final_projection_key = key
            self._final_projection_geometry = projection
        projection = self._final_projection_geometry
        def endpoint(entity,occurrence,historical=False):
            point = transform_point(projection,Vector3(*occurrence.position,0.))
            attributes=[]
            images=[]
            for oid in occurrence.observation_ids:
                observation=memory.observations[oid]
                images.append(observation.view_id)
                color=observation.provenance.get('color_evidence')
                if color:
                    attributes.append(ConstraintEvidence('color',
                        SUPPORTED if color.get('state')=='SUPPORTED' else UNKNOWN,
                        observed=color.get('color') or '',entity_id=entity.entity_id,
                        occurrence_id=occurrence.occurrence_id,observation_ids=(oid,),
                        stamp_ns=observation.stamp_ns,map_epoch=observation.epoch,
                        memory_version=entity.evidence_version,geometry_version=occurrence.geometry_version,
                        source_kind='rgbd_palette',reason=color.get('reason','')))
            active = [self.memory.landmarks[a] for a in entity.aliases if a in self.memory.landmarks]
            confirmed = entity.confirmed if historical else bool(active and any(o.confirmed and not o.conflicted for o in active))
            return ObjectSnapshot(entity.entity_id,occurrence.occurrence_id,entity.category,(point.x,point.y),
                confirmed=confirmed,identity_status=('current_track_only' if
                    (entity.continuity_status=='ambiguous' or entity.identity_status=='unresolved')
                    and (not historical and memory.current_track_supported(entity) or entity.continuity_status=='ambiguous')
                    else entity.identity_status),
                location_status='current' if historical else occurrence.status,
                geometry_valid=bool(occurrence.support_xyz and occurrence.epoch==self.epoch),
                uncertainty_m=occurrence.uncertainty_m,attribute_evidence=tuple(attributes),
                aliases=tuple(entity.aliases),observation_ids=tuple(occurrence.observation_ids),image_ids=tuple(dict.fromkeys(images)),
                stamp_ns=occurrence.last_seen_ns,map_epoch=occurrence.epoch,evidence_version=entity.evidence_version,
                geometry_version=occurrence.geometry_version+memory.map_geometry_version,
                occurrence_version=occurrence.version)
        entities=[e for e in memory.entities.values() if not e.merged_into]
        objects=tuple(endpoint(e,memory.occurrences[e.current_occurrence_id]) for e in entities)
        ids=[e.entity_id for e in entities]
        history=[]
        for relation in memory.history_near(ids,ids,float(self.p.get('semantic_near_distance_m',1.5))):
            subject=memory.occurrences[relation['subject']['occurrence_id']]
            reference=memory.occurrences[relation['reference']['occurrence_id']]
            history.append(HistoricalRelation(endpoint(memory.entities[subject.entity_id],subject,True),
                endpoint(memory.entities[reference.entity_id],reference,True),relation['start_ns'],relation['end_ns'],
                distance_m=relation['distance_m'],uncertainty_m=relation['uncertainty_m'],
                version=relation['version'],observation_ids=tuple(relation['observation_ids'])))
        if not self.odoms:
            raise ValueError('current robot odometry unavailable for semantic snapshot')
        from .locateanything_node import stamp_ns
        if self.get_clock().now().nanoseconds-stamp_ns(self.odoms[-1])>self.p.get('sensor_max_age_sec',2.)*1e9:
            raise ValueError('current robot odometry is stale')
        robot=self.odoms[-1].pose.pose.position
        current_robot=transform_point(projection,Vector3(robot.x,robot.y,robot.z))
        return MemorySnapshot(objects,map_epoch=self.epoch,memory_version=memory.version,
            geometry_version=memory.map_geometry_version,stamp_ns=self.get_clock().now().nanoseconds,
            robot_position=(current_robot.x,current_robot.y),history=tuple(history),
            odom_projection=(projection.translation.x,projection.translation.y,projection.translation.z,
                projection.rotation.x,projection.rotation.y,projection.rotation.z,projection.rotation.w),
            odom_frame=next(iter(frames),'odom'),association_needs=memory.association_needs())
