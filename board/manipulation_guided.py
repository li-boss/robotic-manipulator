"""Nine-point guided candidate and whole-task backtracking, with original sweep checks."""
import math
import numpy as np

from manipulation_reference import reference_seed,validate_reference
from manipulation_ik import candidates,batch_fk,batch_matrices,ALIGNED_OFFSETS,FREE_GRASP_OFFSETS
HELD_OFFSETS=(0,)
ABOVE_PICK_LABELS=('到取物上方','张开夹爪并到取物上方')
from robot_model import COLLISION_MARGIN_DEG

RELEASE_HEIGHT_TOLERANCE_MM=3.   # 用户2026-12-15：释放时方块底面与“释放间隙”的高度差上限（水平仍按位置容差）
# 用户2026-12-18：方块与桶离底座距离相差较大时保持夹取倾角无法平放（实测绿/红/蓝规划未通过），
# 允许放置时夹爪沿臂平面多俯仰，方块释放倾斜不超过 PLACE_TILT_TOLERANCE_DEG；仍先尝试平放。
PLACE_TILT_TOLERANCE_DEG=12
PLACE_TILT_STEP_DEG=3


def release_check(cfg,released):
    """释放时方块位姿（米制4×4）→ 倾斜角、最低角离桌高度（毫米）、中心（毫米）。"""
    released=np.asarray(released,float);z=cfg['table_z_mm'];block=np.asarray(cfg['block_size_mm'],float)
    centre=released[:3,3]*1000
    tilt=math.degrees(math.acos(float(np.clip(released[2,2],-1,1))))
    half=block/2;corners=np.array([[a*half[0],b*half[1],c*half[2]] for a in(-1,1) for b in(-1,1) for c in(-1,1)])
    bottom=float((released[:3,:3]@corners.T)[2].min()+centre[2]-z)
    info=dict(tilt_deg=tilt,bottom_mm=bottom,centre_mm=centre.tolist())
    return info


def release_ok(cfg,released,dest):
    """平放（12-15原规则：中心位置/高度/方向）或倾斜≤PLACE_TILT_TOLERANCE_DEG（中心水平位置≤位置容差、
    最低角离桌在释放间隙±RELEASE_HEIGHT_TOLERANCE_MM）即可接受。dest 为放置点桌面坐标（毫米）。返回 (ok, info)。"""
    released=np.asarray(released,float);info=release_check(cfg,released)
    z=cfg['table_z_mm'];block=cfg['block_size_mm'];gap=cfg['release_gap_mm']
    desired=np.r_[dest,z+block[2]/2+gap];centre=np.asarray(info['centre_mm'])
    flat=(np.linalg.norm(centre-desired)<=cfg['max_position_error_mm'] and
          abs(centre[2]-desired[2])<=RELEASE_HEIGHT_TOLERANCE_MM and
          np.linalg.norm(released[:3,2]-[0,0,1])<=math.sin(math.radians(cfg['max_direction_error_deg'])))
    tilted=(np.linalg.norm(centre[:2]-np.asarray(dest,float))<=cfg['max_position_error_mm'] and
            info['tilt_deg']<=PLACE_TILT_TOLERANCE_DEG and abs(info['bottom_mm']-gap)<=RELEASE_HEIGHT_TOLERANCE_MM)
    info.update(flat=bool(flat))
    return bool(flat or tilted),info


class GuidedSearch:
    def __init__(self,cfg,arms,reference,progress=None):
        from manipulation_geometry import ManipulationRobot
        validate_reference(reference,cfg,arms)
        self.cfg,self.arms,self.reference,self.progress=cfg,arms,reference,progress
        self.robot=ManipulationRobot(cfg,arms)
        self.robot._batch_sweeps=True
        self.candidate_cache={};self.path_cache={};self.drop_cache={}
        self.decisions=[];self.chosen=[];self.stages=[]

    def tilts(self,reference,tilt_hint=None,force_tilt=False):
        pose,_=self.robot.fk(reference,False)
        reference_tilt=math.degrees(math.acos(float(np.clip(-pose[2,2],-1,1))))
        preferred=reference_tilt if tilt_hint is None else tilt_hint
        result=[]
        for value in ([tilt_hint] if force_tilt else [preferred,reference_tilt,45.,60.,30.,75.,15.,0.]):
            if value is not None and 0<=value<85 and not any(abs(value-t)<1e-7 for t in result):result.append(float(value))
        return result

    def options(self,xyz,yaw,tilt,reference,current,held_wrist):
        """夹持后（held_wrist）只用与方块边对齐的方向。取物阶段（用户2026-12-15）不再要求对齐：
        先给出对齐方块边的候选，全部用完仍未选中时，才在同一次搜索里继续给出偏转15°/30°/45°的候选，
        不重跑整个规划。夹爪闭合时方块会被带正，模型仍按方块实际朝向计算（未实测）。"""
        # 夹持后（held_wrist）手腕固定，要求的方向就是夹爪当前朝向（相对偏转0°）；
        # 90/180/270°需要转手腕，固定手腕时必然不满足，只求解0°（2026-12-15 提速，结果不变）。
        yield from self._sorted(xyz,yaw,tilt,reference,current,held_wrist,ALIGNED_OFFSETS if held_wrist is None else HELD_OFFSETS)
        if held_wrist is None:
            yield from self._sorted(xyz,yaw,tilt,reference,current,held_wrist,FREE_GRASP_OFFSETS)

    def _sorted(self,xyz,yaw,tilt,reference,current,held_wrist,offsets):
        key=(tuple(xyz),float(yaw),tilt,tuple(reference),held_wrist,offsets)
        if key not in self.candidate_cache:self.candidate_cache[key]=candidates(self.robot,xyz,yaw,tilt,reference,current,held_wrist,offsets)
        return sorted(self.candidate_cache[key],key=lambda c:(c['score']+.001*np.linalg.norm(np.asarray(c['q'])-current),c['q']))

    def precheck_place(self,located):
        self.located=located
        if located['task_mode']!='pick_place':return
        # Wider budgets include legal pose/height alternatives. Check their
        # placement feasibility lazily at each actual grasp candidate instead
        # of expanding the complete wrist/pitch Cartesian product up front.
        if self.cfg['max_position_error_mm']>=2:return
        xyz=[*located['destination_xy_mm'],self.cfg['table_z_mm']+self.cfg['transfer_height_mm']]
        source=reference_seed(self.reference,xyz[:2],'above');reference=source['angles']
        target_base=math.degrees(math.atan2(-xyz[0],xyz[1]))
        # Enumerate every possible wrist/pitch produced by this planner's grasp
        # candidates. A precheck must cover a superset of subsequent choices,
        # rather than rejecting a placement using one guessed grasp branch.
        pickup=[*located['xyz_mm'][:2],self.cfg['table_z_mm']+self.cfg['grasp_height_mm']]
        grasp=reference_seed(self.reference,pickup[:2],'grasp')['angles'];pairs=set()
        for tilt in self.tilts(grasp):
            for option in self.options(pickup,located['edge_yaw_deg'],tilt,grasp,grasp,None):
                pose,_=self.robot.fk(option['q'])
                actual=math.degrees(math.acos(float(np.clip(-pose[2,2],-1,1))))
                base=batch_matrices(self.robot,[option['q']])[0,1]
                base_yaw=math.degrees(math.atan2(base[1,0],base[0,0]))
                jaw=pose[:3,:3]@self.robot.jaw_axis
                relative_yaw=math.degrees(math.atan2(jaw[1],jaw[0]))-base_yaw
                pairs.add((option['q'][4],actual,relative_yaw))
        if not pairs:return  # Let the grasp stage explain its own failure.
        errors=[]
        for wrist,pitch,relative_yaw in sorted(pairs):
            yaw=relative_yaw+target_base
            for tilt in self.tilts(reference,pitch):
                if next(self.options(xyz,yaw,tilt,reference,reference,wrist),None) is not None:return
                diagnostic=self.robot._guided_ik_diagnostics.get((tuple(xyz),float(yaw),tilt,wrist),{})
                if diagnostic.get('min_position_error_mm') is not None:errors.append(diagnostic['min_position_error_mm'])
        detail=('；本次枚举整数候选的最小位置误差约'+str(round(min(errors),2))+'毫米' if errors else '')
        raise ValueError('放置点上方：九点引导的有限整数候选未满足位置/方向条件（当前逆解位置门槛'+str(self.cfg['max_position_error_mm'])+'毫米）'+detail)

    def grasp_endpoints(self,located,first=False):
        """取物点合法整数夹取终点（不含路径）；与move中夹取阶段的终点条件相同。first=True找到一个即返回。"""
        pickup=[*located['xyz_mm'][:2],self.cfg['table_z_mm']+self.cfg['grasp_height_mm']]
        reference=reference_seed(self.reference,pickup[:2],'grasp')['angles']
        margin=self.robot._cad_reach*math.radians(COLLISION_MARGIN_DEG);errors=[];passed=[]
        # 提速（2026-12-15）：放置是否可行主要取决于夹持时的手腕角与倾角。first=True 时先给每种
        # (手腕角, 倾角) 只检查一个代表，其余推迟到最后按原顺序检查；全部终点最终都会检查，
        # 是否存在可行终点的结论不变，只是更早找到（例：某次黄色由828次放置检查降到几十次）。
        self.feasible_grasp=None
        def check(option,end,pose):
            if located['task_mode']=='pick_place' and not self.drop_feasible(end,pose,margin):
                errors.append('该抓取姿态不能在放置点保持方块方向下降');return False
            passed.append(end)
            if self.feasible_grasp is None:self.feasible_grasp=option
            return True
        tilts=self.tilts(reference);yaw=located['edge_yaw_deg']
        # first=True（快速预检）时先查对齐方块边的候选（全部倾角），再查偏转候选；每段内每种
        # (手腕角, 倾角)先查一个代表，其余推迟到该段末尾按原顺序检查。全部终点最终都会检查，
        # 是否存在可行终点的结论与原顺序相同（2026-12-15 提速）。
        phases=[ALIGNED_OFFSETS,FREE_GRASP_OFFSETS] if first else [None]
        for offsets in phases:
            deferred=[];seen=set()
            for tilt in tilts:
                stream=(self.options(pickup,yaw,tilt,reference,reference,None) if offsets is None else
                        self._sorted(pickup,yaw,tilt,reference,reference,None,offsets))
                for option in stream:
                    end=option['q']
                    try:self.robot.collision(end,None,margin)
                    except ValueError as exc:errors.append(str(exc));continue
                    pose,_=self.robot.fk(end)
                    if not self.cfg['table_z_mm']<pose[2,3]*1000<self.cfg['table_z_mm']+self.cfg['block_size_mm'][2]:
                        errors.append('模型夹持中心不在方块高度内');continue
                    group=(int(end[4]),round(math.degrees(math.acos(float(np.clip(-pose[2,2],-1,1))))))
                    if first and group in seen:deferred.append((option,end,pose));continue
                    seen.add(group)
                    if check(option,end,pose) and first:return passed,errors
            for option,end,pose in deferred:
                if check(option,end,pose):return passed,errors
        return passed,errors

    def precheck_grasp(self,located):
        """快速拒绝：没有任何夹取终点能通过时，不再对前后阶段做回溯搜索。

        这是move中夹取阶段条件的子集检查（同一缓存候选、同一碰撞与高度判据），
        只能提前得出“必然失败”，不会放行move本身不放行的计划。"""
        passed,errors=self.grasp_endpoints(located,first=True)
        if passed:return
        r=float(np.linalg.norm(located['xyz_mm'][:2]))
        if '该抓取姿态不能在放置点保持方块方向下降' in errors:
            reason=f'取物点可以夹取，但按各可行夹持方向都无法在所选放置点放下方块（平放或倾斜不超过{PLACE_TILT_TOLERANCE_DEG}°均不可行）；方块与放置点离底座的距离相差太大，请把两者放得离底座距离相近'
        elif errors:reason='所有夹取姿态均不满足：'+errors[-1]
        else:reason='该距离没有满足位置、方向和关节范围的整数夹取姿态'
        raise ValueError(f'接近抓取：取物点距底座约{r:.0f}毫米，{reason}（快速预检，未进行路径搜索）')

    def drop_choice(self,end,pose):
        """夹取后实际采用的放置目标（与预检同一结果；平放优先，否则最小俯仰偏差）。"""
        choice=self.drop_feasible(end,pose,self.robot._cad_reach*math.radians(COLLISION_MARGIN_DEG))
        self.drop_hint=None if choice is None else choice['option']
        return choice

    def drop_feasible(self,end,pose,margin):
        # 同一次搜索内放置可行性只取决于夹取终点；预检与正式搜索共用结果（2026-12-15 提速，结果不变）。
        key=(tuple(end),margin)
        if key not in self.drop_cache:self.drop_cache[key]=self._drop_feasible(end,pose,margin)
        return self.drop_cache[key]

    def drop_variants(self,end,pose):
        """保持夹持方向的放置目标（delta=0）在前，其后夹爪沿臂平面多俯仰±1…PLACE_TILT_TOLERANCE_DEG（用户12-18）。"""
        from robot_model import rotation
        goal=self.drop_goal(end,pose);yield dict(goal,delta=0)
        dest=np.asarray(self.located['destination_xy_mm'],float);d=dest/max(np.linalg.norm(dest),1e-9)
        axis=[-d[1],d[0],0.];att=goal['attachment']
        # 提速（用户12-18实测蓝色规划超时）：只朝有用的方向俯仰——放置点比取物点离底座近时夹爪需更竖直（正），
        # 远时更倾斜（负）；按 PLACE_TILT_STEP_DEG 步进到上限。
        sign=1 if np.linalg.norm(dest)<np.linalg.norm(self.located['xyz_mm'][:2]) else -1
        for delta in (sign*v for v in range(PLACE_TILT_STEP_DEG,PLACE_TILT_TOLERANCE_DEG+1,PLACE_TILT_STEP_DEG)):
            o=rotation(axis,math.radians(delta))@np.asarray(goal['orientation'])
            xyz=np.asarray(goal['desired'])-o@att[:3,3]*1000
            jaw=o@self.robot.jaw_axis
            yield dict(goal,xyz=xyz.tolist(),yaw=math.degrees(math.atan2(jaw[1],jaw[0])),
                tilt=math.degrees(math.acos(float(np.clip(-o[2,2],-1,1)))),orientation=o.tolist(),delta=delta)

    def _drop_feasible(self,end,pose,margin):
        located=self.located
        drop_reference=reference_seed(self.reference,located['destination_xy_mm'],'grasp')['angles']
        for goal in self.drop_variants(end,pose):
            for drop_option in self.options(goal['xyz'],goal['yaw'],goal['tilt'],drop_reference,end,end[4]):
                try:self.robot.collision(drop_option['q'],goal['attachment'],margin)
                except ValueError:continue
                released=self.robot.fk(drop_option['q'])[0]@goal['attachment']
                if release_ok(self.cfg,released,located['destination_xy_mm'])[0]:
                    return dict(xyz=goal['xyz'],tilt=goal['tilt'],delta=goal['delta'],option=drop_option)
        return None

    def begin(self,decisions):
        self.decisions=decisions;self.chosen=[];self.stages=[]

    def drop_goal(self,angles,pose=None):
        """Place the attached block at the requested point, compensating the
        actual grasp offset rather than assuming a perfect zero-error grasp."""
        from robot_model import transform,rotation
        if pose is None:pose=self.robot.fk(angles)[0]
        located=self.located;block=self.cfg['block_size_mm'];z=self.cfg['table_z_mm']
        source=np.r_[located['xyz_mm'][:2],z+block[2]/2]
        initial=transform(source/1000,[0,0,math.radians(located['edge_yaw_deg'])])
        attachment=np.linalg.inv(pose)@initial
        base=batch_matrices(self.robot,[angles])[0,1]
        base_yaw=math.atan2(base[1,0],base[0,0])
        dest=located['destination_xy_mm'];desired=np.r_[dest,z+block[2]/2+self.cfg['release_gap_mm']]
        next_base=math.atan2(-dest[0],dest[1])
        for _ in range(4):
            orientation=rotation([0,0,1],next_base-base_yaw)@pose[:3,:3]
            xyz=desired-orientation@attachment[:3,3]*1000
            next_base=math.atan2(-xyz[0],xyz[1])
        jaw=orientation@self.robot.jaw_axis
        return dict(xyz=xyz.tolist(),yaw=math.degrees(math.atan2(jaw[1],jaw[0])),
            tilt=math.degrees(math.acos(float(np.clip(-orientation[2,2],-1,1)))),attachment=attachment,
            orientation=orientation.tolist(),desired=desired.tolist())

    def move(self,label,xyz,current,yaw,carried,held_wrist=None,tilt_hint=None,force_tilt=False):
        index=len(self.chosen);wanted=self.decisions[index] if index<len(self.decisions) else 0
        stage='grasp' if label in ('接近抓取','下降放置') else 'above'
        reference_xy=self.located['destination_xy_mm'] if label=='下降放置' and hasattr(self,'located') else xyz[:2]
        source=reference_seed(self.reference,reference_xy,stage);reference=source['angles']
        tilts=self.tilts(reference,tilt_hint,force_tilt)
        margin=self.robot._cad_reach*math.radians(COLLISION_MARGIN_DEG)
        self.robot.collision(current,carried,margin)
        errors=[];available=0;seen=set()
        def streams():
            # 接近抓取：先完整检查快速预检已找到的可行夹取终点（碰撞、高度、放置、路径全部照常），
            # 不通过再按原优先顺序搜索。避免按倾角逐个穷举数百个不能放置的终点（2026-12-15 提速）。
            hint=getattr(self,'feasible_grasp',None)
            if hint is not None and label=='接近抓取':yield hint['tilt'],iter([hint])
            # 用户12-18实测红色：下降放置按另一组参考重新求解时候选与预检不同、全部近桌面。先完整检查预检已验证的放置终点。
            drop_hint=getattr(self,'drop_hint',None)
            if drop_hint is not None and label=='下降放置':yield drop_hint['tilt'],iter([drop_hint])
            if hint is not None and label in ABOVE_PICK_LABELS and held_wrist is None:
                # 用户2026-12-15实测：取物上方与接近抓取各自选方向，曾相差约90°（手腕165°→249°），
                # 连续运动时夹爪张开着边下降边转，碰歪方块未夹到。取物上方先用与夹取终点相同的手腕
                # 和夹爪朝向，使下降段只上下移动；这些候选同样完整检查，全部不通过才按原方式选择。
                pose,_=self.robot.fk(hint['q']);jaw=pose[:3,:3]@self.robot.jaw_axis
                jaw_yaw=math.degrees(math.atan2(jaw[1],jaw[0]))
                for value in tilts:
                    yield value,self._sorted(xyz,jaw_yaw,value,reference,current,int(hint['q'][4]),HELD_OFFSETS)
            for tilt in tilts:
                if self.progress:self.progress('九点参考：'+label+'，求解 '+str(round(tilt,1))+'° 候选')
                yield tilt,self.options(xyz,yaw,tilt,reference,current,held_wrist)
        for tilt,options in streams():
            for option in options:
                end=option['q']
                if tuple(end) in seen:continue
                seen.add(tuple(end))
                try:self.robot.collision(end,carried,margin)
                except ValueError as exc:errors.append(str(exc));continue
                pose,_=self.robot.fk(end)
                if label=='下降放置' and carried is not None and hasattr(self,'located'):
                    # 用户2026-12-15：释放高度单独限制；用户2026-12-18：允许方块倾斜≤PLACE_TILT_TOLERANCE_DEG（按最低角算高度）。
                    ok,info=release_ok(self.cfg,pose@np.asarray(carried),self.located['destination_xy_mm'])
                    if not ok:
                        errors.append(f'释放时方块倾斜{info["tilt_deg"]:.1f}°、最低角离桌约{info["bottom_mm"]:.1f}毫米，超出放置容差');continue
                if label=='接近抓取':
                    if not self.cfg['table_z_mm']<pose[2,3]*1000<self.cfg['table_z_mm']+self.cfg['block_size_mm'][2]:
                        errors.append('模型夹持中心不在方块高度内');continue
                    located=getattr(self,'located',None)
                    if located and located['task_mode']=='pick_place' and not self.drop_feasible(end,pose,margin):
                        errors.append('该抓取姿态不能在放置点保持方块方向下降');continue
                path_key=(tuple(current),tuple(end),None if carried is None else tuple(np.asarray(carried).ravel()))
                if path_key not in self.path_cache:
                    if self.progress:self.progress('九点参考：'+label+'，验证同步扫掠路径')
                    try:self.path_cache[path_key]=self.robot.grouped_transition(current,end,carried)
                    except ValueError as exc:self.path_cache[path_key]=str(exc)
                commands=self.path_cache[path_key]
                if isinstance(commands,str):errors.append(commands);continue
                if available<wanted:available+=1;continue
                self.chosen.append(available)
                pose,_=self.robot.fk(end);actual_tilt=math.degrees(math.acos(float(np.clip(-pose[2,2],-1,1))))
                self.stages.append(dict(label=label,source=source,tilt_deg=actual_tilt,requested_tilt_deg=tilt,angles=end,position_error_mm=option['error_mm']))
                return commands,end,actual_tilt
        incompatible='该抓取姿态不能在放置点保持方块方向下降'
        if label=='接近抓取' and incompatible in errors:
            reason=f'取物点可以夹取，但按各可行夹持方向都无法在所选放置点放下方块（平放或倾斜不超过{PLACE_TILT_TOLERANCE_DEG}°均不可行）；方块与放置点离底座的距离相差太大，请把两者放得离底座距离相近'
        elif errors:reason=errors[-1]
        else:
            values=[d['min_position_error_mm'] for key,d in getattr(self.robot,'_guided_ik_diagnostics',{}).items()
                    if key[0]==tuple(xyz) and d.get('min_position_error_mm') is not None]
            reason='有限候选未满足位置、方向、整数角度及配置范围（位置容差'+str(self.cfg['max_position_error_mm'])+'毫米，方向容差'+str(self.cfg['max_direction_error_deg'])+'度）'
            if values:reason+='；本次整数候选最小位置误差约'+str(round(min(values),2))+'毫米'
        raise ValueError(label+'：九点引导候选未通过；'+reason)

    def summary(self):
        return dict(schema='nine_point_guided_v1',version=self.reference['version'],sample_count=9,
            baseline_frame_id=self.reference['baseline_frame_id'],
            cards_sha256=self.reference['source_cards_sha256'],states_sha256=self.reference['source_states_sha256'],
            coordinate_source='旧九点真实观察姿态 + 当前相机标定 + 方块顶面平面',
            source_type='user_report',stages=self.stages,
            position_tolerance_mm=self.cfg['max_position_error_mm'],
            note='九点只作初值/分支参考；全部目标重新计算和检查，未替代真实抓放验收')


def build_guided(cfg,arms,target,require_path,reference,progress=None):
    from manipulation_geometry import _build_plan,locate,readiness
    ready=readiness(cfg,arms,require_path)
    if not ready['ready']:raise ValueError('；'.join(x['reason'] for x in ready['issues']))
    from manipulation_geometry import check_reach
    check_reach(cfg,arms,locate(cfg,target))
    search=GuidedSearch(cfg,arms,reference,progress);decisions=[];last=None
    if progress:progress('九点参考：预检放置点的整数角度可达候选')
    located=locate(cfg,target)
    search.precheck_place(located)
    search.located=located
    if progress:progress('九点参考：快速预检取物点的合法夹取姿态')
    search.precheck_grasp(located)
    for attempt in range(32):
        search.begin(decisions)
        try:
            plan=_build_plan(cfg,arms,target,require_path,0,progress,guided=search)
            plan['reference']=search.summary()
            return plan
        except ValueError as exc:
            last=exc
            if not search.chosen:break
            decisions=search.chosen.copy();decisions[-1]+=1
            if progress:progress('九点参考：后续阶段未通过，回退到上一合法候选（'+str(attempt+1)+'）')
    raise ValueError('九点引导的有限完整计划未通过：'+str(last))
