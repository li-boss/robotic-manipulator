/* 应用页：3D 姿态、模式开启、手动调整。
   开启模式与 /modes 页规则相同：先预览本次会话全部限制，勾选确认并点击“开启模式”，才授权该会话内的有限次数动作。
   开启后请求 Mac 上的电脑端启动器启动对应程序；启动器只能启动/停止四个固定程序，本身不能让机械臂运动。
   手动调整：回车或“确定”即该次单关节移动；姿态按钮即该次六步调整。任何请求出错都不重发。 */
(()=>{'use strict';
const $=id=>document.getElementById(id);
const HELPER=new URLSearchParams(location.search).get('helper')||'http://192.168.137.101:8096';
const KIND_NAMES={block_grasp:'方块识别抓取',gesture_dance:'表情手势跳舞',voice_control:'语音控制',block_sort:'方块分类'};
const OFFER_MS=120000;
let control=null,modes=null,helper=null,offer=null,offerAt=0,kind='block_grasp',pending=false,starting=false,lastReadKey='',lastReadAt=null,statesKey=null;

async function api(path,body,ms=15000){const r=await fetch(path,{cache:'no-store',signal:AbortSignal.timeout(ms),...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});const data=await r.json();if(!r.ok)throw Error(data.error||'服务错误');return data;}
async function post(path,body={},ms){if(!control)throw Error('控制服务尚未连接');return api(path,{...body,csrf:control.csrf},ms);}
async function helperCall(path,body){const r=await fetch(HELPER+path,{cache:'no-store',signal:AbortSignal.timeout(body?15000:3000),...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});const data=await r.json();if(!r.ok)throw Error(data.error||'电脑端启动器出错');return data;}
const requestId=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const notice=t=>{$('aNotice').textContent=t;};
const clock=sec=>Math.floor(sec/60)+' 分 '+String(sec%60).padStart(2,'0')+' 秒';

/* ---------------- 3D ---------------- */
const viewer=window.arm3d.create($('a3d'));
if(!viewer.ok)$('a3dInfo').textContent=viewer.error;
else api('/app/model').then(m=>viewer.load(m,(done,total)=>{$('a3dInfo').textContent='正在加载模型 '+done+' / '+total+'…';})).then(()=>{$('a3dInfo').textContent='CAD 外形 · 仅供显示';render3d();}).catch(e=>{$('a3dInfo').textContent='3D 模型不可用：'+e.message;});
for(let i=1;i<=6;i++){const d=document.createElement('div');d.innerHTML='<small>'+(i===6?'6 夹爪':i+' 号')+'</small><b id="aAng'+i+'">—</b><span id="aCmd'+i+'"></span>';$('aAngles').append(d);}
function readingsOf(rows){return [1,2,3,4,5,6].map(i=>{const r=(rows||[]).find(x=>x.id===i);return r&&r.read_ok&&Number.isFinite(r.angle)?r.angle:null;});}
/* 姿态估计：开发板在每次下发前记录目标、开始时间与用时（control.motion）。
   页面按开发板时钟换算开始时刻，在该用时内线性插值，使 3D 与实机同步运动；停下后有新读数就以读数为准。
   这是按指令推算的显示，不是实时测量。 */
let est=null,seg=null,lastSeq=null,clockOffset=0,raf=0,estSource='none';
const full5=a=>a&&a.slice(0,5).every(Number.isFinite)?a.slice(0,5):null;
function frame(){raf=0;if(!seg)return;const k=Math.min(1,Math.max(0,(Date.now()-seg.t0)/seg.dur));
  est=seg.from.map((v,i)=>v+(seg.to[i]-v)*k);if(k>=1)seg=null;else raf=requestAnimationFrame(frame);paint();}
function paint(){
  if(!control)return;
  const readings=readingsOf(control.joints),cmd=full5([1,2,3,4,5].map(i=>control.commanded?.[String(i)]));
  const target=seg?seg.to:cmd,ghost=est&&target&&target.some((v,i)=>Math.abs(v-est[i])>1)?target:null;
  if(viewer.ok)viewer.show(est,ghost);
  $('aSolidLabel').textContent=seg?'推算姿态（运动中）':estSource==='reading'?'最近读数':'按已发送目标';
  $('aStamp').textContent=seg?'按下发时间与用时推算，约 '+Math.max(0,Math.ceil((seg.t0+seg.dur-Date.now())/100)/10).toFixed(1)+' 秒后到位'
    :estSource==='reading'?'读数时间：'+(lastReadAt?new Date(lastReadAt).toLocaleTimeString():'页面打开前')
    :estSource==='commanded'?'没有新读数，按已发送目标显示':'还没有读数，点“读取当前姿态”';
}
function render3d(){
  if(!control)return;
  if(Number.isFinite(control.server_time))clockOffset=Date.now()-control.server_time*1000;
  const readings=readingsOf(control.joints),r5=full5(readings),cmd=[1,2,3,4,5,6].map(i=>{const v=control.commanded?.[String(i)];return Number.isFinite(v)?v:null;});
  const key=JSON.stringify(control.joints||[]),newReading=key!==lastReadKey&&!!r5;
  if(key!==lastReadKey){if(lastReadKey&&readings.some(v=>v!==null))lastReadAt=Date.now();lastReadKey=key;}
  const m=control.motion;
  if(m&&m.seq!==lastSeq){
    const first=lastSeq===null;lastSeq=m.seq;
    const t0=m.at*1000+clockOffset,dur=Math.max(1,m.motion_ms);
    const base=(est||r5||full5(cmd)||[90,90,90,90,90]).slice(),to=base.slice();
    for(const[j,v]of Object.entries(m.targets))if(j<=5)to[j-1]=v;
    if(first&&Date.now()>=t0+dur){est=est||r5||full5(cmd);estSource=r5?'reading':'commanded';}
    else{seg={from:seg?est.slice():base,to,t0,dur};estSource='motion';if(!raf)raf=requestAnimationFrame(frame);}
  }
  if(!seg&&!control.busy&&newReading){est=r5.slice();estSource='reading';}
  if(!est){est=r5||full5(cmd);estSource=r5?'reading':est?'commanded':'none';}
  if(!seg&&estSource==='motion')estSource='commanded';
  for(let i=1;i<=6;i++){$('aAng'+i).textContent=readings[i-1]===null?'—':readings[i-1]+'°';$('aCmd'+i).textContent=cmd[i-1]===null?'':'→ '+cmd[i-1]+'°';}
  paint();
}

/* ---------------- 摄像头 ---------------- */
let streaming=false;
async function camera(){try{const s=await api('/status');$('aCamState').textContent=s.connected?s.resolution.join(' × '):'未连接';
  if(s.connected){if(!streaming){$('aVideo').src='/stream.mjpg?t='+Date.now();streaming=true;}$('aVideo').hidden=false;$('aCamError').hidden=true;}
  else{streaming=false;$('aVideo').hidden=true;$('aCamError').hidden=false;$('aCamError').textContent=s.message;}}
 catch(e){$('aCamError').hidden=false;$('aCamError').textContent='摄像头连接中断';}finally{setTimeout(camera,1500);}}
$('aVideo').onerror=()=>{streaming=false;};

/* ---------------- 控制状态 ---------------- */
const JOB_WORDS={running:'运动中',completed:'上次任务已完成',failed:'上次任务失败',stopped:'上次任务已停止',unknown:'上次结果待核对'};
function renderControl(){
  const m=$('aMode');m.textContent=control.mode==='real'?(control.hardware_ready?'实机':'实机 · 未就绪'):'模拟（不驱动设备）';m.className='pill '+(control.mode==='real'?(control.hardware_ready?'real':'bad'):'sim');
  const j=control.job,b=$('aJob');b.textContent=control.busy?'运动中':j?(JOB_WORDS[j.status]||j.status):'空闲';b.className='pill '+(control.busy?'busy':j?.status==='failed'?'bad':'ok');
  render3d();renderManual();lock();
}
// 运动中每 0.25 秒查询一次，以便尽快看到下一段指令；空闲时每秒一次。只读状态，不访问舵机。
async function pollControl(){try{control=await api('/control/status');renderControl();}catch(e){$('aMode').textContent='控制连接中断';$('aMode').className='pill bad';}finally{setTimeout(pollControl,control?.busy?250:1000);}}

/* ---------------- 模式表单 ---------------- */
const KINDS=['block_grasp','gesture_dance','voice_control','block_sort'];
function setKind(k){kind=k;for(const n of KINDS){$('aTab-'+n).setAttribute('aria-pressed',String(n===k));$('aForm-'+n).hidden=n!==k;}clearOffer();}
for(const n of KINDS)$('aTab-'+n).onclick=()=>setKind(n);
function clearOffer(){offer=null;$('aOffer').hidden=true;$('aConfirm').checked=false;$('aArm').disabled=true;}
for(const node of document.querySelectorAll('#aModes input,#aModes select'))if(node.id!=='aConfirm')node.addEventListener('input',clearOffer);
$('vGrasp').onchange=()=>{$('vGraspRow').hidden=!$('vGrasp').checked;clearOffer();};
$('vSort').onchange=()=>{$('vSortRow').hidden=!$('vSort').checked;clearOffer();};
$('bTask').onchange=()=>{const p=$('bTask').value==='pickup';$('bMax').disabled=$('bDest').disabled=p;clearOffer();};
$('vTask').onchange=()=>{$('vDest').disabled=$('vTask').value==='pickup';clearOffer();};
function fill(id,items,guess){const node=$(id),old=node.value;node.replaceChildren(...items.map(([v,t])=>{const o=document.createElement('option');o.value=v;o.textContent=t;return o;}));
  if(items.some(([v])=>v===old))node.value=old;else if(guess){const g=items.find(([,t])=>guess.test(t));if(g)node.value=g[0];}}
function params(){
  const n=id=>Number($(id).value);
  if(kind==='block_grasp')return{kind,task_mode:$('bTask').value,destination:$('bDest').value||null,max_actions:n('bMax'),min_score:n('bScore'),expires_minutes:n('bExpires')};
  if(kind==='block_sort')return{kind,observe_state_id:$('sObserve').value,near_state_id:$('sNear').value||null,scan_angles:$('sAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),near_scan_angles:$('sNearAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),scan_motion_ms:n('sMs'),max_actions:n('sMax'),min_score:n('sScore'),expires_minutes:n('sExpires'),scan_only:$('sScanOnly').checked};
  if(kind==='gesture_dance')return{kind,base_state_id:$('dBase').value,routines:[...document.querySelectorAll('#dRoutines input:checked')].map(c=>c.value),max_actions:n('dMax'),cooldown_s:n('dCool'),expires_minutes:n('dExpires')};
  const g=$('vGrasp').checked;
  return{kind,vertical_state_id:$('vVertical').value,observe_state_id:$('vObserve').value,servo_motion_ms:n('vServoMs'),max_actions:n('vMax'),cooldown_s:n('vCool'),expires_minutes:n('vExpires'),grasp_enabled:g,
    ...(g?{task_mode:$('vTask').value,destination:$('vDest').value||null,min_score:n('vScore')}:{}),sort_enabled:$('vSort').checked,
    ...($('vSort').checked?{sort_near_state_id:$('vSortNear').value||null,sort_scan_angles:$('vSortAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),sort_near_scan_angles:$('vSortNearAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),sort_scan_motion_ms:n('vSortMs'),sort_min_score:n('vSortScore')}:{})};
}
function stepsTable(r){let h='<table><tr><th>#</th><th>步骤</th><th>关节目标</th><th>用时</th></tr>';r.steps.forEach((s,i)=>{h+='<tr><td>'+(i+1)+'</td><td>'+esc(s.label)+'</td><td>'+s.joints.map(([j,a])=>j+'号→'+a+'°').join('，')+'</td><td>'+s.motion_ms+'+'+s.settle_ms+' ms</td></tr>';});return h+'</table>';}
function sortDesc(p){let h='';const sc=p.scan,o=p.observe_state;
    if(p.scan_only)h+='<p><b>只扫描模式：扫完只保存画面和关节读数（用于标定），不识别方块、不分类，不需要电脑端程序。</b></p>';
    h+='<p>扫描姿态：'+sc.views.map(v=>esc(v.name)+'（'+v.angles.join(', ')+'°；1号扫描 '+(v.scan_angles||sc.angles).join('、')+'°）').join('、')+'。每个姿态先按姿态按钮逐关节到位（已在1°内的跳过；同姿态按钮，不做碰撞检查），再只转 1 号扫描；扫完回到'+esc(o.name)+'。</p><h3>每次扫描的全部动作（共 '+sc.steps.length+' 步，拍 '+sc.steps.filter(s=>s.capture).length+' 帧）</h3>'+stepsTable(sc)
      +'<p>模型碰撞检查：'+(sc.collision.views||[sc.collision]).map(c=>(c.view?esc(c.view)+'：':'')+(c.checked?(c.ok?'1号 '+c.range.join('～')+'° 整段转动通过':(c.advisory?'⚠ 模型未通过：':'')+esc(c.error)):esc(c.note))).join('；')+'（模型估计，未实测）'+'</p><p>垃圾桶：'+p.bins.map(b=>b.name+'→'+b.id+'号').join('，')+' · 方块置信度下限 '+p.min_score+'</p>';
  return h;}
function describe(p){
  let h='<p><b>'+(control?.mode==='real'?'实机':'模拟')+'</b> · 有效期 '+p.expires_minutes+' 分钟 · 最多 '+p.max_actions+' 次</p>';
  const grasp=g=>'任务：'+(g.task_mode==='pickup'?'只夹取并抬升（结束保持夹持）':'夹取并放到固定点“'+esc(g.destination)+'”（'+g.destination_xy_mm.map(v=>v.toFixed(1)).join(', ')+' mm），放置后撤离')+' · 置信度下限 '+g.min_score;
  if(p.kind==='block_grasp')h+='<p>'+grasp(p)+'</p>';
  else if(p.kind==='block_sort')h+=sortDesc(p);
  else if(p.kind==='voice_control'){
    h+='<h3>姿态（按姿态按钮顺序逐关节）</h3><table><tr><th>语音</th><th>姿态按钮</th><th>六关节目标</th><th>顺序</th><th>每关节用时</th></tr>';
    for(const[k,label]of[['vertical','回到竖直姿态'],['observe','回到观察姿态']]){const st=p.poses[k];h+='<tr><td>'+label+'</td><td>'+esc(st.name)+'</td><td>'+st.angles.join(', ')+'°</td><td>'+st.order.join('→')+'</td><td>'+st.motion_ms+' ms</td></tr>';}
    h+='</table><h3>N号舵机转到X度</h3><p>每次只转说出的一个舵机，用时 '+p.servo.motion_ms+'+'+p.servo.settle_ms+' ms；角度须为整数且在范围内（超出直接拒绝，不截断）：'+Object.entries(p.servo.limits).map(([j,[a,b]])=>j+'号 '+a+'～'+b+'°').join('，')+'</p>';
    h+='<h3>抓方块</h3><p>'+(p.grasp?grasp(p.grasp)+'。每说一次做一次完整的冻结→识别→规划→执行，不自动重试':'本会话不允许语音抓方块')+'</p>';
    h+='<h3>垃圾分拣</h3>'+(p.sort?'<p>每说一次“垃圾分拣”做一次完整扫描并自动分类（计入本会话1次），不自动重试。</p>'+sortDesc(p.sort)+'<p class="muted">'+esc(p.sort.conditions)+'</p>':'<p>本会话不允许语音垃圾分拣</p>');
    h+='<h3>跳舞（语音或表情/手势识别触发；起始姿态：'+esc(p.base_state.name)+'，两次间隔 ≥ '+p.cooldown_s+' 秒）</h3>';
    for(const r of Object.values(p.routines))h+='<details><summary>'+esc(r.name)+'：'+esc(r.label)+' · '+r.steps.length+' 步 · 约 '+(r.duration_ms/1000).toFixed(1)+' 秒（展开看全部目标）</summary>'+stepsTable(r)+'</details>';
  }else{
    h+='<p>起始姿态：'+esc(p.base_state.name)+'（'+p.base_state.angles.join(', ')+'°，顺序 '+p.base_state.order.join('→')+'）· 两次间隔 ≥ '+p.cooldown_s+' 秒</p>';
    for(const r of Object.values(p.routines))h+='<details><summary>'+esc(r.name)+'：'+esc(r.label)+' · '+r.steps.length+' 步 · 约 '+(r.duration_ms/1000).toFixed(1)+' 秒（展开看全部目标）</summary>'+stepsTable(r)+'</details>';
  }
  return h+'<p class="muted">'+esc(p.conditions)+'</p>';
}
$('aPreview').onclick=async()=>{if(pending)return;pending=true;clearOffer();notice('');
  try{offer=await post('/modes/preview',params());offerAt=Date.now();$('aOfferBody').innerHTML=describe(offer.plan);
    $('aConfirmText').textContent=kind==='voice_control'?'我已核对以上全部参数和现场空间，同意在本会话内由语音命令（及其开启的表情/手势识别）触发以上有限次数的动作'
      :'我已核对以上全部参数和现场空间，同意在本会话内由电脑端识别结果触发以上有限次数的动作';
    $('aOffer').hidden=false;$('aOffer').scrollIntoView({behavior:'smooth',block:'nearest'});}
  catch(e){notice('无法生成：'+e.message);}finally{pending=false;lock();}};
$('aConfirm').onchange=lock;$('aCancel').onclick=clearOffer;
setInterval(()=>{if(!offer)return;const left=Math.ceil((OFFER_MS-(Date.now()-offerAt))/1000);
  $('aOfferLeft').textContent=left>0?'预览 '+left+' 秒内有效':'预览已过期，请重新查看限制';lock();},1000);
$('aArm').onclick=async()=>{
  if(!offer||!$('aConfirm').checked||Date.now()-offerAt>=OFFER_MS||pending)return;
  const token=offer.token,k=offer.plan.kind,offer_scan_only=!!offer.plan.scan_only;clearOffer();pending=true;lock();
  try{
    // 先停掉别的电脑端程序：它们退出时会请求结束会话，必须在开启新会话之前完成。
    for(const[name,p]of Object.entries(helper?.programs||{}))if(p.running&&name!==k)await helperCall('/stop',{program:name});
    await post('/modes/arm',{token,confirmed:true});
    if(offer_scan_only){notice('只扫描模式已开启：不需要电脑端程序，点“开始分类扫描”即开始扫描。');await refreshModes();return;}
    try{await helperCall('/start',{program:k});notice('模式已开启，电脑端程序已启动。');}
    catch(e){notice('模式已开启，但电脑端程序没有启动（'+e.message+'）。请在 Mac 上双击“打开电脑端启动器.command”，再点“启动电脑端程序”。');}
    await refreshModes();
  }catch(e){notice('未开启：'+e.message);}finally{pending=false;lock();}
};

/* ---------------- 会话 ---------------- */
const STAGES={waiting_pc:'等待电脑端程序',freezing:'冻结画面',frozen:'识别中',planning:'规划路径',scanning:'机械臂转动扫描中',scanned:'电脑端识别方块中',locating:'开发板识别垃圾桶并换算位置',sorting:'逐个夹取放到对应垃圾桶'};
const CN={red:'红',yellow:'黄',blue:'蓝',green:'绿'},HUE={red:'#d93636',yellow:'#e7b416',blue:'#2f6fd6',green:'#2e9e4f'};
/* 分类结果俯视示意图：底座在下方中央，y 轴朝前（向上）；实心小方块 = 方块，空心框 = 垃圾桶，虚线 = 该放进的桶。 */
function sortMap(r){const pts=[[0,0]];for(const b of Object.values(r.bins))pts.push(b.xy_mm);for(const b of Object.values(r.blocks))pts.push(b.xy_mm);
  const R=Math.max(220,...pts.map(([x,y])=>Math.hypot(x,y)))+50,W=560,H=320,s=Math.min(W/(2*R),(H-20)/R),X=x=>W/2+x*s,Y=y=>H-10-y*s;
  let g='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="分类场景俯视图">';
  for(const r0 of [100,200,300])if(r0<R)g+='<circle cx="'+X(0)+'" cy="'+Y(0)+'" r="'+r0*s+'" fill="none" stroke="currentColor" stroke-opacity=".15"/><text x="'+(X(0)+4)+'" y="'+(Y(r0)-3)+'" font-size="10" fill="currentColor" fill-opacity=".5">'+r0+' mm</text>';
  g+='<circle cx="'+X(0)+'" cy="'+Y(0)+'" r="9" fill="currentColor" fill-opacity=".5"/>';
  for(const p of r.pairs)if(p.block_xy_mm&&p.bin_xy_mm)g+='<line x1="'+X(p.block_xy_mm[0])+'" y1="'+Y(p.block_xy_mm[1])+'" x2="'+X(p.bin_xy_mm[0])+'" y2="'+Y(p.bin_xy_mm[1])+'" stroke="'+HUE[p.color]+'" stroke-width="2" stroke-dasharray="5 4"/>';
  for(const b of Object.values(r.bins)){const w=60*s;g+='<rect x="'+(X(b.xy_mm[0])-w/2)+'" y="'+(Y(b.xy_mm[1])-w/2)+'" width="'+w+'" height="'+w+'" fill="none" stroke="'+HUE[b.color]+'" stroke-width="3" rx="3"/><text x="'+X(b.xy_mm[0])+'" y="'+(Y(b.xy_mm[1])+4)+'" text-anchor="middle" font-size="12" fill="currentColor">'+b.id+'</text>';}
  for(const b of Object.values(r.blocks)){const w=Math.max(30*s,8);g+='<rect x="'+(X(b.xy_mm[0])-w/2)+'" y="'+(Y(b.xy_mm[1])-w/2)+'" width="'+w+'" height="'+w+'" fill="'+HUE[b.color]+'"/>';}
  return g+'</svg>';}
function sortProgress(p){if(!p)return '';const S={waiting:'等待',planning:'规划中',running:'执行中',done:'已完成',plan_failed:'规划未通过，跳过',skipped:'跳过',failed:'失败'};let h='<h3>分类进度'+(p.finished_at?'（已结束）':'（进行中）')+'</h3><table style="width:100%"><tr><th style="white-space:nowrap">颜色</th><th style="white-space:nowrap">垃圾桶</th><th style="white-space:nowrap">状态</th><th>说明（悬停看全文）</th></tr>';for(const i of p.items)h+='<tr><td style="white-space:nowrap">'+esc(i.name)+'色</td><td style="white-space:nowrap">'+i.bin_id+'号</td><td style="white-space:nowrap">'+(S[i.status]||esc(i.status))+'</td><td title="'+esc(i.message||'').replace(/"/g,'&quot;')+'">'+esc((i.message||'').length>36?i.message.slice(0,36)+'…':(i.message||''))+'</td></tr>';return h+'</table>';}
function lastSort(l){if(!l)return '';const r=l.last_scan;return '<h3>上一次方块分类（会话 '+l.session.slice(0,8)+' 已结束：'+esc(l.message)+'）</h3>'+(l.last_result?'<p class="muted">'+esc(l.last_result.message)+'</p>':'')+sortProgress(l.sort_progress)+(r?sortMap(r)+sortTable(r):'');}
function sortTable(r){const xy=v=>v?'('+v.map(n=>n.toFixed(0)).join(', ')+')':'—';
  let h='<table><tr><th>颜色</th><th>方块 mm</th><th>垃圾桶</th><th>桶 mm</th><th>距离</th></tr>';
  for(const p of r.pairs)h+='<tr><td>'+CN[p.color]+'</td><td>'+xy(p.block_xy_mm)+'</td><td>'+p.bin_id+' 号</td><td>'+xy(p.bin_xy_mm)+'</td><td>'+(p.missing?'缺'+esc(p.missing.join('、')):p.distance_mm.toFixed(0)+' mm')+'</td></tr>';
  h+='</table><p class="muted" style="font-size:12.5px">每个角度看到：'+r.frames.map(f=>f.joint1+'° 桶'+(f.bins.join('/')||'无')+' 方块'+(f.blocks.map(c=>CN[c]).join('')||'无')).join('；')+'</p>';
  if(r.warnings.length)h+='<details><summary>提示（'+r.warnings.length+'）</summary><ul>'+r.warnings.map(w=>'<li>'+esc(w)+'</li>').join('')+'</ul></details>';
  return h+'<p class="muted" style="font-size:12.5px">位置由相机模型换算（估计，未实测）；现在只扫描识别，不抓取。</p>';}
function renderModes(){
  const s=modes;if(!s)return;
  fill('bDest',s.destinations.map(d=>[d,d]));fill('vDest',s.destinations.map(d=>[d,d]));
  const states=s.saved_states.map(x=>[x.id,x.name]);fill('dBase',states,/竖直|跳舞/);fill('vVertical',states,/竖直/);fill('vObserve',states,/观察/);fill('sObserve',states,/^观察$|观察/);fill('sNear',[['','不使用'],...states]);fill('vSortNear',[['','不使用'],...states]);for(const id of ['sNear','vSortNear'])if(!$(id).dataset.init&&states.length){const g=states.find(([,t])=>/近距离/.test(t));if(g)$(id).value=g[0];$(id).dataset.init='1';}
  if(!$('dRoutines').dataset.ready){for(const[name,r]of Object.entries(s.routines)){const l=document.createElement('label');l.className='check';const c=document.createElement('input');c.type='checkbox';c.checked=true;c.value=name;c.onchange=clearOffer;l.append(c,' '+(r.label||name));$('dRoutines').append(l);}$('dRoutines').dataset.ready='1';}
  const ss=s.session;$('aSession').hidden=!ss;$('aModes').hidden=!!ss;
  const ls=!ss&&s.last_sort,lk=ls?ls.session+(ls.ended_at||''):'';if($('aLastSort').dataset.k!==lk){$('aLastSort').dataset.k=lk;$('aLastSort').innerHTML=ls?lastSort(ls):'';}$('aLastSort').hidden=!ls;
  if(ss){
    $('aSessionKind').textContent=KIND_NAMES[ss.kind]||ss.kind;$('aSessionId').textContent='会话 '+ss.id.slice(0,8);
    $('aUsed').textContent=ss.used+' / '+ss.max_actions;$('aLeft').textContent=clock(ss.expires_in);$('aSessionMsg').textContent=ss.message||'';
    $('aGraspBox').hidden=ss.kind!=='block_grasp';$('aTalkBox').hidden=ss.kind!=='voice_control';const voiceSort=ss.kind==='voice_control'&&!!ss.plan.sort;$('aSortBox').hidden=ss.kind!=='block_sort'&&!voiceSort;$('aSort').hidden=ss.kind!=='block_sort';
    const req=ss.grasp_request,last=ss.last_result;
    if(ss.kind==='block_grasp')$('aGraspState').textContent=req?'本次抓取进行中：'+(STAGES[req.stage]||req.stage)+'……':ss.used>=ss.max_actions?'本会话次数已用完':'点一次做一次完整的识别夹取；机械臂会运动，请确认周围安全。';
    if(ss.kind==='block_sort'||voiceSort){const sreq=ss.kind==='block_sort'||req?.task==='sort'?req:null;$('aSortState').textContent=sreq?'本次扫描进行中：'+(STAGES[sreq.stage]||sreq.stage)+'……':ss.kind==='voice_control'?(ss.used>=ss.max_actions?'本会话次数已用完':'说“垃圾分拣”扫描一次并自动分类；机械臂会转动并逐个夹取，请确认周围安全。'):req?'本次扫描进行中：'+(STAGES[req.stage]||req.stage)+'……':ss.used>=ss.max_actions?'本会话次数已用完':'点一次扫描一次：机械臂先回到观察姿态，再以底座为轴左右转动、逐个夹取，请确认周围安全。';
      const r=ss.last_scan,key=String(r?r.at:'');if($('aSortResult').dataset.at!==key){$('aSortResult').dataset.at=key;$('aSortResult').innerHTML=r?'<h3>第 '+r.scan+' 次扫描：垃圾桶 '+Object.keys(r.bins).length+'/4，方块 '+Object.keys(r.blocks).length+'/4</h3>'+sortMap(r)+sortTable(r):'';}
      $('aSortProgress').innerHTML=sortProgress(ss.sort_progress);}
    $('aLastResult').textContent=last?'上一次（'+new Date(last.at*1000).toLocaleTimeString()+'）：'+last.message:'';
  }
  renderHelper();lock();
}
async function refreshModes(){modes=await api('/modes/status');renderModes();}
async function pollModes(){try{await refreshModes();}catch(e){}finally{setTimeout(pollModes,1500);}}
$('aGrasp').onclick=async()=>{const ss=modes?.session;if(!ss||starting)return;starting=true;lock();
  try{await post('/modes/grasp/start',{session_id:ss.id});notice('已开始本次识别夹取');await refreshModes();}catch(e){notice('未开始：'+e.message);}finally{starting=false;lock();}};
$('aSort').onclick=async()=>{const ss=modes?.session;if(!ss||starting)return;starting=true;lock();
  try{await post('/modes/sort/start',{session_id:ss.id});notice('已开始本次分类扫描');await refreshModes();}catch(e){notice('未开始：'+e.message);}finally{starting=false;lock();}};
$('aDisarm').onclick=async()=>{const ss=modes?.session;
  try{const r=await post('/modes/disarm');notice(r.message);}catch(e){notice('关闭失败：'+e.message);}
  if(ss&&helper?.programs?.[ss.kind]?.running){try{await helperCall('/stop',{program:ss.kind});}catch(e){notice($('aNotice').textContent+'（电脑端程序未能停止：'+e.message+'）');}}
  try{await refreshModes();}catch(e){}};

/* ---------------- 电脑端启动器 ---------------- */
function renderHelper(){
  const pill=$('aHelper');pill.textContent=helper?'电脑端启动器：已连接':'电脑端启动器：未连接';pill.className='pill '+(helper?'ok':'bad');
  const ss=modes?.session;if(!ss)return;
  const prog=helper?.programs?.[ss.kind];
  $('aProgState').textContent=!helper?'电脑端启动器未连接（在 Mac 上双击“打开电脑端启动器.command”）':prog?.running?'运行中':'未运行'+(prog?.exit_code!=null?'（上次退出码 '+prog.exit_code+'）':'');
  $('aStartProg').hidden=!helper||!!prog?.running;
  const log=$('aProgLog'),text=(prog?.tail||[]).slice(-12).join('\n');if(log.textContent!==text){log.textContent=text;log.scrollTop=log.scrollHeight;}
  const recording=prog?.voice_state==='recording',vs=prog?.voice_state;
  // 语音助手方式（--listen）：不用按钮，说“你好小智”唤醒
  const listening=['sleeping','awake'].includes(vs)||(vs==='busy'&&(prog?.tail||[]).some(l=>l.includes('等待唤醒')));
  $('aTalk').hidden=listening;
  $('aTalk').textContent=recording?'结束说话':'开始说话';$('aTalk').classList.toggle('stop',recording);
  $('aTalkState').textContent=!prog?.running?'电脑端语音程序没有运行。':vs==='sleeping'?'正在听：先说“你好小智”唤醒，再说命令（也可以一口气说“你好小智，开始垃圾分拣”）。':vs==='awake'?'对话中：直接说命令，10秒没说话自动结束对话……':listening?'语音程序正在处理……':recording?'正在录音……说完点“结束说话”。':vs==='ready'?'点“开始说话”，说完再点一下结束。':'语音程序正在处理……';
}
async function pollHelper(){try{helper=await helperCall('/status');}catch(e){helper=null;}renderHelper();lock();setTimeout(pollHelper,1500);}
$('aStartProg').onclick=async()=>{const ss=modes?.session;if(!ss)return;try{await helperCall('/start',{program:ss.kind});notice('电脑端程序已启动。');}catch(e){notice('启动失败：'+e.message);}};
$('aTalk').onclick=async()=>{$('aTalk').disabled=true;try{await helperCall('/voice/press',{});}catch(e){notice('语音程序没有响应：'+e.message);}finally{setTimeout(()=>{$('aTalk').disabled=false;},400);}};

/* ---------------- 手动调整 ---------------- */
for(let i=1;i<=6;i++){const tr=document.createElement('tr');tr.innerHTML='<td>'+(i===6?'6 夹爪':i===5?'5 腕转':i+' 号')+'</td><td></td><td></td><td><small id="aRange'+i+'"></small><input id="aAngle'+i+'" type="number" step="1" placeholder="目标" aria-label="'+i+'号目标角度"></td><td><button class="motion" id="aGo'+i+'">确定</button></td>';
  $('aJoints').tBodies[0].append(tr);$('aGo'+i).onclick=()=>directMove(i);$('aAngle'+i).onkeydown=e=>{if(e.key==='Enter'&&!e.repeat){e.preventDefault();directMove(i);}};}
function renderManual(){
  for(let i=1;i<=6;i++){const cells=$('aJoints').tBodies[0].children[i-1].children,row=(control.joints||[]).find(r=>r.id===i),b=control.joint_limits[String(i)];
    cells[1].textContent=row?(row.read_ok?row.angle+'°':'读取失败'):'—';cells[2].textContent=control.commanded[String(i)]??'—';$('aRange'+i).textContent=b?b.join('～')+'°':'未配置';}
  const saved=control.saved_states;if(!saved)return;const key=saved.sha256+'|'+control.mode;if(key===statesKey)return;statesKey=key;
  $('aPoses').replaceChildren(...saved.states.map(item=>{const b=document.createElement('button');b.className='motion';b.textContent='到“'+item.name+'”';
    b.title='1～6号：'+item.angles.join(', ')+'° · 顺序 '+item.order.join('→')+' · 每关节 '+item.motion_ms+' ms';b.onclick=()=>poseMove(item,saved.sha256);return b;}));
  if(!saved.states.length)$('aPoses').textContent='还没有保存的姿态按钮（在调试页面保存）。';
}
async function guarded(fn){if(pending||!control||control.busy)return;pending=true;lock();
  try{await fn();}catch(e){$('aManualNotice').textContent='请求结果待核对：'+e.message+'。不会重发，请看现场。';}finally{pending=false;lock();}}
function directMove(joint){
  const raw=$('aAngle'+joint).value.trim(),angle=Number(raw),time=Number($('aMoveMs').value.trim()),b=control?.joint_limits[String(joint)];
  if(!raw||!Number.isInteger(angle)||!Number.isInteger(time)||!b||angle<b[0]||angle>b[1]||time<500||time>10000){$('aManualNotice').textContent='请输入范围内的整数角度，时间为 500～10000 毫秒';return;}
  $('aManualNotice').textContent='正在调整 '+joint+' 号 → '+angle+'°，'+time+' 毫秒';
  return guarded(async()=>{await post('/control/move',{request_id:requestId(),joint,angle,motion_ms:time,confirmed:true});$('aManualNotice').textContent='已下发 '+joint+' 号 → '+angle+'°，请看现场。';});
}
function poseMove(item,revision){
  $('aManualNotice').textContent='正在按保存顺序调整到“'+item.name+'”';
  const record={name:item.name,angles:item.angles,order:item.order,motion_ms:item.motion_ms,teaching_stage:item.teaching_stage};
  return guarded(async()=>{await post('/control/states/execute',{id:item.id,record,expected_sha256:revision,request_id:requestId(),confirmed:true});$('aManualNotice').textContent='已开始调整到“'+item.name+'”，请看现场。';});
}
$('aRead').onclick=()=>guarded(async()=>{await post('/control/read');notice('读取完成，没有运动。');});

/* ---------------- 按钮可用状态 ---------------- */
function lock(){
  const busy=pending||!control||control.busy;
  for(const n of document.querySelectorAll('#aJoints button,#aJoints input,#aPoses button,#aMoveMs,#aRead'))n.disabled=busy;
  $('aPreview').disabled=pending||!control;
  $('aArm').disabled=pending||!offer||!$('aConfirm').checked||Date.now()-offerAt>=OFFER_MS;
  const ss=modes?.session;$('aGrasp').disabled=$('aSort').disabled=!ss||starting||!!ss.grasp_request||!!control?.busy||ss.used>=ss.max_actions;
  const prog=ss&&helper?.programs?.[ss.kind];$('aTalk').disabled=!prog?.running;
}

setKind('block_grasp');pollControl();pollModes();pollHelper();camera();
})();
