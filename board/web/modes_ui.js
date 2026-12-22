/* 识别模式页：预览 → 勾选确认 → 开启（授权本会话有限次数动作）；随时可关闭。 */
const el=id=>document.getElementById(id);
async function api(path,body){const r=await fetch(path,{cache:'no-store',signal:AbortSignal.timeout(15000),...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});const data=await r.json();if(!r.ok)throw Error(data.error||'服务错误');return data;}
let csrf=null,status=null,offer=null,kind='block_grasp',busy=false,starting=false;
async function post(path,body={}){if(!csrf)csrf=(await api('/control/status')).csrf;return api(path,{...body,csrf});}
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
const TABS={block_grasp:['tabBlock','blockPanel'],gesture_dance:['tabDance','dancePanel'],voice_control:['tabVoice','voicePanel'],block_sort:['tabSort','sortPanel']};
const CN={red:'红',yellow:'黄',blue:'蓝',green:'绿'},HUE={red:'#d93636',yellow:'#e7b416',blue:'#2f6fd6',green:'#2e9e4f'};
/* 俯视示意图：底座在下方中央，y 轴朝前（向上）；方块实心小方块，垃圾桶空心大方块，箭头为该放进的桶。 */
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
function sortTable(r){let h='<table><tr><th>颜色</th><th>方块位置</th><th>→ 垃圾桶</th><th>桶位置</th><th>距离</th></tr>';
 const xy=v=>v?'('+v.map(n=>n.toFixed(0)).join(', ')+') mm':'—';
 for(const p of r.pairs)h+='<tr><td>'+CN[p.color]+'</td><td>'+xy(p.block_xy_mm)+(r.blocks[p.color]?' · 置信度 '+r.blocks[p.color].score.toFixed(2)+' · 看到于 '+r.blocks[p.color].views.join('/')+'°':'')+'</td><td>'+p.bin_id+' 号</td><td>'+xy(p.bin_xy_mm)+(r.bins[p.bin_id]?' · 看到于 '+r.bins[p.bin_id].views.join('/')+'°':'')+'</td><td>'+(p.missing?'缺'+esc(p.missing.join('、')):p.distance_mm.toFixed(0)+' mm')+'</td></tr>';
 h+='</table><p class="muted">每帧：'+r.frames.map(f=>f.joint1+'° 桶'+(f.bins.join('/')||'无')+' 方块'+(f.blocks.map(c=>CN[c]).join('')||'无')).join('；')+'</p>';
 if(r.warnings.length)h+='<details><summary>提示（'+r.warnings.length+'）</summary><ul>'+r.warnings.map(w=>'<li>'+esc(w)+'</li>').join('')+'</ul></details>';
 return h+'<p class="muted">位置由相机模型换算（模型估计，未实测）；本阶段不抓取。</p>';}
function tab(k){kind=k;for(const [name,[t,p]] of Object.entries(TABS)){el(t).classList.toggle('on',k===name);el(p).hidden=k!==name;}clearOffer();}
for(const [name,[t]] of Object.entries(TABS))el(t).onclick=()=>tab(name);
function clearOffer(){offer=null;el('offerPanel').hidden=true;el('confirm').checked=false;el('arm').disabled=true;}
el('voiceGrasp').onchange=()=>{el('voiceGraspRow').hidden=!el('voiceGrasp').checked;clearOffer();};
el('voiceSort').onchange=()=>{el('voiceSortRow').hidden=!el('voiceSort').checked;clearOffer();};
el('voiceTaskMode').onchange=()=>{el('voiceDestination').disabled=el('voiceTaskMode').value==='pickup';clearOffer();};
el('taskMode').onchange=()=>{el('blockMax').disabled=el('taskMode').value==='pickup';el('destination').disabled=el('taskMode').value==='pickup';clearOffer();};
for(const n of document.querySelectorAll('#blockPanel input,#blockPanel select,#dancePanel input,#dancePanel select,#voicePanel input,#voicePanel select,#sortPanel input,#sortPanel select'))n.addEventListener('input',clearOffer);
function fillSelect(id,items,keep){const node=el(id),old=node.value;node.replaceChildren();for(const [value,text] of items){const o=document.createElement('option');o.value=value;o.textContent=text;node.append(o);}if(keep&&items.some(([v])=>v===old))node.value=old;}
function render(s){status=s;el('mode').textContent=s.mode==='real'?'实机':'模拟（不驱动设备）';
 fillSelect('destination',s.destinations.map(d=>[d,d]),true);fillSelect('voiceDestination',s.destinations.map(d=>[d,d]),true);
 const states=s.saved_states.map(x=>[x.id,x.name+'（'+x.angles.join(',')+'）']);fillSelect('baseState',states,true);fillSelect('voiceVertical',states,true);fillSelect('voiceObserve',states,true);fillSelect('sortObserve',states,true);fillSelect('sortNear',[['','不使用'],...states],true);fillSelect('voiceSortNear',[['','不使用'],...states],true);for(const id of ['sortNear','voiceSortNear'])if(!el(id).dataset.init){const g=s.saved_states.find(x=>/近距离/.test(x.name));if(g)el(id).value=g.id;el(id).dataset.init='1';}
 if(!el('routineChecks').dataset.ready){for(const [name,r] of Object.entries(s.routines)){const l=document.createElement('label');l.style.display='inline-flex';l.style.gap='6px';l.style.marginRight='16px';const c=document.createElement('input');c.type='checkbox';c.checked=true;c.value=name;c.style.width='auto';c.onchange=clearOffer;l.append(c,name+'：'+(r.label||s.patterns[r.pattern])+' ±'+r.amplitude_deg+'°×'+r.repeats);el('routineChecks').append(l);}el('routineChecks').dataset.ready='1';}
 const ss=s.session;el('sessionPanel').hidden=!ss;
 if(ss){el('sessionKind').textContent=s.kinds[ss.kind];el('sessionText').textContent='已用 '+ss.used+' / '+ss.max_actions+' 次 · 剩余 '+Math.floor(ss.expires_in/60)+' 分 '+(ss.expires_in%60)+' 秒 · '+ss.message+' · 会话编号 '+ss.id;}
 const grasp=!!ss&&(ss.kind==='block_grasp'||(ss.kind==='voice_control'&&!!ss.plan.grasp));el('graspBox').hidden=!grasp;el('startGrasp').hidden=!ss||ss.kind!=='block_grasp';
 if(grasp){const req=ss.grasp_request&&ss.grasp_request.task!=='sort'?ss.grasp_request:null,last=ss.last_result;
  el('startGrasp').disabled=starting||!!req||s.busy||ss.used>=ss.max_actions;
  el('graspState').textContent=req?'本次抓方块进行中：'+({waiting_pc:'等待电脑端程序（Mac 上需正在运行 '+(ss.kind==='voice_control'?'python -m pc.voice_control.main':'run_block_grasp.py')+'）',freezing:'冻结画面',frozen:'识别中',planning:'规划路径'}[req.stage]||req.stage)+'……':(ss.used>=ss.max_actions?'本会话次数已用完':ss.kind==='voice_control'?'说“抓方块”即开始一次完整的识别夹取；机械臂会运动，请确认周围安全':'点击后做一次完整的识别夹取；机械臂会运动，请确认周围安全');
  el('graspResult').textContent=last?'上一次（'+new Date(last.at*1000).toLocaleTimeString()+'）：'+last.message:'';}
 const sort=!!ss&&(ss.kind==='block_sort'||(ss.kind==='voice_control'&&!!ss.plan.sort));el('sortBox').hidden=!sort;el('startSort').hidden=!ss||ss.kind!=='block_sort';
 const ls=!ss&&s.last_sort,lk=ls?ls.session+(ls.ended_at||''):'';if(el('lastSort').dataset.k!==lk){el('lastSort').dataset.k=lk;el('lastSort').innerHTML=ls?lastSort(ls):'';}el('lastSort').hidden=!ls;
 if(sort){const req=ss.kind==='block_sort'||(ss.grasp_request&&ss.grasp_request.task==='sort')?ss.grasp_request:null,last=ss.last_result;el('startSort').disabled=starting||!!req||s.busy||ss.used>=ss.max_actions;
  el('sortState').textContent=req?'本次扫描进行中：'+({waiting_pc:'等待电脑端程序（Mac 上需正在运行 '+(ss.kind==='voice_control'?'python -m pc.voice_control.main':'run_block_sort.py')+'）',scanning:'机械臂转动扫描中',scanned:'电脑端识别方块中',locating:'开发板识别垃圾桶并换算位置',sorting:'逐个夹取放到对应垃圾桶'}[req.stage]||req.stage)+'……':(ss.used>=ss.max_actions?'本会话次数已用完':(ss.kind==='voice_control'?'说“垃圾分拣”':'点击')+'后机械臂会在观察姿态转动1号关节扫描，请确认周围安全')+(last?' · 上一次：'+last.message:'');
  const r=ss.last_scan,key=r?r.at:null;if(el('sortResult').dataset.at!==String(key)){el('sortResult').dataset.at=String(key);el('sortResult').innerHTML=r?'<h3>第 '+r.scan+' 次扫描结果</h3>'+sortMap(r)+sortTable(r):'';}
  el('sortProgress').innerHTML=sortProgress(ss.sort_progress);}
 el('blockPreview').disabled=el('dancePreview').disabled=el('voicePreview').disabled=el('sortPreview').disabled=!!ss||busy;el('history').textContent=JSON.stringify(s.history,null,2);}
async function poll(){try{render(await api('/modes/status'));}catch(e){el('notice').textContent='连接中断：'+e.message;}finally{setTimeout(poll,1500);}}
function params(){if(kind==='block_grasp')return {kind,task_mode:el('taskMode').value,destination:el('destination').value||null,max_actions:Number(el('blockMax').value),min_score:Number(el('minScore').value),expires_minutes:Number(el('blockExpires').value)};
 if(kind==='voice_control'){const g=el('voiceGrasp').checked;return {kind,vertical_state_id:el('voiceVertical').value,observe_state_id:el('voiceObserve').value,servo_motion_ms:Number(el('voiceServoMs').value),max_actions:Number(el('voiceMax').value),cooldown_s:Number(el('voiceCooldown').value),expires_minutes:Number(el('voiceExpires').value),grasp_enabled:g,...(g?{task_mode:el('voiceTaskMode').value,destination:el('voiceDestination').value||null,min_score:Number(el('voiceMinScore').value)}:{}),sort_enabled:el('voiceSort').checked,...(el('voiceSort').checked?{sort_near_state_id:el('voiceSortNear').value||null,sort_scan_angles:el('voiceSortAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),sort_near_scan_angles:el('voiceSortNearAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),sort_scan_motion_ms:Number(el('voiceSortMs').value),sort_min_score:Number(el('voiceSortScore').value)}:{})};}
 if(kind==='block_sort')return {kind,observe_state_id:el('sortObserve').value,near_state_id:el('sortNear').value||null,scan_angles:el('sortAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),near_scan_angles:el('sortNearAngles').value.split(/[,，\s]+/).filter(Boolean).map(Number),scan_motion_ms:Number(el('sortMs').value),max_actions:Number(el('sortMax').value),min_score:Number(el('sortScore').value),expires_minutes:Number(el('sortExpires').value),scan_only:el('sortScanOnly').checked};
 return {kind,base_state_id:el('baseState').value,routines:[...document.querySelectorAll('#routineChecks input:checked')].map(c=>c.value),max_actions:Number(el('danceMax').value),cooldown_s:Number(el('cooldown').value),expires_minutes:Number(el('danceExpires').value)};}
function sortDesc(p){let h='';const sc=p.scan,o=p.observe_state;if(p.scan_only)h+='<p><b>只扫描模式：扫完只保存画面和关节读数（用于标定），不识别方块、不分类，不需要电脑端程序。</b></p>';h+='<p>扫描姿态：'+sc.views.map(v=>esc(v.name)+'（'+v.angles.join(', ')+'°；1号扫描 '+(v.scan_angles||sc.angles).join('、')+'°）').join('、')+'。每个姿态先按该姿态按钮的顺序和用时逐关节到位（已在1°内的关节跳过；同姿态按钮，不做碰撞检查），再只转 1 号扫描；扫完回到'+esc(o.name)+'。</p><h3>每次扫描的有限动作（共 '+sc.steps.length+' 步）</h3><table><tr><th>#</th><th>步骤</th><th>目标</th><th>用时</th><th>拍照</th></tr>';
  sc.steps.forEach((s,i)=>{h+='<tr><td>'+(i+1)+'</td><td>'+esc(s.label)+'</td><td>'+s.joints.map(([j,a])=>j+'号→'+a+'°').join('，')+'</td><td>'+s.motion_ms+'+'+s.settle_ms+' ms</td><td>'+(s.capture?'停稳后冻结一帧':'—')+'</td></tr>';});
  h+='</table><p>模型碰撞检查：'+(sc.collision.views||[sc.collision]).map(c=>(c.view?esc(c.view)+'：':'')+(c.checked?(c.ok?'1号 '+c.range.join('～')+'° 整段转动通过':(c.advisory?'⚠ 模型未通过：':'')+esc(c.error)):esc(c.note))).join('；')+'（模型估计，未实测）'+'</p><p>垃圾桶：'+p.bins.map(b=>b.name+'→'+b.id+'号').join('，')+' · 方块置信度下限 '+p.min_score+'</p>';
 return h;}
function describe(p){const mode=status.mode==='real'?'实机':'模拟';let h='<p><b>'+mode+'</b> · 有效期 '+p.expires_minutes+' 分钟 · 最多 '+p.max_actions+' 次</p>';
 const grasp=g=>'任务：'+(g.task_mode==='pickup'?'只夹取并抬升（结束保持夹持）':'夹取并放到固定点“'+esc(g.destination)+'”（'+g.destination_xy_mm.map(v=>v.toFixed(1)).join(', ')+' mm），放置后撤离')+' · 置信度下限 '+g.min_score;
 if(p.kind==='block_grasp'){h+='<p>'+grasp(p)+'</p>';}
 else if(p.kind==='block_sort'){h+=sortDesc(p);}
 else if(p.kind==='voice_control'){h+='<h3>姿态（按姿态按钮顺序逐关节，每关节用时如表）</h3><table><tr><th>语音</th><th>姿态按钮</th><th>六关节目标</th><th>顺序</th><th>每关节用时</th></tr>';
  for(const [k,label] of [['vertical','回到竖直姿态'],['observe','回到观察姿态']]){const st=p.poses[k];h+='<tr><td>'+label+'</td><td>'+esc(st.name)+'</td><td>'+st.angles.join(', ')+'°</td><td>'+st.order.join('→')+'</td><td>'+st.motion_ms+' ms</td></tr>';}
  h+='</table><h3>N号舵机转到X度</h3><p>每次只转说出的一个舵机，用时 '+p.servo.motion_ms+'+'+p.servo.settle_ms+' ms；角度须为整数且在范围内（超出直接拒绝，不截断）：'+Object.entries(p.servo.limits).map(([j,[a,b]])=>j+'号 '+a+'～'+b+'°').join('，')+'</p>';
  h+='<h3>抓方块</h3><p>'+(p.grasp?grasp(p.grasp)+'。每说一次做一次完整的冻结→识别→规划→执行，不自动重试':'本会话不允许语音抓方块')+'</p>';
  h+='<h3>垃圾分拣</h3>'+(p.sort?'<p>每说一次“垃圾分拣”做一次完整扫描并自动分类（计入本会话1次），不自动重试。</p>'+sortDesc(p.sort)+'<p class="muted">'+esc(p.sort.conditions)+'</p>':'<p>本会话不允许语音垃圾分拣</p>');
  h+='<h3>跳舞（语音或表情/手势识别触发；起始姿态：'+esc(p.base_state.name)+'，两次间隔 ≥ '+p.cooldown_s+' 秒）</h3>';
  for(const r of Object.values(p.routines)){h+='<details><summary>'+esc(r.name)+'：'+esc(r.label)+' · '+r.steps.length+' 步 · 约 '+(r.duration_ms/1000).toFixed(1)+' 秒（展开看全部目标）</summary><table><tr><th>#</th><th>步骤</th><th>关节目标</th><th>用时</th></tr>';
   r.steps.forEach((s,i)=>{h+='<tr><td>'+(i+1)+'</td><td>'+esc(s.label)+'</td><td>'+s.joints.map(([j,a])=>j+'号→'+a+'°').join('，')+'</td><td>'+s.motion_ms+'+'+s.settle_ms+' ms</td></tr>';});h+='</table></details>';}}
 else{h+='<p>起始姿态：'+esc(p.base_state.name)+'（'+p.base_state.angles.join(', ')+'°，顺序 '+p.base_state.order.join('→')+'）· 两次间隔 ≥ '+p.cooldown_s+' 秒</p>';
  for(const r of Object.values(p.routines)){h+='<details open><summary>'+esc(r.name)+'：'+esc(r.label)+' · '+r.steps.length+' 步 · 约 '+(r.duration_ms/1000).toFixed(1)+' 秒</summary><table><tr><th>#</th><th>步骤</th><th>关节目标</th><th>用时</th></tr>';
   r.steps.forEach((s,i)=>{h+='<tr><td>'+(i+1)+'</td><td>'+esc(s.label)+'</td><td>'+s.joints.map(([j,a])=>j+'号→'+a+'°').join('，')+'</td><td>'+s.motion_ms+'+'+s.settle_ms+' ms</td></tr>';});h+='</table></details>';}}
 return h+'<p class="muted">'+esc(p.conditions)+'</p>';}
async function preview(){busy=true;clearOffer();try{offer=await post('/modes/preview',params());el('offer').innerHTML=describe(offer.plan);el('confirmText').textContent=kind==='voice_control'?'我已核对以上全部参数和现场空间，同意在本会话内由语音命令（及其开启的表情/手势识别）触发以上有限次数的动作':'我已核对以上全部参数和现场空间，同意在本会话内由电脑端识别结果触发以上有限次数的动作';el('offerPanel').hidden=false;el('offerPanel').scrollIntoView({behavior:'smooth',block:'start'});el('notice').textContent='预览有效期 120 秒；勾选确认后开启。';}catch(e){el('notice').textContent=e.message;}finally{busy=false;}}
el('blockPreview').onclick=preview;el('sortPreview').onclick=preview;el('dancePreview').onclick=preview;el('voicePreview').onclick=preview;
el('confirm').onchange=()=>{el('arm').disabled=!offer||!el('confirm').checked;};el('cancel').onclick=clearOffer;
el('arm').onclick=async()=>{if(!offer||!el('confirm').checked)return;const token=offer.token;clearOffer();try{const r=await post('/modes/arm',{token,confirmed:true});el('notice').textContent='模式已开启：会话 '+r.session.id+'。'+({block_sort:'确认 Mac 上 run_block_sort.py 在运行、机械臂在观察姿态，然后点“开始分类扫描”。',block_grasp:'确认 Mac 上 run_block_grasp.py 在运行，然后点“开始识别夹取”。',voice_control:'现在在 Mac 上运行 python -m pc.voice_control.main --listen，先说“你好小智”唤醒再说命令。'}[r.session.kind]||'现在运行电脑端程序即可。');render(await api('/modes/status'));}catch(e){el('notice').textContent='未开启：'+e.message;}};
el('disarm').onclick=async()=>{try{const r=await post('/modes/disarm');el('notice').textContent=r.message;render(await api('/modes/status'));}catch(e){el('notice').textContent=e.message;}};
el('startGrasp').onclick=async()=>{const ss=status&&status.session;if(!ss||starting)return;starting=true;el('startGrasp').disabled=true;
 try{await post('/modes/grasp/start',{session_id:ss.id});el('notice').textContent='已开始本次识别夹取';render(await api('/modes/status'));}catch(e){el('notice').textContent='未开始：'+e.message;}finally{starting=false;}};
el('startSort').onclick=async()=>{const ss=status&&status.session;if(!ss||starting)return;starting=true;el('startSort').disabled=true;
 try{await post('/modes/sort/start',{session_id:ss.id});el('notice').textContent='已开始本次分类扫描';render(await api('/modes/status'));}catch(e){el('notice').textContent='未开始：'+e.message;}finally{starting=false;}};
tab('block_grasp');poll();
