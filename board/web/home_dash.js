/* 首页仪表：任务记录与“已发送目标”曲线。只读显示，不发任何请求、不能触发运动。
   数据来自 home_ui.js 每秒轮询的 /control/status（经 window.homeDash 传入），不额外访问硬件。 */
(()=>{'use strict';
const NAMES=['1 底座','2 肩','3 肘','4 腕俯仰','5 腕转','6 夹爪'];
const COLORS=['#3a4660','#2f7de1','#1f9d63','#e08a12','#d6457a','#8a92a4'];
const WINDOW_MS=120000,MAX_LOG=30;
const OPS={direct_move:'单关节调整',state_move:'姿态按钮',dance:'跳舞',manipulation:'抓放计划'};
const STATUS={running:['开始执行','sev-info'],completed:['已完成','sev-ok'],failed:['执行失败','sev-err'],stopped:['已停止后续','sev-warn'],unknown:['结果待核对','sev-warn']};
const samples=[];let lastJob=null,lastRead=null,firstRender=true;
const $=id=>document.getElementById(id);

const keys=$('chartKeys');
if(keys){keys.replaceChildren(...NAMES.map((n,i)=>{const s=document.createElement('span'),k=document.createElement('i');k.style.background=COLORS[i];s.append(k,n);return s;}));
  const s=document.createElement('span'),k=document.createElement('i');k.className='dot';s.append(k,'读数');keys.append(s);}

function clock(t){return new Date(t).toTimeString().slice(0,8);}
function log(cls,title,detail,t){
  const list=$('taskLog');if(!list)return;list.querySelector('.empty')?.remove();
  const li=document.createElement('li'),time=document.createElement('time'),k=document.createElement('span'),d=document.createElement('span');
  li.className=cls;time.textContent=clock(t);k.className='k';k.textContent=title;d.className='d';d.textContent=detail||'';
  li.append(time,k,d);list.prepend(li);while(list.children.length>MAX_LOG)list.lastElementChild.remove();
}
function trackJob(job,now){
  if(!job){lastJob=null;return;}
  const key=job.id+'|'+job.status;if(key===lastJob)return;lastJob=key;
  const op=OPS[job.parameters?.operation]||'任务',[word,cls]=STATUS[job.status]||[job.status||'状态变化','sev-info'];
  const progress=Number.isInteger(job.total)?`已下发 ${job.sent??0}/${job.total}`:'';
  const detail=[job.error||job.message||'',progress].filter(Boolean).join(' · ');
  log(cls,op+' · '+word+(firstRender?'（页面打开前）':''),detail,now);
}

function readings(rows){
  const key=JSON.stringify(rows||[]);if(key===lastRead)return null;lastRead=key;
  const v=[1,2,3,4,5,6].map(i=>{const r=(rows||[]).find(x=>x.id===i);return r&&r.read_ok&&Number.isFinite(r.angle)?r.angle:null;});
  return v.some(x=>x!==null)?v:null;
}
function draw(now){
  const svg=$('angleChart');if(!svg)return;
  const W=Math.max(280,Math.round(svg.clientWidth||600)),H=180,L=30,R=8,T=8,B=18;
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
  const x=t=>L+(t-(now-WINDOW_MS))/WINDOW_MS*(W-L-R),y=v=>T+(1-v/270)*(H-T-B);
  const NS='http://www.w3.org/2000/svg',out=[];
  const add=(tag,attrs,text)=>{const e=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;out.push(e);};
  for(const v of [0,90,180,270]){add('line',{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:'#d3d8e0','stroke-dasharray':'3 4'});
    add('text',{x:L-5,y:y(v)+4,fill:'#8a92a4','font-size':10,'text-anchor':'end','font-family':'ui-monospace,Menlo,monospace'},String(v));}
  for(const[t,label]of[[now-WINDOW_MS,'−2 分钟'],[now-WINDOW_MS/2,'−1 分钟'],[now,'现在']])
    add('text',{x:x(t),y:H-4,fill:'#8a92a4','font-size':10,'text-anchor':t===now?'end':t===now-WINDOW_MS?'start':'middle'},label);
  if(!samples.length)add('text',{x:W/2,y:H/2,fill:'#8a92a4','font-size':12,'text-anchor':'middle'},'等待控制服务数据');
  for(let j=0;j<6;j++){
    let pts=[];const flush=()=>{if(pts.length>1)add('polyline',{points:pts.join(' '),fill:'none',stroke:COLORS[j],'stroke-width':1.8,'stroke-linejoin':'round'});pts=[];};
    for(const s of samples){const v=s.cmd[j];if(v===null){flush();continue;}pts.push(x(s.t).toFixed(1)+','+y(v).toFixed(1));}
    flush();
    for(const s of samples)if(s.read&&s.read[j]!==null)add('circle',{cx:x(s.t).toFixed(1),cy:y(s.read[j]).toFixed(1),r:3,fill:'#fff',stroke:COLORS[j],'stroke-width':1.6});
  }
  svg.replaceChildren(...out);
}

window.homeDash=state=>{
  const now=Date.now();
  trackJob(state.job,now);firstRender=false;
  const cmd=[1,2,3,4,5,6].map(i=>{const v=state.commanded?.[String(i)];return Number.isFinite(v)?v:null;});
  samples.push({t:now,cmd,read:readings(state.joints)});
  while(samples.length&&samples[0].t<now-WINDOW_MS)samples.shift();
  draw(now);
};
})();
