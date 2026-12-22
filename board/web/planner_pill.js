// 页面顶栏指示：Mac 规划服务是否可用、最近一次抓放规划由谁计算。只读 /planner/status，不触发任何动作。
(function(){
  const pill=document.getElementById('plannerPill');if(!pill)return;
  const esc=s=>String(s==null?'':s);
  async function poll(){
    try{
      const r=await fetch('/planner/status',{cache:'no-store'});const s=await r.json();
      if(!r.ok)throw new Error(s.error||r.status);
      const last=s.last?(s.last.source==='pc'?'上次由 Mac 计算':'上次由开发板计算'+(s.last.reason?'（'+s.last.reason+'）':''))+' · '+new Date(s.last.at*1000).toLocaleTimeString():'本次开机还没有规划过';
      if(s.pc.available){pill.textContent='规划运算：Mac'+(s.pc.busy?'（计算中）':'');pill.className='pill ok';
        pill.title='Mac 规划服务可用（'+esc(s.pc.host)+'），抓放规划由 Mac 计算。'+last;}
      else{pill.textContent='规划运算：开发板（Mac 未连接）';pill.className='pill bad';
        pill.title='Mac 规划服务不可用：'+esc(s.pc.reason)+'。抓放规划会改由开发板计算（较慢，约40秒以上）。'+last;}
    }catch(e){pill.textContent='规划运算：未知';pill.className='pill';pill.title='读取状态失败：'+e.message;}
    finally{setTimeout(poll,3000);}
  }
  poll();
})();
