/* 应用页 3D 机械臂：本地 WebGL，无 CDN。只做显示，没有任何控制接口。
   实心 = 最近读数（没有读数时用已发送目标）；半透明琥珀色 = 已发送目标。
   关节几何来自 /app/model（与规划同一 URDF、舵机零点和方向），外形是全分辨率 CAD 的紧凑打包，仅供显示。
   姿态由页面每帧传入（show），本文件不做任何推算。 */
(()=>{'use strict';
const I=()=>[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
function mul(a,b){const c=Array(16).fill(0);for(let r=0;r<4;r++)for(let k=0;k<4;k++)for(let j=0;j<4;j++)c[r*4+j]+=a[r*4+k]*b[k*4+j];return c;}
const column=m=>new Float32Array([m[0],m[4],m[8],m[12],m[1],m[5],m[9],m[13],m[2],m[6],m[10],m[14],m[3],m[7],m[11],m[15]]);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>{const n=Math.hypot(...a)||1;return a.map(v=>v/n);},dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function look(eye,at){const z=norm(eye.map((v,i)=>v-at[i])),x=norm(cross([0,0,1],z)),y=cross(z,x);return[...x,-dot(x,eye),...y,-dot(y,eye),...z,-dot(z,eye),0,0,0,1];}
function perspective(aspect){const f=1/Math.tan(Math.PI/8),n=.01,far=10;return[f/aspect,0,0,0,0,f,0,0,0,0,(far+n)/(n-far),2*far*n/(n-far),0,0,-1,0];}
function axisRotation(axis,t){const[x,y,z]=norm(axis),c=Math.cos(t),s=Math.sin(t),v=1-c;return[x*x*v+c,x*y*v-z*s,x*z*v+y*s,0,y*x*v+z*s,y*y*v+c,y*z*v-x*s,0,z*x*v-y*s,z*y*v+x*s,z*z*v+c,0,0,0,0,1];}

const COLORS=[[.27,.30,.36],[.93,.94,.96],[.68,.72,.79],[.93,.94,.96],[.68,.72,.79],[.93,.94,.96]];
const GHOST=[.95,.64,.16];

function create(canvas){
  const gl=canvas.getContext('webgl',{antialias:true,alpha:true,premultipliedAlpha:false});
  const view={yaw:-2.2,pitch:.5,radius:.52,target:[0,-.03,.15]};
  let model=null,meshes=[],shown={solid:null,ghost:null},queued=false;
  if(!gl)return{ok:false,error:'当前浏览器不支持 WebGL',load:async()=>{},show:()=>{}};
  const vs='attribute vec3 p;attribute vec3 n;uniform mat4 model;uniform mat4 cam;varying float light;void main(){vec3 N=normalize((model*vec4(n,0.)).xyz);light=.5+.5*abs(dot(N,normalize(vec3(.4,-.5,1.))));gl_Position=cam*model*vec4(p,1.);}';
  const fs='precision mediump float;uniform vec3 color;uniform float alpha;varying float light;void main(){gl_FragColor=vec4(color*light,alpha);}';
  const sh=(k,src)=>{const s=gl.createShader(k);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;};
  const prog=gl.createProgram();gl.attachShader(prog,sh(gl.VERTEX_SHADER,vs));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(prog);gl.useProgram(prog);
  const aP=gl.getAttribLocation(prog,'p'),aN=gl.getAttribLocation(prog,'n'),uM=gl.getUniformLocation(prog,'model'),uC=gl.getUniformLocation(prog,'cam'),uCol=gl.getUniformLocation(prog,'color'),uA=gl.getUniformLocation(prog,'alpha');
  function buffer(v,n){const p=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,p);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(v),gl.STATIC_DRAW);const q=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,q);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(n),gl.STATIC_DRAW);return{p,n:q,count:v.length/3};}
  function render(b,m,color,alpha,mode){gl.bindBuffer(gl.ARRAY_BUFFER,b.p);gl.vertexAttribPointer(aP,3,gl.FLOAT,false,0,0);gl.enableVertexAttribArray(aP);gl.bindBuffer(gl.ARRAY_BUFFER,b.n);gl.vertexAttribPointer(aN,3,gl.FLOAT,false,0,0);gl.enableVertexAttribArray(aN);gl.uniformMatrix4fv(uM,false,column(m));gl.uniform3fv(uCol,color);gl.uniform1f(uA,alpha);gl.drawArrays(mode||gl.TRIANGLES,0,b.count);}
  // 桌面参考网格（环与放射线）
  const grid=(()=>{const v=[],n=[];const ring=r=>{for(let i=0;i<64;i++){const a=i/64*2*Math.PI,b=(i+1)/64*2*Math.PI;v.push(r*Math.cos(a),r*Math.sin(a),0,r*Math.cos(b),r*Math.sin(b),0);}};
    [.1,.2,.3].forEach(ring);for(let i=0;i<12;i++){const a=i/12*2*Math.PI;v.push(0,0,0,.3*Math.cos(a),.3*Math.sin(a),0);}for(let i=0;i<v.length/3;i++)n.push(0,0,1);return buffer(v,n);})();
  // JJTM 格式（tools/mac/pack_display_meshes.py）：量化顶点 + 三角形索引，gzip 压缩；展开为平面着色三角形。
  function parsePacked(data){const d=new DataView(data);if(String.fromCharCode(...new Uint8Array(data,0,4))!=='JJTM')throw Error('模型文件无效');
    const nv=d.getUint32(4,true),nt=d.getUint32(8,true),low=[0,1,2].map(i=>d.getFloat32(12+i*4,true)),step=[0,1,2].map(i=>d.getFloat32(24+i*4,true));
    if(data.byteLength!==36+nv*6+nt*12)throw Error('模型文件长度不符');
    const q=new Uint16Array(data.slice(36,36+nv*6)),idx=new Uint32Array(data.slice(36+nv*6));
    const pts=new Float32Array(nv*3);for(let i=0;i<nv*3;i++)pts[i]=low[i%3]+q[i]*step[i%3];
    const v=new Float32Array(nt*9),n=new Float32Array(nt*9);
    for(let t=0;t<nt;t++){const a=idx[t*3]*3,b=idx[t*3+1]*3,c=idx[t*3+2]*3;
      const ux=pts[b]-pts[a],uy=pts[b+1]-pts[a+1],uz=pts[b+2]-pts[a+2],wx=pts[c]-pts[a],wy=pts[c+1]-pts[a+1],wz=pts[c+2]-pts[a+2];
      let nx=uy*wz-uz*wy,ny=uz*wx-ux*wz,nz=ux*wy-uy*wx;const l=Math.hypot(nx,ny,nz)||1;nx/=l;ny/=l;nz/=l;
      for(const[k,s]of[[0,a],[1,b],[2,c]]){const o=t*9+k*3;v[o]=pts[s];v[o+1]=pts[s+1];v[o+2]=pts[s+2];n[o]=nx;n[o+1]=ny;n[o+2]=nz;}}
    return buffer(v,n);}
  async function fetchPacked(url){const r=await fetch(url);if(!r.ok)throw Error('模型加载失败');
    if(typeof DecompressionStream!=='function')throw Error('浏览器不支持解压，请更新浏览器');
    return parsePacked(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());}
  function poses(q){const out=[I()];let m=I();for(let i=0;i<5;i++){const j=model.joints[i];m=mul(m,mul(j.origin.flat(),axisRotation(j.axis,(q[i]-model.servo_zero_deg[i])*model.servo_sign[i]*Math.PI/180)));out.push(m);}return out;}
  function draw(){
    const w=Math.max(1,Math.round(canvas.clientWidth*devicePixelRatio)),h=Math.max(1,Math.round(canvas.clientHeight*devicePixelRatio));
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
    const{yaw,pitch,radius,target}=view,eye=[target[0]+radius*Math.cos(pitch)*Math.cos(yaw),target[1]+radius*Math.cos(pitch)*Math.sin(yaw),target[2]+radius*Math.sin(pitch)];
    gl.uniformMatrix4fv(uC,false,column(mul(perspective(w/h),look(eye,target))));
    render(grid,I(),[.62,.66,.74],1,gl.LINES);
    if(!model)return;
    if(shown.solid){const ps=poses(shown.solid);meshes.forEach((b,i)=>b&&render(b,ps[i],COLORS[i],1));}
    if(shown.ghost){gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);const ps=poses(shown.ghost);meshes.forEach((b,i)=>b&&i>0&&render(b,ps[i],GHOST,.32));gl.depthMask(true);gl.disable(gl.BLEND);}
  }
  function redraw(){if(queued)return;queued=true;requestAnimationFrame(()=>{queued=false;draw();});}
  let drag=null;
  canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{if(!drag)return;view.yaw-=(e.clientX-drag[0])*.008;view.pitch=Math.max(.05,Math.min(1.45,view.pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw();});
  canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
  canvas.addEventListener('wheel',e=>{e.preventDefault();view.radius=Math.max(.3,Math.min(1.6,view.radius*(1+e.deltaY*.001)));draw();},{passive:false});
  new ResizeObserver(draw).observe(canvas);
  return{ok:true,
    async load(m,progress){model=m;meshes=[];let done=0;
      const parts=await Promise.all(m.meshes.map(item=>fetchPacked(item.url).then(b=>{progress?.(++done,m.meshes.length);return b;})));
      meshes=parts;draw();},
    /* solid / ghost：1～5 号关节角（度）或 null；夹爪外形不含开合 */
    show(solid,ghost){shown={solid:solid&&solid.slice(0,5),ghost:ghost&&ghost.slice(0,5)};redraw();}};
}
window.arm3d={create};
})();
