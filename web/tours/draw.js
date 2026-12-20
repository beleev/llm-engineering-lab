// 延续 Loop.html 的针孔相机与桌面几何。x 向右，y 向上，z 朝观众。
// 专题使用 1600 × 660 的舞台，标题、讲稿和可操作控件由浏览器独立排版。
let cv, c
export function initCanvas() {
  cv=document.querySelector('canvas')
  c=cv.getContext('2d')
}
const {sin,cos,atan2,hypot,sqrt,pow,abs,max,min,PI,floor,round}=Math,TAU=PI*2;
const mix=(a,b,u)=>a+(b-a)*u, clamp=(x,l=0,r=1)=>min(r,max(l,x)),mod=x=>x-floor(x);
const smooth=u=>(u=clamp(u),u*u*(3-2*u)),ease=u=>(u=clamp(u),u*u*u*(10+u*(6*u-15))),phase=(t,a,b)=>smooth((t-a)/(b-a));
const ink='#11264b',muted='#425d7b',blue='#275df0',ice='#a9c9ff',paper='#ffffff',cloud='#ecf4ff',shadow='#2d507a',sea='#008c88',mint='#65d6bb',saffron='#ffbd32',heat='#ff6433',red='#e74233',gray='#bfd0da',violet='#805bd9';
let T=0,cp,origin=[0,0,0],gain=1
let targets=[]
function camera(x,y,z,d,yaw,tilt,f=1580,cy=476){
 cp={x,y,z,d,f,cy,ax:cos(yaw),az:sin(yaw),co:cos(tilt),si:sin(tilt),tilt,yaw};
}
function proj(x,y,z){
 let X=x-cp.x,Y=y-cp.y,Z=z-cp.z,b=X*cp.az+Z*cp.ax;
 let den=cp.d-cp.co*b-cp.si*Y,k=cp.f/max(35,den);
 return [800+(cp.ax*X-cp.az*Z)*k,cp.cy+(b*cp.si-Y*cp.co)*k,k,den]
}
function P(x,y,z){return proj(origin[0]+x*gain,origin[1]+y*gain,origin[2]+z*gain)}
function local(x,y,z,k,fn){if(k<.001)return;let pos=origin,g=gain;origin=[pos[0]+x*g,pos[1]+y*g,pos[2]+z*g];gain*=k;fn();origin=pos;gain=g}
function alpha(v,fn){if(v<.002)return;let a=c.globalAlpha;c.globalAlpha=a*clamp(v);fn();c.globalAlpha=a}
const shadeCache=new Map();
function shade(s,t){let ky=s+t;if(shadeCache.has(ky))return shadeCache.get(ky);
 let n=parseInt(s.slice(1),16),out='#';
 for(let v of [(n>>16)&255,(n>>8)&255,n&255])out+=round(clamp(mix(v,t>0?255:0,abs(t)),0,255)).toString(16).padStart(2,'0');
 if(shadeCache.size>1024)shadeCache.clear();shadeCache.set(ky,out);return out}
function grad(x,y,a,b,...ks){let g=c.createLinearGradient(x,y,a,b);ks.forEach((k,i)=>g.addColorStop(i/(ks.length-1),k));return g}
function ellipse(x,y,w,h,k){if(w<.04||h<.04)return;c.beginPath();c.ellipse(x,y,w,h,0,0,TAU);c.fillStyle=k;c.fill()}
function disc(x,y,r,k){ellipse(x,y,r,r,k)}
function box(x,y,w,h,r,k,s,b=1){
 if(w<=0||h<=0)return;c.beginPath();c.roundRect(x,y,w,h,max(0,min(r,w/2,h/2)));paint(k,s,b)}
function paint(k,s,b){if(k){c.fillStyle=k;c.fill()}if(s){c.lineWidth=b;c.strokeStyle=s;c.stroke()}}
function poly(pts,k,s,b=1,closed=true){c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));if(closed)c.closePath();paint(k,s,b)}
const line=(x,y,a,b,k,w=1)=>poly([[x,y],[a,b]],null,k,w,false);
function label(s,x,y,z=24,k=ink,face='Sans',a='center',sp=0){
 c.textAlign=a;c.textBaseline='middle';c.fillStyle=k;c.font=(face==='Book'?'650 ':'500 ')+z+'px system-ui, "PingFang SC", "Microsoft YaHei", sans-serif';
 if(sp)c.letterSpacing=sp+'px';c.fillText(String(s),x,y-z*.047);if(sp)c.letterSpacing='0px'
}
const bold=(s,x,y,z=26,k=ink,a='center')=>label(s,x,y,z,k,'Book',a);
function glow(x,y,w,h,k,a=1){
 if(w<.1||h<.1)return;c.save();c.translate(x,y);c.scale(w,h);c.globalAlpha*=a;
 let g=c.createRadialGradient(0,0,.02,0,0,1);g.addColorStop(0,k);g.addColorStop(.5,k+'67');g.addColorStop(1,k+'00');c.fillStyle=g;c.fillRect(-1,-1,2,2);c.restore()
}
function blur(x,y,z,w,d,opacity=.26){
 let [u,v,k]=P(x,y,z);k*=gain;glow(u,v,k*w,k*d,shadow,opacity)
}
function ball(x,y,z,r,k,gloss=true){
 let [u,v,h]=P(x,y,z);h*=gain*r;
 if(h<.18||u<-h||u>1600+h||v<-h||v>900+h)return;
 let g=c.createRadialGradient(u-.32*h,v-.47*h,.02*h,u-.13*h,v-.18*h,h*1.23);
 g.addColorStop(0,shade(k,.44));g.addColorStop(.44,k);g.addColorStop(.86,shade(k,-.21));g.addColorStop(1,shade(k,-.08));
 disc(u,v,h,g);if(gloss&&h>4)ellipse(u-h*.32,v-h*.55,h*.19,h*.095,'#ffffff9c')
}
function pipe(pts,k,w,arrow=false,dotted=false){
 let p=pts.map(e=>P(...e)),thick=p[Math.floor(p.length/2)][2]*gain*w;
 if(thick<.12)return;
 if(dotted)c.setLineDash([thick*1.3,thick*2.2]);
 poly(p,null,k,thick,false);c.setLineDash([]);
 if(arrow){const [x,y]=p.at(-1),[a,b]=p.at(-2),rot=atan2(y-b,x-a);
 let d=thick*2.2;line(x,y,x-d*cos(rot-.56),y-d*sin(rot-.56),k,.82*thick);line(x,y,x-d*cos(rot+.56),y-d*sin(rot+.56),k,.82*thick)}
}
function sample(fn,n=26){return Array.from({length:n+1},(_,j)=>fn(j/n))}
function wire(a,b,up,k,w,p=null,arr=true,arcZ=0){
 const fn=t=>[mix(a[0],b[0],t),mix(a[1],b[1],t)+4*t*(1-t)*up,mix(a[2],b[2],t)+4*t*(1-t)*arcZ];
 pipe(sample(fn),k,w,arr);
 if(p!==null){ball(...fn(mod(p)),w*1.43,paper);ball(...fn(mod(p)),w*.97,k)}
}
const corners=new Map();
function rectShape(w,d,r,n=5){
 r=clamp(r,.01,min(w,d)*.499);
 let key=w+' '+d+' '+r+' '+n;if(corners.has(key))return corners.get(key);
 let q=[];for(let j=0;j<4;j++)for(let a=0;a<=n;a++){
 let th=(j+a/n)*PI*.5;
 q.push([(j===0||j===3?1:-1)*(w*.5-r)+r*cos(th),(j<2?1:-1)*(d*.5-r)+r*sin(th)])
 }
 if(corners.size>512)corners.clear();corners.set(key,q);return q
}
// Extruded rounded solids. The side colour follows the light, the rim catches the sky.
function slab(x,y,z,w,d,h,k,r=14,shadowed=false){
 if(min(w,d,h)<.01)return;let [cx,cy,m]=P(x,y+h,z),s=m*gain;
 if(cx+s*(w+d)<-30||cx-s*(w+d)>1630||cy-s*(h+d)<-40&&cy+s*(h+d)<-40||cy-s*(h+d)>945)return;
 if(shadowed)blur(x+11,y-.2,z+18,w*.76,d*.53,.31);
 const shape=rectShape(w,d,r,s*r<5?2:5),top=[],base=[];
 for(let [a,b] of shape){top.push(P(x+a,y+h,z+b));base.push(P(x+a,y,z+b))}
 const left=shade(k,-.26),right=shade(k,-.12);
 let g=grad(cx-w*s*.54,cy,cx+w*s*.54,cy,left,right,shade(k,-.09),shade(k,-.22));
 poly(base,g);
 for(let j=0;j<shape.length;j++){
 let l=(j+1)%shape.length,A=top[j],B=top[l],D=base[j];
 if((B[0]-A[0])*(D[1]-A[1])-(B[1]-A[1])*(D[0]-A[0])>0)continue;
 poly([A,B,base[l],D],g,g,.75)
 }
 let gg=grad(cx-w*.25*s,cy-d*.28*s,cx+.30*w*s,cy+.34*d*s,shade(k,.165),k,shade(k,-.035));
 poly(top,gg,shade(k,.31),clamp(s*1.6,.44,2.4))
}
function stand(x,y,z,w,h,d,k,r=15){
 let sh=rectShape(w,h,r,5),f=sh.map(([a,b])=>P(x+a,y-b,z+d/2)),b=sh.map(([a,b])=>P(x+a,y-b,z-d/2)),[u,v,m]=P(x,y,z);m*=gain;
 let side=shade(k,-.24);poly(b,side);
 for(let j=0;j<sh.length;j++){
 let l=(j+1)%sh.length,A=f[j],B=f[l],D=b[j];
 if((B[0]-A[0])*(D[1]-A[1])-(B[1]-A[1])*(D[0]-A[0])<0)continue;
 poly([A,B,b[l],D],side,side,.78)
 }
 poly(f,grad(u-w*m*.5,v-h*m*.45,u+w*m*.46,v+h*m*.5,shade(k,.13),k,shade(k,-.05)),shade(k,.35),max(.4,1.5*m))
}
function front(x,y,z,fn,flat=false){
 let [u,v,d]=P(x,y,z);if(u<-900||u>2500||d*gain<.01)return;
 c.save();
 if(!flat){let [a,b]=P(x+1,y,z),[e,f]=P(x,y-1,z);c.transform(a-u,b-v,e-u,f-v,u,v)}
 else{c.translate(u,v);c.scale(d*gain,d*gain)}
 fn();c.restore()
}
function face(s,x,y,z,size=28,k=ink,flat=true){front(x,y,z,()=>bold(s,0,0,size,k),flat)}
function tile(x,y,z,w,h,k,s='',size=30,color=ink,d=43){
 blur(x+6,0,z+9,w*.83,43,.11);
 stand(x,y,z,w,h,d,k,min(h*.24,21));
 if(s)face(s,x,y,z+d*.5+1,size,color,false)
}
function bot(x,y,z,k=1){
 local(x,y,z,k,()=>{
  const lift=7*sin(T*2.1);
  blur(-1,1,1,115,58,.25);
  stand(0,68+lift,0,150,131,94,paper,52);
  stand(0,71+lift,48,127,88,9,ink,41);
  for(let j of [-1,1])stand(28*j,71+lift,55,14,30-20*pow(max(0,cos(2.71*T)),36),3,mint,7);
  pipe([[0,128+lift,0],[0,161+lift,0]],blue,7);ball(0,164+lift,0,14,heat)
 })
}
function umbrella(x,y,z,k=1,color=heat){front(x,y,z,()=>paintUmbrella(k,color),true)}
function paintUmbrella(k,color){
 c.scale(k,k);c.beginPath();c.moveTo(0,-58);c.lineTo(0,53);c.bezierCurveTo(0,83,37,85,37,55);c.lineWidth=7;c.strokeStyle=ink;c.stroke();
 c.beginPath();c.moveTo(-81,8);c.bezierCurveTo(-63,-82,65,-82,81,8);for(let j=0;j<3;j++)c.quadraticCurveTo(54-54*j,-10,27-54*j,8);c.fillStyle=color;c.fill();
 poly([[0,-50],[0,-61]],null,ink,6,false);
 c.beginPath();c.moveTo(-27,6);c.quadraticCurveTo(-26,-34,0,-50);c.quadraticCurveTo(25,-25,27,6);c.quadraticCurveTo(0,-10,-27,6);c.fillStyle=shade(color,.26);c.fill()
}
function battery(x,y,z,k=1){
 front(x,y,z,()=>{c.scale(k,k);box(-44,-62,88,124,16,sea);box(-17,-71,34,12,5,sea);poly([[10,-44],[-24,6],[-4,6],[-12,43],[24,-11],[5,-11]],paper)},true)
}

// 离开与进入的两座工作台共用同一台相机。移近时点阵与底座具备相同的透视。
export function resize() {
  const {width, height} = cv.parentElement.getBoundingClientRect()
  const zoomed=cv.parentElement.classList.contains('zoomed')
  const w = min(width*(zoomed ? 2.35 : 1), height*1600 / 660)
  cv.style.width = w + 'px'
  cv.style.height = w * 660 / 1600 + 'px'
  const pixels = clamp(round(w * devicePixelRatio), 900, 2400)
  cv.width = pixels
  cv.height = round(pixels * 660 / 1600)
  c.setTransform(pixels / 1600, 0, 0, pixels / 1600, 0, 0)
  c.lineJoin = c.lineCap = 'round'
}

export function target(x, y, z, w, h, choice) {
  const [u,v,k] = P(x,y,z)
  targets.push({u,v,w:w*k,h:h*k,choice})
}
export function pick(e) {
  const b = cv.getBoundingClientRect()
  const x = (e.clientX - b.left) * 1600 / b.width
  const y = (e.clientY - b.top) * 660 / b.height
  return targets.find(obj => abs(x-obj.u)<obj.w/2 && abs(y-obj.v)<obj.h/2)?.choice
}

export function render(scene, tone, frame, prev, progress) {
  const shift = ease(progress)
  c.clearRect(0,0,1600,660)
  targets = []
  const dist = 1720 + 520*sin(shift*PI)
  const yaw = .033*sin(.33*frame.t+.7) + .11*sin(shift*PI)
  const cam = x => camera(x,207,0,dist,yaw,.297+.11*sin(shift*PI),1580,310)
  cam(shift*2000)
  for(let i=-12;i<=12;i++) for(let j=-10;j<=5;j++) {
    const [u,v,k] = proj(round(cp.x/102)*102+i*102,-63,j*102)
    if(u>0 && u<1600 && v<660) disc(u,v,1.9*k,'#6488aa40')
  }
  function table(view, data, x) {
    T = data.t
    cam(x)
    blur(8,-64,0,904,116,.25)
    slab(0,-57,0,1390,480,34,tone,64)
    slab(0,-37,0,1410,490,37,paper,66)
    for(const sign of [-1,1]) {
      for(let i=0;i<4;i++) slab(sign*(530+i*26),0,180,14,24,5,i===0?tone:'#c0d2e4',6)
    }
    for(let j=-2;j<=2;j++) ball(j*31,-18,246,j?5:7,j?'#9fb5d1':tone,false)
    view.draw(data)
  }
  if(prev && shift<1) table(prev.view,prev.data,2000*shift)
  table(scene,frame,2000*(shift-1))
  if(shift<1) targets=[]
}

export function pill(text,x,y,z,color=ink,size=30,fg=paper) {
  front(x,y,z,()=>{
    c.font='650 '+size+'px system-ui, "PingFang SC", "Microsoft YaHei", sans-serif'
    const w=c.measureText(text).width+size*1.25
    box(-w/2,-size*.88,w,size*1.76,size*.8,color)
    bold(text,0,0,size,fg)
  },true)
}
export function device(x,y,z,w,h,color,title,value,unit='') {
  tile(x,y,z,w,h,paper,'',0,ink,52)
  front(x,y,z+28,()=>{
    box(-w/2+13,-h/2+13,w-26,h-26,18,color)
    bold(title,0,-h*.22,29,shade(color,.82))
    bold(value,0,unit?0:h*.115,unit?52:50,paper)
    if(unit)bold(unit,0,h*.23,26,shade(color,.74))
  })
}
export function pulse(a,b,lift,color,t,width=7) {
  wire(a,b,lift,shade(color,.58),width+3,null,false)
  wire(a,b,lift,color,width,t,true)
}
export function row(n,spacing,center=0) {
  return Array.from({length:n},(_,i)=>center+(i-(n-1)/2)*spacing)
}
export { blue, ink, muted, paper, sea, mint, saffron, heat, red, gray, violet, cloud, ice,
  c, cv, phase, smooth, mix, mod, clamp, shade, alpha, local, front, ball, pipe, wire, slab, stand,
  face, tile, bot, umbrella, battery, bold, box, line, disc, poly, grad, glow }
