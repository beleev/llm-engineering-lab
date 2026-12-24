// 六个场景共用同一台小助手。所有标注和可移动物体都采用画布坐标，
// 静态导出、减少动态效果和后退时都可以直接展示确定的终态。
import { box,dot,ln,path,times,label,many } from '../course/ink.js'
export { box,dot,ln,path,times,label,many }
export const ink='#142e54', gray='#466383', white='#ffffff', blue='#255de8',
  sea='#008370', pink='#dc5041', amber='#bc530d', violet='#7045ce', orange='#ff9439'
export const palette=[blue,sea,violet,amber]
export const accents={basic:blue,models:sea,train:'#484ecc',finetune:'#b65a19',infer:violet,agent:'#0a74c6'}
const gradient=(id,stops,side=false)=>`<linearGradient id="${id}" x2="${side?1:0}" y2="${side?0:1}">`+
  many(stops,(c,i)=>`<stop offset="${i/(stops.length-1)}" stop-color="${c}"/>`)+'</linearGradient>'
export const paints='<defs>'+
  gradient('ceramic',[white,'#f9fbff','#e1ebfb'])+
  gradient('rim',['#9aacc7','#d5e2f5','#afc2e0','#e5efff','#8fa6c7'],true)+
  gradient('glass',['#314a75','#112749','#071a34'])+
  gradient('chrome',['#2f426a','#6180a5','#243960'],true)+
  gradient('sky',['#439cff','#9cdfff','#fff6d9'])+
  gradient('ice',['#86a3c8','#d9e7ee','#dcf8ff'])+
  gradient('glaze',['#ffffff47','#ffffff00','#0a183615'])+
  gradient('sun',['#ffe949','#ff9a13'])+
  gradient('mint',['#29dbb0','#00866e'])+
  gradient('blue',['#628eff','#174cd4'])+
  '<radialGradient id="shade"><stop stop-color="#22355b" stop-opacity=".32"/><stop offset="1" stop-color="#294464" stop-opacity="0"/></radialGradient>'+
  '<radialGradient id="signal" cx=".32" cy=".22" r=".8"><stop stop-color="#ffeacf"/><stop offset=".4" stop-color="#ff7c36"/><stop offset="1" stop-color="#df3916"/></radialGradient></defs>'
export const ceramic='url(#ceramic)', glass='url(#glass)', rim='url(#rim)'
export const part=(id,body,stretch=false)=>`<g data-prop="${id}"${stretch?' data-stretch':''}>${body}</g>`
// 画内点击与下方可聚焦按钮走同一条选择路径。
export const tap=(index,body)=>`<g data-tap="${index}">${body}</g>`
export const oval=(x,y,rx,ry,c)=>`<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${c}"/>`
export const shadow=(x,y,rx,ry=12)=>oval(x,y,rx,ry,'url(#shade)')
export const caption=(s,c=ink)=>label(330,264,s,c,625,20)
export const local=(x,y,s,body)=>`<g transform="translate(${x} ${y}) scale(${s})">${body}</g>`
export function slab(x,y,w,h,fill=ceramic,r=13,d=6) {
  const edge=fill===ceramic?rim:fill
  return box(x,y+d,w,h,edge,r)+box(x,y+d,w,h,'#13284325',r)+
    box(x,y,w,h,fill,r,'#ffffff92',1)+box(x,y,w,h,'url(#glaze)',r)
}
export function key(x,y,s,w=54,h=43,bg=ceramic,c=ink,n=22) {
  return slab(x-w/2,y-h/2,w,h,bg,Math.min(12,h*.25),4)+label(x,y,s,c,w-6,n)
}
export function deck(c=blue) {
  const edge='M76 116 Q84 108 115 108 H545 Q576 108 584 116 L651 216 Q666 244 617 244 H43 Q-6 244 9 216Z'
  return shadow(330,251,328,39)+
    '<g transform="translate(0 24)">'+path(edge,'none',0,'',c)+'</g>'+
    '<g transform="translate(0 19)">'+path(edge,'none',0,'',rim)+'</g>'+
    path(edge,white,2,'',ceramic)+
    times(4,i=>ln(43+i*6,202,39+i*6,210,'#aec2df',3)+ln(617-i*6,202,621-i*6,210,'#aec2df',3))+
    times(5,i=>dot(300+i*15,254,3,i===2?'url(#signal)':c))+
    ln(94,254,132,254,c,4)+ln(528,254,566,254,c,4)
}
// 箭头顺着曲线的末段进入目标，留出一段直线，避免粗线和转角吃掉箭尖。
function connector(x,y,u,v,c,w,live,vertical) {
  const dx=vertical?0:Math.sign(u-x), dy=vertical?Math.sign(v-y):0
  const length=Math.min(9+w*.6,Math.abs(vertical?v-y:u-x)*.43)
  const bx=u-dx*length, by=v-dy*length, r=4+w*.55
  const bend=vertical
    ? `${x} ${(y+by)/2} ${bx} ${(y+by)/2}`
    : `${(x+bx)/2} ${y} ${(x+bx)/2} ${by}`
  const d=`M${x} ${y} C${bend} ${bx} ${by}`
  const tip=`M${u} ${v} L${bx-dy*r} ${by+dx*r} L${bx+dy*r} ${by-dx*r} Z`
  return '<g data-link>'+path(d,white,w+2)+path(d,c,w,live?'':'5 5')+
    path(tip,c,1.5,'',c)+
    (live?`<circle data-travel="${d}" r="4" opacity="0" fill="#ff9026" stroke="white" stroke-width="2"/>`:'')+'</g>'
}
export const cable=(x,y,u,v,c=blue,w=4,live=true)=>connector(x,y,u,v,c,w,live,false)
export const down=(x,y,u,v,c=blue,w=3)=>connector(x,y,u,v,c,w,true,true)

export function robot(x,y,s=1,sad=false) {
  return part('bot',local(x,y,s,shadow(0,60,88,16)+
    ln(0,-40,0,-65,'url(#chrome)',6)+dot(0,-68,10,'url(#signal)')+
    slab(-72,-16,144,44,rim,15,4)+slab(-61,-49,122,98,ceramic,39,8)+
    box(-52,-36,104,74,glass,29,'#a7b8d5',2)+path('M-38 -23 Q-2 -35 31 -26','#ffffff33',4)+
    many([-20,20],u=>sad?ln(u-6,-1+u/6,u+6,-1-u/6,'#83f8ec',7):box(u-6,-11,12,23,'#6ff5e0',6))+
    path(sad?'M-7 19 q7 -8 14 0':'M-7 15 q7 7 14 0','#9bf9ee',3)+
    dot(40,-34,3,white)))
}
export function chip(x,y,s=1,c=blue) {
  const prongs=times(8,i=>ln(-49+i*14,-58,-49+i*14,58,rim,8)+ln(-75,-42+i*12,75,-42+i*12,rim,8))
  return part('core',local(x,y,s,shadow(0,59,91,16)+prongs+slab(-66,-49,132,98,glass,15,7)+
    slab(-56,-40,112,80,c,12,4)+box(-47,-32,94,64,'none',8,'#ffffff92',2)+
    times(4,i=>times(3,j=>box(-32+17*i,-23+j*16,12,12,(i+j)%3===0?'#abfce8':'#ffffff90',2)))+dot(-60,41,2,white)))
}
export function dial(x,y,r,angle,c=blue) {
  return shadow(x,y+r,r*1.42,r*.4)+dot(x,y+5,r,rim)+dot(x,y,r,ceramic,white)+
    times(11,i=>{
      const t=(i-5)*.43
      return ln(x+r*.8*Math.sin(t),y-r*.8*Math.cos(t),x+r*.9*Math.sin(t),y-r*.9*Math.cos(t),i===5?ink:gray,1.6)
    })+dot(x,y,r*.69,c)+dot(x,y,r*.69,'url(#glaze)')+
    '<g data-needle="'+angle+'" style="transform-origin:'+x+'px '+y+'px;transform:rotate('+angle+'deg)">'+
    ln(x,y,x,y-r*.52,white,Math.max(3,r*.09))+'</g>'+dot(x,y,4,white)
}
export function weather(x,y,s,rain=true) {
  return local(x,y,s,dot(21,-13,25,'url(#sun)')+
    (rain?oval(-3,14,53,16,rim)+dot(-24,1,22,ceramic)+dot(1,-7,28,ceramic)+
      dot(28,8,20,ceramic)+oval(-3,13,43,13,ceramic)+
      times(3,j=>ln(-21+j*21,34,-26+j*21,46,blue,5)):''))
}
export function parasol(x,y,s=1) {
  return local(x,y,s,ln(0,-49,0,35,ink,5)+path('M0 35 q0 22 -17 15 q-5 -3 -5 -9',ink,5)+
    path('M-56 4 Q-53 -38 0 -42 Q53 -38 56 4 Q39 -7 20 4 Q0 -10 -20 4 Q-39 -7 -56 4Z','#da481b',1,'','#ff712e')+
    path('M-20 4 Q-18 -30 0 -42 Q18 -30 20 4 Q0 -10 -20 4Z','none',0,'','#ffb434')+
    path('M-42 -17 Q-35 -28 -18 -33','#ffdeb6',4))
}
