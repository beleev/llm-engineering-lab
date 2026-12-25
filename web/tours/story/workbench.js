import { stage } from '../basic/volume.js'
import { box, label, ln, white } from './art.js'

const shell='#e7f3ff', steel='#819bbe', joint='#243a57', glass='#092142'
const aqua='#48ebdc', gold='#ffb751', blue='#316dce', shadow='#11203a'
const PI=Math.PI

// 同一套空间坐标贯穿开机、视觉定位和设备回读。距离取桌面的横坐标，
// 不从屏幕像素反推。环看或改变视口不改变实验结果。
export const lamps=[-156,156]
export const lampNames=['左灯','右灯']
export const bookX=[-98,98,0]
export function locateBook(place) {
  const distances=lamps.map(x=>Math.abs(x-bookX[place]))
  const target=distances[0]===distances[1]?null:Number(distances[0]>distances[1])
  return {distances,target}
}

function build(s) {
  function put(kind,id,p,size,color,opacity=1,rotate) {
    s.nodes.push({id:'desk-'+id,kind,p,size,color,opacity,rotate})
  }
  const round=(id,p,size,c=shell,turn)=>put('case',id,p,size,c,1,turn)
  const led=(id,p,size,c)=>put('light',id,p,size,c)
  const disk=(id,x,y,z,d,h,c)=>put('disk',id,[x,y,z],[d,h,d],c)
  const spot=(id,x,y,z,w,d,c=shadow,opacity=.4)=>put('halo',id,[x,y,z],[w,1,d],c,opacity)
  function robot(live,look,wave,open) {
    spot('shade',0,.3,5,188,116,shadow,.8)
    disk('dock',0,5,0,106,9,joint)
    disk('ring',0,10,0,103,3,live?aqua:steel)
    disk('stand',0,15,0,101,7,steel)
    disk('waist',0,24,0,66,13,joint)
    round('suit',[0,59,0],[88,78,72])
    round('plate',[0,61,34],[50,32,7],joint)
    for(let i=0;i<4;i++) led('meter'+i,[i*9-13.5,61,38],[5,10+i*2,2],live?(i===3?gold:aqua):steel)
    disk('neck',0,105,0,43,24,joint)
    for(const sign of [-1,1]) {
      const hand=wave&&sign===1, x=sign*51, y=80
      const elbow=[x*1.32,hand?76:52,4]
      const wrist=hand?[93,111,15]:[x*1.34,34,29]
      s.ball('bearing'+sign,[x,y,0],11,joint)
      s.rod('arm'+sign,[x,y,0],elbow,steel,10)
      s.ball('elbow'+sign,elbow,11,joint)
      s.rod('forearm'+sign,elbow,wrist,shell,12)
      s.ball('wrist'+sign,wrist,11,joint)
      round('glove'+sign,[wrist[0],wrist[1]+(hand?13:-4),wrist[2]+7],[26,hand?33:22,23],shell,[0,0,hand?-.33:0])
      if(hand) s.ball('thumb',[82,124,25],6,steel)
    }
    // 屏、耳轴和外壳共用颈部转轴。切到剖面时只升起顶盖。
    const a=look*.28, h=live?148:137
    const pos=(x,y,z)=>[x*Math.cos(a)+z*Math.sin(a),y+h,z*Math.cos(a)-x*Math.sin(a)]
    const rot=[0,a,0]
    round('head',pos(0,open?47:0,0),[137,94,96],shell,rot)
    round('bezel',pos(0,0,34),[127,83,40],joint,rot)
    round('screen',pos(0,0,38),[122,78,37],glass,rot)
    for(const sign of [-1,1]) {
      const x=sign*24+look*6
      put('light','eye'+sign,pos(x,4,57),[live?10:19,live?24:3,3],live?aqua:steel,1,rot)
      if(live) put('light','glint'+sign,pos(x,12,58.4),[6,6,1],white,1,rot)
      round('ear'+sign,pos(sign*68,0,0),[16,48,47],steel,rot)
      round('joint'+sign,pos(sign*75,0,0),[7,32,31],joint,rot)
      round('audio'+sign,pos(sign*79,0,0),[5,18,17],gold,rot)
      for(let i=0;i<3;i++)s.ball('dot'+sign+i,pos(sign*(34+i*4),-13,56),1.32,live?gold:steel)
    }
    if(live)s.cable('smile',pos(-8,-11,57),pos(8,-11,57),aqua,1.65,-6)
    const top=open?47:0
    s.rod('antenna',pos(-30,43+top,-8),pos(-38,64+top,-8),joint,2)
    s.ball('beacon',pos(-38,65+top,-8),6,live?gold:steel)
    if(open)for(let i=0;i<3;i++) {
      round('layer'+i,pos(0,48+11*i,13),[84,6,58],[aqua,blue,gold][i],rot)
    }
  }
  function lamp(i,level,selected) {
    const x=lamps[i], side=i?1:-1, shade=x-side*11, arm=x+side*16
    const color=level<=0?'#64748c':level<=30?'#cd8a32':'#fac253'
    spot('lampShadow'+i,x,.4,20,97,91)
    disk('lampBase'+i,x,5,20,65,9,joint)
    disk('lampTrim'+i,x,10,20,60,3,selected?aqua:steel)
    s.rod('lampArm'+i,[x,9,20],[arm,81,11],joint,3)
    s.rod('lampTop'+i,[arm,81,11],[shade,111,20],joint,3)
    s.ball('hinge'+i,[arm,81,11],5,gold)
    round('switch'+i,[shade,110,20],[18,12,18],joint)
    put('shade','lamp'+i,[shade,92,20],[62,31,62],color)
    disk('shine'+i,shade,76,20,60,3,level?'#fff3b6':steel)
    if(level) {
      put('beam','cone'+i,[shade,39,20],[92,72,92],'#ffe28a',level*.0027)
      spot('pool'+i,shade,12,20,130,115,'#ffd86b',level*.009)
    }
    if(selected) disk('focus'+i,x,1,20,76,1.4,aqua)
  }
  function book(place) {
    const x=bookX[place],z=68
    spot('bookShadow',x,.25,z,98,76,shadow,.67)
    for(const sign of [-1,1])round('cover'+sign,[x,8+sign*6,z],[59,3,49],'#168578')
    round('pages',[x,8,z],[54,10,46],'#fff8e0')
    round('spine',[x-27,8,z],[6,15,49],'#145561')
    round('band',[x+14,15.8,z],[5,1.1,50],gold)
    for(let i=0;i<2;i++)round('title'+i,[x-6,15.8,z-7+i*6],[23-i*5,1,2],shell)
    round('mark',[x+14,7,z+25],[5,15,2],gold)
  }
  function deck(w) {
    round('base',[0,-12,5],[w,19,222],joint)
    round('trim',[0,-4,5],[w+1,3,223],'#46a39f')
    round('top',[0,-2,5],[w,4,222],'#a3bed1')
    for(let i=-2;i<=2;i++)s.rod('etch'+i,[-w*.44,.05,i*32],[w*.44,.05,i*32],'#91afc3',.42)
    for(let i=-Math.floor(w/90);i<=Math.floor(w/90);i++)
      s.rod('etchV'+i,[i*32,.05,-87],[i*32,.05,94],'#91afc3',.42)
    for(let i=0;i<6;i++)led('port'+i,[-w*.36+i*8,-11,116],[5,3,2],i===0?gold:aqua)
  }
  return {robot,deck,book,lamp}
}

// 说明与读数画在独立平面，视角变化时不旋转文字。
export function bench({live=true,look=0,wave=false,open=false,place=null,levels=[80,80],target=null,
  legend,rows,output,caption,accent=aqua,top=false,tap,movable=false}) {
  const s=stage('studio',top ? .04 : -.145,top ? .73 : .245,[11,10,421,235],432)
  const {robot,deck,book,lamp}=build(s)
  const desk=place!=null
  deck(desk?432:256)
  robot(live,look,wave,open)
  if(desk) {
    for(let i=0;i<2;i++)lamp(i,levels[i],i===target)
    const first=s.nodes.length
    book(place)
    if(movable) s.handle={
      ids:s.nodes.slice(first).map(n=>n.id),
      start:[bookX[place],12,68],end:[bookX[1-place],12,68],choice:1-place,
    }
  }
  const view=s.view()
  const h=rows.length===2?65:48
  const readout=rows.map(([key,value],i)=>{
    const y=79+h*i
    return label(491,y,key,'#abc7dd',73,17)+label(586,y,value,white,104,20)+
      ln(459,y+19,633,y+19,'#33536d',1)
  }).join('')
  const click=tap==null?'':'<g data-tap="'+tap+'">'+box(452,210,186,50,'transparent',11)+'</g>'
  const words='<g data-description="">'+box(439,15,211,260,'#122c49',17,'#345572',1)+
    label(544,39,legend,accent,187,19)+readout+
    box(453,211,184,48,accent,11)+label(545,235,output,'#0a2941',171,21)+
    label(218,263,caption,white,416,20)+'</g>'+click
  const grip=movable?'<circle data-grip="" r="24" fill="transparent" />':''
  return {...view,words:words+grip,handle:s.handle,workshop:true,duration:980,
    reference:[{p:[0,108,3],size:[desk?440:247,open?283:238,230]}]}
}
