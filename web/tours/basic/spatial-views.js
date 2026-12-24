// 在同一个坐标系内给出各步的物体位置。相邻步骤用相同 id 跟踪同一个量。
import { first,fmt,percent } from './figures.js'
import { dot,vocab } from './model.js'
import { ink,blue,gray,sea,amber,violet,white,label } from '../story/art.js'

const {f,w}=first
const names=['h₁','e₂','l₃','l₄'], colors=[blue,sea,violet,amber]
const roles=['查询 Q','键 K','值 V'], tones=[blue,violet,sea]
const snow='#dce9fb', frost='#b0c7e6', dark='#28466d', coral='#e77438'
const face=[.16,-.23,0]
const mul=(a,n)=>a.map(v=>v*n)
const add=(a,b)=>a.map((v,i)=>v+b[i])
const vec=a=>a.map(v=>fmt(v,3)).join('　')
const range=(n,fn)=>{for (let i=0;i<n;i++)fn(i)}

function layout(name,pivot=[330,145,0]) {
  const nodes=[], words=[]
  const view=()=>({name,pivot,nodes,words:words.join('')})
  const time=(start,end)=>{nodes.at(-1).timing=[start,end]}
  const text=(x,y,s,c=ink,width=185,n=20)=>words.push(label(x,y,s,c,width,n))
  function shape(id,kind,p,size,color,rot=[0,0,0],from) {
    nodes.push({id,kind,p,size,color,rot,from})
  }
  const tile=(id,x,y,z,w,h,d,c,rot=face,from)=>shape(id,'tile',[x,y,z],[w,h,d],c,rot,from)
  const ball=(id,p,r,c)=>shape(id,'bead',p,[r,r,r],c)
  function rod(id,p,end,color,r=1,arrow=false,from) {
    nodes.push({id,kind:arrow?'arrow':'line',p,end,size:[r],color,rot:[0,0,0],from})
  }
  function tag(id,p,s,c=ink,width=100,n=20,dx=0,dy=0) {
    words.push('<g data-follow="'+id+'" data-x="'+p[0]+'" data-y="'+p[1]+'">'+
      label(p[0]+dx,p[1]+dy,s,c,width,n)+'</g>')
  }
  function chip(id,x,y,z,s,c,width=60,height=45,n=22,fg=white,from) {
    tile(id,x,y,z,width,height,16,c,face,from)
    tag(id,[x,y],s,fg,width-5,n)
  }
  // 坐标网格中的每个三元组都使用同一个旋转和等比缩放。
  function grid(cx,cy,z=0) {
    range(9,i=>{
      const k=i-4, c=k===0?'#8ca8cf':'#cfdef0'
      rod('axisA'+i,[cx-121+11*k,cy+9*k-8,z-34*k+38],[cx+121+11*k,cy+9*k+8,z-34*k-38],c,k ? .62 : 1.25)
      rod('axisB'+i,[cx+30*k-44,cy+2*k-36,z+136-9*k],[cx+30*k+44,cy+2*k+36,z-136-9*k],c,k ? .62 : 1.25)
    })
  }
  return {view,text,tile,ball,rod,chip,tag,grid,time}
}

// 片头与片尾共用投影板。先放在四个输入与答案之间，最后退回全景。
function block(s,x,scale) {
  const at=(a,b,c=0)=>[x+a*scale,143+b*scale,c*scale]
  for(let j=0;j<2;j++){
    const dx=j?78:-74,c=j?violet:blue
    s.tile('plane'+j,...at(dx,0,-8),104*scale,157*scale,23*scale,dark,[.15,-.48,.02])
    if(!j) {
      range(4,i=>range(4,k=>s.tile('score'+i+k,...at(dx-33+k*21,-50+i*31+k*2,4+k*10),
        19*scale,22*scale,13*scale,k<=i?['#5cdbd5','#4bafff','#7cc6ff',blue][k]:dark,[.15,-.48,.02])))
    } else {
      range(3,i=>range(6,k=>{
        const a=at(dx-34,-41+i*39,10),b=at(dx+22,-55+k*23,47)
        s.rod('wire'+i+k,a,b,'#9ba4ec',.95*scale)
      }))
      range(3,i=>s.ball('left'+i,at(dx-34,-41+i*39,10),7.4*scale,'#7feae5'))
      range(6,i=>s.ball('unit'+i,at(dx+22,-55+i*23,47),6.7*scale,'#c6a5ff'))
    }
    if(scale>.75)s.text(x+dx*scale,249,j?'加工':'读前文',c,130,20)
  }
  s.rod('layers',at(-12,0,0),at(14,0,0),violet,2.8*scale,true)
}

export function overview(probs) {
  const s=layout(probs?'readout':'transformer')
  const x=probs?156:310
  block(s,x,probs ? .63 : 1)
  s.text(x,29,'Transformer',ink,226,24)
  range(4,i=>{
    s.chip('letter'+i,probs?38:73,65+52*i,18-i*10,names[i],colors[i],probs?44:62,37,21)
    if (!probs) s.rod('entry'+i,[113,65+52*i,0],[174,94+31*i,0],colors[i],2.3,true)
  })
  if (!probs) {
    s.rod('exit',[453,143,0],[510,143,0],blue,3,true)
    s.chip('guess',570,140,12,'?',blue,87,87,45)
    s.text(568,58,'下一个字母',ink,151,21)
  } else {
    s.rod('exit',[247,143,0],[287,143,0],blue,3,true)
    s.text(468,32,'六个候选的概率',ink,286,21)
    range(6,i=>{
      const x=318+i*56,h=116*probs[i]/Math.max(...probs),c=i===3?sea:probs[i]===Math.max(...probs)?amber:gray
      s.tile('bar'+i,x,217-h/2,0,34,h,24,c,[.11,-.29,0])
      s.tag('bar'+i,[x,217-h/2],percent(probs[i]),c,55,17,0,-h/2-18)
      s.text(x,243,vocab[i],c,50,23)
    })
    s.text(151,234,'最后一行',blue,158,19)
  }
  return s.view()
}

export function targets() {
  const s=layout('tasks')
  s.text(210,23,'能读到的字母',ink,253)
  s.text(529,23,'要猜的字母',sea,207)
  range(4,i=>{
    const y=71+i*58
    range(i+1,j=>s.chip(i===3?'letter'+j:'history'+i+j,94+j*87,y,(j-i)*17,names[j],
      j===i?colors[j]:snow,67,41,21,j===i?white:gray,'letter'+j))
    s.rod('entry'+i,[141+i*87,y,0],[475,y,0],colors[i],2.6,true)
    s.chip('answer'+i,529,y,8,'ello'[i],i===3?amber:sea,70,41,23)
  })
  return s.view()
}

// 显示真实向量。相机正视 xy 平面，再沿 y 轴和 x 轴各转一个角度。
function point([x,y,z],center,k,angle=-.52,tilt=.32) {
  const a=x*Math.cos(angle)+z*Math.sin(angle),b=-x*Math.sin(angle)+z*Math.cos(angle)
  return add(center,mul([a,-y*Math.cos(tilt)+b*Math.sin(tilt),y*Math.sin(tilt)+b*Math.cos(tilt)],k))
}

export function positions(added) {
  const s=layout(added?'position':'lookup',[170,137,0]), p=[171,137,0]
  s.grid(171,195,-46)
  s.text(167,22,added?'加上各自的位置':'同一行字母表',ink,275)
  const start=point(w.tok[2],p,176)
  s.rod('word',p,start,blue,4,true)
  s.ball('zero',p,5,dark)
  for(const i of [2,3]) {
    const y=i===2?83:193, t=added?f.x[i]:w.tok[2], end=point(t,p,176)
    if(added) s.rod('offset'+i,start,end,frost,1.4)
    s.rod('position'+i,p,end,added?colors[i]:blue,added?3.6:3.9,true,'letter'+i)
    s.chip('letter'+i,367,y,10,names[i],colors[i],57,43,21)
    s.text(525,y,vec(t),added?colors[i]:blue,235,21)
  }
  s.text(486,25,added?'字母向量 ＋ 位置向量':'查表得到三个数',gray,315)
  s.text(481,258,added?'两个方向已经不同':'两支箭头完全重合',ink,312,20)
  return s.view()
}

export function norm() {
  const s=layout('norm',[167,125,0]), p=[70,63,0]
  s.grid(156,183,-36)
  s.text(163,22,'方向不变，调整长度',ink,302)
  const end=point(f.first.out[3],p,132,-.32,.50)
  s.rod('normal',p,end,blue,3,true)
  s.rod('position3',p,point(f.x[3],p,132,-.32,.50),amber,6,true)
  s.ball('zero',p,6,dark)
  s.text(484,25,'最后一个 l 的三个数',ink,304)
  s.text(369,63,'输入',amber,104)
  s.text(591,63,'归一化后',blue,120)
  range(3,i=>{
    const y=108+i*58
    s.chip('input'+i,368,y,0,fmt(f.x[3][i]),amber,107,40,20)
    s.text(477,y,'÷ '+fmt(f.first.rms[3]),gray,96,18)
    s.chip('normal'+i,590,y,8,fmt(f.first.out[3][i]),blue,109,40,20)
  })
  return s.view()
}

function matrix(s,m,x,y) {
  const key='qkv'[m], a=w['w'+key]
  range(3,i=>range(3,j=>{
    const id=key+i+j, intensity=Math.abs(a[i][j])
    s.tile(id,x+(j-1)*21,y+(i-1)*21+j*1.8,(j-1)*8,19,18,9+intensity*19,
      j?tones[m]:'#eb9c24',[.19,-.32,0],'normal'+i)
  }))
}

export function split(i) {
  const s=layout('split')
  s.text(93,33,names[i]+' 的输入',ink,152,22)
  // 用整块底板与同一个分叉点表示三张矩阵都读取全部三个数。
  s.tile('inputBoard',87,144,-21,140,175,20,snow,[.09,-.1,0])
  range(3,r=>s.chip('normal'+r,89,89+55*r,0,fmt(f.first.out[i][r]),dark,117,40,20))
  s.rod('shared',[150,143,0],[178,143,0],dark,2.6)
  s.ball('fork',[178,143,0],5,dark)
  range(3,m=>{
    const y=53+m*88, c=tones[m], key='qkv'[m]
    s.rod('fork'+m,[178,143,0],[216,y,0],c,2.6,true)
    matrix(s,m,261,y)
    s.rod('output'+m,[310,y,0],[349,y,0],c,2.4,true)
    s.text(489,y-18,roles[m]+'　'+['想找什么','如何匹配','带回什么'][m],c,278,21)
    range(3,k=>s.chip('out'+key+k,396+94*k,y+20,10,fmt(f[key][i][k]),c,82,35,18,white,key+'0'+k))
  })
  s.text(113,257,'整行送入每张表',gray,207,18)
  return s.view()
}

export function multiply(i,m) {
  const s=layout('multiply')
  const key='qkv'[m], c=tones[m], col=w['w'+key].map(row=>row[0])
  s.text(72,28,'输入',ink,126)
  s.text(250,28,'第一列',amber,128)
  s.text(400,28,'三项乘积',c,137)
  range(3,r=>{
    const y=86+64*r
    s.chip('normal'+r,73,y,0,fmt(f.first.out[i][r]),dark,118,46,21)
    s.text(161,y,'×',gray,40,25)
    s.chip(key+r+'0',249,y,12,fmt(col[r]),amber,113,46,21)
    s.time(0,.5)
    s.text(326,y,'=',gray,30)
    s.chip('product'+r,401,y,0,fmt(f.first.out[i][r]*col[r]),snow,103,44,20,ink,key+r+'0')
    s.time(.3+.06*r,.67+.06*r)
    s.rod('sum'+r,[461,y,0],[505,124+25*r,0],c,2.6,true)
    s.time(.69,.94)
  })
  s.text(578,83,'相加',c,128)
  s.chip('out'+key+'0',580,150,14,fmt(f[key][i][0]),c,126,70,25)
  s.text(575,218,key.toUpperCase()+' 第一项',c,156,19)
  s.text(330,264,'整行 '+key.toUpperCase()+'　［ '+vec(f[key][i])+' ］',c,566,21)
  return s.view()
}

// 取 Q 的单位方向作为横轴，把 K 投到 Q 上。转动相机时不改变坐标和计算值。
export function matchInfo(i) {
  const q=f.q[3], k=f.k[i], qLength=Math.hypot(...q)
  const product=dot(q,k), projection=product/qLength
  const angle=Math.acos(projection/Math.hypot(...k))
  return {q,k,qLength,product,projection,angle,degrees:angle*180/Math.PI}
}
export function match(i) {
  const s=layout('match',[176,143,0]), p=[176,143,0]
  const {q,k,qLength,angle,degrees,product,projection}=matchInfo(i)
  const ex=mul(q,1/qLength), e=matchInfo(1)
  const perp=add(e.k,mul(ex,-e.projection)), ey=mul(perp,1/Math.hypot(...perp))
  const ez=ex.map((v,j)=>ex[(j+1)%3]*ey[(j+2)%3]-ex[(j+2)%3]*ey[(j+1)%3])
  const project=v=>[p[0]+dot(v,ex)*99,p[1]-dot(v,ey)*99,99*dot(v,ez)]
  const foot=project(mul(ex,projection))
  s.grid(177,157,-102)
  s.rod('baseline',[36,p[1],0],[321,p[1],0],frost,1)
  for (const j of [0,1,2,3]) {
    const end=project(f.k[j])
    s.rod('key'+j,p,end,j===i?violet:'#b4bfdc',j===i?3.5:1.5,true)
  }
  s.rod('query',p,project(q),blue,3.5,true,'outq0')
  s.ball('zero',p,2,dark)
  s.ball('keyEnd',project(k),1,violet)
  s.tag('keyEnd',project(k),'K · '+names[i],violet,91,19,0,i<2?-19:20)
  s.ball('qTip',project(q),2,blue)
  s.tag('qTip',project(q),'Q · l₄',blue,93,19,-8,-23)
  const to=project(k)
  range(7,j=>s.rod('drop'+j,add(to,mul(add(foot,mul(to,-1)),j/7)),
    add(to,mul(add(foot,mul(to,-1)),(j+.52)/7)),amber,1.25))
  s.rod('projection',foot,p,coral,2.5)
  s.ball('foot',foot,3,amber)
  const side=add(k,mul(ex,-projection))
  const arc=j=>project(add(mul(ex,.29*Math.cos(angle*j/20)),mul(side,.29*Math.sin(angle*j/20)/Math.hypot(...side))))
  range(20,j=>s.rod('arc'+j,arc(j),arc(j+1),coral,1.45))
  s.text(166,21,'橙弧是夹角，橙线是投影',amber,319,18)
  s.text(492,29,'l₄ 与 '+names[i]+' 的匹配',ink,285,22)
  const stats=[['夹角',fmt(degrees,1)+'°'],['带符号投影',fmt(projection)],['点积',fmt(product)]]
  stats.forEach(([name,value],j)=>{
    const y=78+48*j
    s.text(425,y,name,gray,118)
    s.text(562,y,value,j===1?amber:ink,142,22)
  })
  s.chip('score3'+i,500,242,0,'÷ √3　得 '+fmt(f.scores[3][i]),blue,251,48,21)
  return s.view()
}

export function causal() {
  const s=layout('mask')
  s.text(205,19,'去看哪个位置',ink,196,19)
  range(4,i=>{
    s.text(108+i*75,53,names[i],colors[i],64,20)
    s.chip('letter'+i,34,91+49*i,6,names[i],colors[i],46,34,18)
    range(4,j=>{
      const visible=j<=i
      s.chip('score'+i+j,108+j*75,91+i*49,visible?6:-33,visible?fmt(f.scores[i][j],2):'×',
        visible?i===3?blue:snow:'#e3e9f4',66,37,18,i===3?white:visible?ink:gray)
    })
  })
  s.text(505,70,'每行是一道题',ink,246,23)
  s.text(507,127,'×　看不见后文',gray,248)
  s.text(507,180,'蓝色是最后一行',blue,249,20)
  s.rod('row',[520,226,0],[385,226,0],blue,2.3,true)
  return s.view()
}

export function shares(run,exponent=false) {
  const s=layout(exponent?'exp':'shares')
  const ps=run.attn[3], positive=run.masked[3].map(Math.exp)
  s.text(64,25,'位置',ink,97)
  s.text(186,25,'匹配分',ink,118)
  s.text(326,25,'取指数',ink,113)
  s.text(512,25,exponent?'正数的大小':'各自的份额',ink,236)
  range(4,i=>{
    const y=73+i*53, c=ps[i]?colors[i]:gray
    s.chip('letter'+i,64,y,0,names[i],c,62,39)
    s.chip('score3'+i,186,y,0,ps[i]?fmt(run.scores[3][i]):'遮住',snow,109,39,20,ink)
    s.rod('exp'+i,[250,y,0],[276,y,0],c,2,true)
    s.text(324,y,fmt(positive[i]),c,92,21)
    const length=exponent?positive[i]*224:ps[i]*251
    s.tile('rail'+i,509,y,-16,236,22,6,snow,[0,0,0])
    if(length) s.tile('weight'+i,391+length/2,y,0,length,22,12,c,[.28,0,0])
    if(!exponent) s.text(588,y,percent(ps[i]),ink,90,19)
  })
  return s.view()
}

export function weighted(run,d) {
  const s=layout('weighted')
  s.text(133,25,'份额',ink,117)
  s.text(274,25,'V 的第 '+(d+1)+' 项',sea,169)
  s.text(410,25,'贡献',ink,115)
  s.text(579,72,'四项相加',sea,149)
  range(4,i=>{
    const y=74+i*56, p=run.attn[3][i], v=f.v[i][d], c=p?colors[i]:gray
    s.chip('letter'+i,43,y,0,names[i],c,57,40)
    s.text(131,y,percent(p),c,99)
    s.text(196,y,'×',gray,32)
    s.chip('val'+i,271,y,0,fmt(v),snow,101,39,20,ink)
    s.text(340,y,'≈',gray,29)
    s.chip('weight'+i,410,y,0,fmt(v*p),c,102,40,20)
    if (p) s.rod('contrib'+i,[469,y,0],[504,112+i*29,0],c,1.5+p*4,true)
  })
  s.chip('ctx'+d,582,156,0,fmt(run.ctx[3][d]),sea,123,110,25)
  return s.view()
}

export function sumView(run) {
  const s=layout('sum',[171,145,0])
  const parts=run.v.map((v,i)=>mul(v,run.attn[3][i]))
  // 第一、二项几乎反向。交换第二、三项，保留原来的颜色与数值，避免视线上重叠。
  const count=run.attn[3].filter(Boolean).length
  const order=count===4?[0,2,1,3]:[0,1,2,3]
  const points=order.reduce((list,j)=>[...list,add(list.at(-1),parts[j])],[[0,0,0]])
  const [yaw,pitch]=count===4?[-1.38,-1.01]:count===3?[-1.02,1.37]:[.73,-.48]
  const local=points.map(v=>point(v,[0,0,0],1,yaw,pitch))
  const max=j=>Math.max(...local.map(v=>v[j])),min=j=>Math.min(...local.map(v=>v[j]))
  const k=Math.min(269/(max(0)-min(0)),167/(max(1)-min(1)))
  const coords=local.map(v=>add([171-k*(max(0)+min(0))/2,142-k*(max(1)+min(1))/2,-k*(min(2)+max(2))/2],mul(v,k)))
  s.grid(167,192,-96)
  s.text(166,20,'沿箭头首尾相接',ink,294)
  s.ball('zero',coords[0],5,ink)
  order.forEach((i,j)=>{
    if(run.attn[3][i]) {
      s.rod('contrib'+i,coords[j],coords[j+1],colors[i],3.4,true)
      s.time(j*.12,.48+j*.12)
    }
    s.chip('letter'+i,383,71+42*j,0,names[i],colors[i],54,31,18)
    s.text(527,71+42*j,vec(parts[i]),colors[i],229,19)
  })
  s.rod('result',coords[0],coords[4],dark,4.7,true)
  s.time(.8,1)
  s.text(165,264,'深蓝色是合成的向量',dark,304,19)
  s.text(503,23,'每个位置带回的三个数',ink,292)
  s.chip('context',496,249,0,vec(run.ctx[3]),dark,282,40,20)
  return s.view()
}

export function contrast(run) {
  const s=layout('probe')
  const compared=[f,run]
  s.chip('letter1',107,23,0,'观察 e₂',sea,117,33,18)
  s.text(310,23,'原来',gray,165)
  s.text(531,23,'现在',blue,165)
  const rows=['注意力份额','V 第一项','混合后第一项']
  rows.forEach((r,i)=>s.text(110,79+76*i,r,ink,196,20))
  compared.forEach(({attn,v,ctx},i)=>{
    const x=310+i*221
    ;[attn[3][1],v[1][0],ctx[3][0]].forEach((val,j)=>{
      const y=75+j*76, c=!i?gray:[blue,violet,sea][j]
      s.text(x,y-10,j===0?percent(val):fmt(val),c,152,24)
      s.tile('rail'+i+j,x,y+17,-9,177,6,6,snow,[0,0,0])
      const start=x+(j===0?-87:0), extent=val*(j===0?360:244)
      s.tile('tick'+i+j,start,y+17,-1,3,21,4,dark,[0,0,0])
      if(extent) s.tile(i===1&&j===2?'context':'bar'+i+j,start+extent/2,y+17,9,Math.abs(extent),14,12,c,[.27,0,0])
    })
  })
  return s.view()
}

export function residual(run,d) {
  const s=layout('residual')
  s.text(150,25,'原输入第 '+(d+1)+' 项',amber,273)
  s.chip('letter3',58,73,0,'l₄',amber)
  s.chip('old',185,73,0,fmt(run.x[3][d]),amber,131,45)
  s.rod('skip',[259,73,0],[450,120,0],amber,2.7,true)
  s.text(76,124,'混合结果',sea,131,18)
  s.text(221,124,'Wₒ 第 '+(d+1)+' 列',ink,138,18)
  range(3,i=>{
    const y=163+i*44
    s.chip('ctx'+i,74,y,0,fmt(run.ctx[3][i]),sea,111,34,19,white,'context')
    s.text(149,y,'×',gray,30,18)
    s.chip('wo'+i,223,y,0,fmt(w.wo[i][d]),snow,102,34,19,ink)
  })
  s.rod('product',[286,207,0],[312,207,0],sea,2,true)
  s.text(376,163,'乘积之和',sea,119,18)
  s.chip('project',376,207,0,fmt(run.projected[3][d]),sea,111,44,21)
  s.rod('projected',[440,202,0],[469,171,0],sea,2.2,true)
  s.ball('plus',[481,141,0],23,dark)
  s.tag('plus',[481,141],'+',white,45,26)
  s.rod('add',[509,141,0],[531,141,0],blue,2.3,true)
  s.chip('left'+d,596,141,0,fmt(run.h[3][d]),blue,106,54,21)
  s.text(591,82,'新表示',blue,127)
  return s.view()
}

export function feed(run,d) {
  const s=layout('feed')
  s.text(80,21,'归一化前',blue,145)
  s.text(318,21,'扩展与归零',violet,197)
  s.text(565,21,'压回三项',sea,162)
  range(3,i=>{
    const y=86+i*58
    s.chip('left'+i,80,y,0,fmt(run.h[3][i]),i===d?blue:snow,118,46,21,i===d?white:gray)
    s.chip('right'+i,565,y,0,fmt(run.down[3][i]),i===d?sea:snow,118,46,21,i===d?white:gray)
    run.up[3].forEach((u,j)=>{
      const yy=56+34*j
      s.rod('wire'+i+j,[143,y,0],[242,yy,-33+j*13],'#9eb6de',1)
      if(u>0) s.rod('back'+i+j,[392,yy,-33+j*13],[501,y,0],i===d?sea:'#98cfc1',i===d?1.65:1)
    })
  })
  run.up[3].forEach((u,j)=>s.chip('unit'+j,317,56+j*34,-33+j*13,u>0?fmt(u,2):fmt(u,2)+' → 0',
    u>0?violet:snow,139,26,18,u>0?white:gray))
  s.text(330,268,'第 '+(d+1)+' 项加回　'+fmt(run.h[3][d])+' + ('+fmt(run.down[3][d])+') ≈ '+fmt(run.block[3][d]),ink,607)
  return s.view()
}
