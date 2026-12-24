import { first,fmt,percent,maxIndex } from './figures.js'
import { dot,vocab } from './model.js'
import { ink,blue,gray,sea,amber,violet } from '../story/art.js'
import { stage,range,scale,add } from './volume.js'

const {f,w}=first
const ids=['h₁','e₂','l₃','l₄']
const colors=[blue,'#009683',violet,'#e76818']
const tones=[blue,violet,sea]
const muted='#b0c5df',ice='#d7e6f9',gold='#f5941b',dark='#203e69'
const lane=i=>(i-1.5)*42
const fields=['q','k','v']
const types=['查询 Q','键 K','值 V']
const zero=[0,0,0]
const coordinate=v=>scale(v,100)
const signed=v=>(v<0?'− ':'+ ')+fmt(Math.abs(v))

// 整层与特写使用同一套四条通路。z 表示输入位置，x 依次经过各个计算，y 分开三类投影。
function lanes(s,run,selected,wide=false,prefix='hell',overviewing=false) {
  const a=wide?1.8:1,x=-241*a,u=-137*a
  range(prefix.length,i=>{
    const z=lane(i), hot=i===selected
    const id='letter'+i
    s.tile(id,[x,0,z],[42,21,33],hot?gold:'#6183af')
    if(wide&&hot) s.grow('normal',0,.35)
    if(hot&&!overviewing) s.tag(id,wide?ids[i]:prefix,amber,-33,wide?20:26,wide?38:65)
    const split=[x+48*a,0,z]
    s.rod('branch'+i,[x+20,0,z],split,hot?gold:muted,hot?3.8:2.5)
    if(wide)s.grow([x+20,0,z],.22,.42)
    s.ball('junction'+i,split,hot?6:4,hot?gold:muted)
    fields.forEach((key,m)=>{
      const y=(1-m)*(wide?78:50),c=tones[m]
      const entry=[u-(wide?67:27),y,z]
      s.cable(key+'in'+i,split,entry,hot?c:muted,hot?3.25:1.2)
      if(wide)s.grow(split,.32,.63)
      const first=[u+(wide?42:-16),y,z]
      if(wide) s.rod(key+'pass'+i,entry,first,hot?c:muted,hot?3:1.3)
      if(wide)s.grow(entry,.54,.78)
      run[key][i].forEach((v,d)=>{
        const h=6+Math.abs(v)*(wide?17:9)
        s.tile(key+i+d,[first[0]+d*(wide?27:18),y+h/2,z],[wide?24:16,h,wide?33:30],c,hot?1:.46)
        if(wide)s.grow(first,.69,.98)
      })
      if(!wide) s.cable(key+'send'+i,[u+28,y+3,z],[-62,0,z],hot?c:muted,hot?2.5:1.1)
    })
  })
  if(wide) fields.forEach((key,m)=>{
    const y=(1-m)*78,c=tones[m]
    const matrix=w['w'+key]
    matrix.forEach((row,i)=>row.forEach((v,j)=>{
      s.tile('w'+key+i+j,[u-16,y+18-i*18,(j-1)*43],[9+Math.abs(v)*25,15,38],c,.85)
      s.grow([u-16,0,(j-1)*43],.22,.62)
    }))
    s.tag('w'+key+'10','W'+key.toUpperCase(),c,-17,-28,48)
    s.tag(key+selected+'2',key.toUpperCase()+['₁','₂','₃','₄'][selected],c,47,0,43)
  })
}

// 在总图里，注意力的柱子是每个查询分给每个位置的份额。换到特写仍保留原来的 id。
function terrain(s,rows,focus,unit,gain) {
  const n=rows.length
  rows.forEach((row,i)=>row.forEach((v,j)=>{
    const front=i===focus
    const x=(j-1.5)*unit,z=lane(i),id='attn'+i+j
    const h=Math.max(.3,gain*v)
    s.tile(id+'pad',[x,-3,z],[unit*.94,5,40],v?(front?'#aac9ee':'#d3e0f1'):'#647e9e',v ? 0.93:.34)
    if(!v)return
    const c=i===2 && j===3?'#e32e50':front?colors[j]:'#90b8e6'
    s.tile(id,[x,h/2,z],[unit*.81,h,33],c,front?1:.72)
    s.grow([x,0,z],.22+j*.07,.75+j*.07)
  }))
  s.deck('score',0,-7,lane((n-1)/2),unit*4+9,42*n+4,n)
}

function mlp(s,run,focus,detail=false) {
  const stretch=detail?2.55:1
  const at=(x,y,z)=>[148+(x-148)*stretch,y,z]
  run.up.forEach((row,i)=>{
    const z=lane(i), hot=i===focus
    const a=at(83,0,z),b=at(227,0,z)
    s.cable('skip'+i,a,b,hot?gold:muted,hot?2.8:1.25,detail?150:105)
    for (let d=0;d<3;d++) {
      const y=(1-d)*(detail?52:29)
      const p=at(103,y,z), q=at(202,y,z)
      s.ball('h'+i+d,p,detail?7.6:5,hot?blue:muted)
      s.ball('out'+i+d,q,detail?7.6:5,hot?sea:muted)
      s.rod('from'+i+d,a,p,hot?blue:muted,hot?1.6:.84)
      s.rod('to'+i+d,q,b,hot?sea:muted,hot?1.6:.84)
      if(!hot) {
        const y2=(1-d)*2*(detail?30:19)
        s.rod('dimIn'+i+d,p,at(151,y2,z),muted,.84)
        s.rod('dimOut'+i+d,at(151,y2,z),q,muted,.84)
      }
      if(hot)row.forEach((v,k)=>{
        const mid=at(151,(2.5-k)*(detail?30:19),z)
        s.rod('in'+d+k,p,mid,v>0?'#869ee4':muted,detail?1.25:.8)
        if(v>0) s.rod('back'+d+k,mid,q,sea,detail?1.9:1.15)
      })
    }
    row.forEach((v,k)=>{
      const p=at(151,(2.5-k)*(detail?30:19),z)
      const c=v>0?violet:'#a8bbd2'
      s.ball('unit'+i+k,p,detail?8:5.9,hot?c:muted,hot?1:.51)
    })
    s.ball('sum'+i,b,detail?10:6,hot?gold:muted)
  })
}

// 进度由读者控制。查询从 l₄ 出发，键和值则从四个不同的深度平面汇入同一行。
function traceLayer(s,t) {
  const z=lane(3)
  const move=(a,b,q)=>add(scale(a,1-q),scale(b,q))
  function travel(id,start,end,c,q,r=5.7) {
    const p=move(start,end,q)
    s.rod(id+'path',start,end,c,1.6,false,.7)
    s.ball(id,p,r,c)
    s.ball(id+'glow',p,r+5,c,.21)
  }
  const from=[-241,0,z],fork=[-193,0,z],arrival=[83,0,z]
  if (t<.12) {
    travel('input',from,fork,gold,t/.12,8)
  } else if (t<.29) {
    fields.forEach((name,m)=>{
      const route=s.nodes.find(n=>n.id===name+'in3')
      const [u,v]=route.via,q=(t-.12)/.17
      const a=move(fork,u,q),b=move(u,v,q),c=move(v,route.end,q)
      s.ball('signal'+name,move(move(a,b,q),move(b,c,q),q),7,tones[m])
    })
  } else if(t<.55) {
    range(4,i=>{
      const pair=[(i-1.5)*29,52*f.attn[3][i]+6,z]
      const q=(t-.29)/.26
      travel('query'+i,[-137,54,z],pair,blue,q)
      travel('lookup'+i,[-137,8,lane(i)],pair,violet,q)
    })
  } else if(t<.74) {
    range(4,i=>travel('value'+i,[-137,-43,lane(i)],arrival,colors[i],(t-.55)/.19,3+14*f.attn[3][i]))
  } else if(t<.93) {
    const q=(t-.74)/.19
    f.up[3].forEach((v,i)=>{
      const mid=[151,(2.5-i)*19,z]
      if(q<.5)travel('unitIn'+i,arrival,mid,violet,2*q)
      else if(v>0)travel('unitOut'+i,mid,[227,0,z],sea,2*q-1)
    })
  } else travel('exit',[227,0,z],[271,0,z],blue,(t-.93)/.07,7)
}

export function overview(run,prefix='hell',progress=0,opening) {
  const open=!run
  run??=f
  const active=prefix.length-1
  const s=stage(open?'transformer':'readout',open?-.31+.61*progress:.23,open ? 0.36+.25*Math.sin(Math.PI*progress):.49,
    open?[52,31,607,215]:[22,24,409,256],open?660:435)
  lanes(s,run,active,false,prefix,open)
  s.deck('layer',2,-62,lane(active/2),550,42*prefix.length,prefix.length)
  terrain(s,run.attn,active,29,52)
  mlp(s,run,active)
  range(prefix.length,i=>{
    const hot=i===active,z=lane(i)
    s.cable('bypass'+i,[-193,0,z],[83,0,z],hot?gold:muted,hot?2.9:1.3,144,hot?1:.47)
    s.rod('read'+i,[55,0,z],[83,0,z],hot?sea:muted,2.2)
    s.ball('add'+i,[83,0,z],6,hot?gold:muted)
    s.rod('toHead'+i,[227,0,z],[271,0,z],hot?blue:muted,2.45,true)
  })
  if(open) {
    // 整座模型保留在原位，每一停只把参与这次计算的部分点亮。
    const areas=[
      /^(letter|branch|junction)/,
      /^(letter3|branch3|junction3|[qkv](in3|3))/,
      /^(q3|k\d|attn3|score)/,
      /^(v\d|attn3|read3|add3|bypass3)/,
      /^(h3|out3|unit3|from3|to3|in\d|back\d|sum3|skip3|add3)/,
      /^(out3|sum3|to3|toHead3)/,
    ]
    const i=opening.index
    for(const n of s.nodes) {
      if(!areas[i].test(n.id)) n.opacity=(n.opacity??1)*(i===0?.51:.21)
    }
    traceLayer(s,progress)
    const mark=(id,t,c,dx,dy,w)=>s.tag(id,t,c,dx,dy,w,true)
    if(i===0) {
      mark('letter3','用最后的 l 来猜',amber,-29,28,145)
      s.tag('letter0','从 h 开始读',gray,-5,-31,114)
      s.tag('toHead3','猜哪一个？',blue,17,21,113)
    } else if(i===1) {
      mark('q31','Q 想找什么',blue,91,-40,117)
      mark('k31','K 能否对上',violet,126,-2,115)
      mark('v31','V 传出内容',sea,91,40,115)
      s.tag('letter3','同一个 l',amber,-16,-41,97)
    } else if(i===2) {
      s.tag('q30','最后的 l 发问',blue,-15,-37,130)
      mark('attn31','分给 e 的最多',sea,-19,-68,133)
      s.tag('attn33','也会看自己',amber,64,34,112)
    } else if(i===3) {
      mark('value1','e₂ 带回 '+fmt(f.attn[3][1]*f.v[1][0]),sea,-17,37,147)
      s.tag('add3','把四份加起来',ink,65,-51,140)
    } else if(i===4) {
      s.tag('add3','绕过这层再相加',amber,-79,-39,156)
      mark('unit30','正数原样通过',violet,19,-30,133)
      s.tag('unit34','负数变成 0',gray,-1,35,118)
    } else {
      mark('toHead3','猜了 '+vocab[maxIndex(f.probs[3])],blue,-2,-32,92)
      s.tag('out31','用最后一行打分',ink,-92,41,151)
    }
    s.flow(opening.flow,[blue,violet,sea,sea,violet,amber][i])
  } else {
    const probs=run.probs[active],best=maxIndex(probs)
    const source=maxIndex(run.attn[active])
    s.tag('attn'+active+source,'最关注第 '+(source+1)+' 格',blue,4,38,124,true)
    s.tag('toHead'+active,'给字母打分',sea,14,-33,115)
    s.describe('只用最后一行选概率最高的字母',prefix+' 追加 '+vocab[best]+'  →  '+prefix+vocab[best],blue)
    s.text(550,22,'下一字母',ink,184,21)
    probs.forEach((v,i)=>{
      const c=i===best?blue:i===3?sea:gray
      s.text(457,63+i*32,vocab[i],c,36,20)
      s.rod('prob'+i,[275,8+12*(i-3),lane(active)],[281+v*95,8+12*(i-3),lane(active)],c,3)
      s.text(585,63+i*32,percent(v),c,123,21)
    })
    s.text(529,264,prefix+'  →  '+vocab[best],ink,226,24)
  }
  return s.view()
}

export function targets() {
  const s=stage('tasks',.62,.78,[42,20,399,254])
  terrain(s,f.attn.map((r,i)=>r.map((p,j)=>j<=i ? 0.52:0)),3,62,39)
  s.tag('attn00','先读到 h',blue,-41,-21,97)
  s.tag('attn30','这一排读到 hell',amber,-38,20,151,true)
  s.tag('attn13pad','挡住后文',gray,21,-28,100)
  s.describe('每往前读一格，就多出一道预测题','输入 h e l l　→　答案 e l l o')
  s.panel('能看见 → 猜',[...ids.map((_,i)=>['hell'.slice(0,i+1),'ello'[i],colors[i]])],'四行一起算')
  return s.view()
}

// 这里的三个坐标就是模型的三个分量，几何计算只做一次统一缩放。
function axes(s,r=105) {
  for(let i=0;i<3;i++){
    const unit=[0,0,0];unit[i]=1
    s.rod('axis'+i,scale(unit,-r),scale(unit,r),'#879fc4',1,true)
  }
  for(let j=-4;j<=4;j++) if(j) {
    const a=r*j/4
    s.rod('xz'+j,[-r,0,a],[r,0,a],'#abc3de',.6,false,.38)
    s.rod('zx'+j,[a,0,-r],[a,0,r],'#abc3de',.6,false,.38)
  }
  s.ball('origin',zero,4,dark)
}

export function positions(added) {
  const s=stage(added?'position':'lookup',added ? 0.67:.9,.22)
  axes(s,72)
  const start=coordinate(w.tok[2])
  s.rod('word',zero,start,blue,2.7,true)
  s.tag('word',added?'字母 l':'两个 l 完全重合',blue,-8,23,added?78:151,true)
  if(added) [2,3].forEach(i=>{
    const p=coordinate(f.x[i])
    s.rod('offset'+i,start,p,colors[i],1.45,true)
    s.grow(start,.04,.55)
    s.rod('position'+i,zero,p,colors[i],2.45,true)
    s.grow(zero,.35,.96)
    s.face('slice'+i,zero,start,p,colors[i])
    s.tag('position'+i,i===2?'第 3 格的 l':'第 4 格的 l',colors[i],36,i===2?-13:14,111)
  })
  const gap=Math.hypot(...add(f.x[2],scale(f.x[3],-1)))
  const values=added?f.x[3]:w.tok[2]
  if(added)s.describe('字母相同，位置不同，终点就分开了','第 4 格　'+fmt(w.tok[2][0])+' '+signed(w.pos[3][0])+' ≈ '+fmt(f.x[3][0]),amber)
  else s.describe('按字母编号查表，两次都读到同一行','第 3 格和第 4 格都查编号 2')
  s.panel(added?'位置相加后的 l₄':'两个 l 共用一行',values.map((v,j)=>['第 '+(j+1)+' 项',fmt(v),added?amber:blue]),
    '相距 '+fmt(added?gap:0),added?violet:blue)
  return s.view()
}

export function norm() {
  const s=stage('norm',.71,.31)
  axes(s,115)
  const end=coordinate(f.first.out[3])
  s.rod('normal',zero,end,blue,4,true)
  s.grow(zero,.25,.93)
  s.rod('position3',zero,coordinate(f.x[3]),gold,6,true)
  s.tag('normal','归一化后',blue,38,5,92)
  s.tag('position3','原输入',amber,59,-7,78)
  const len=a=>fmt(Math.hypot(...a))
  s.describe('三个数除以同一尺度，箭头方向不变','第一项　'+fmt(f.x[3][0])+' ÷ '+fmt(f.first.rms[3])+' ≈ '+fmt(f.first.out[3][0]))
  s.panel('沿原方向伸长',[['原长度',len(f.x[3]),amber],['除以',fmt(f.first.rms[3])],['新长度',len(f.first.out[3]),blue]],'约为 √3')
  return s.view()
}

export function split(i) {
  const s=stage('split',.69,.31,[46,13,394,266])
  lanes(s,f,i,true)
  s.describe('同一行输入，分别乘三张不同的表',ids[i]+' 的首项　'+fields.map(k=>k.toUpperCase()+' '+fmt(f[k][i][0],2)).join('　'))
  s.panel(ids[i]+' 的三条路',[['查询 Q','想找什么',blue],['键 K','能否对上',violet],['值 V','传出什么',sea]],'共用 3 张权重表')
  return s.view()
}

export function multiply(i,m) {
  const s=stage('multiply',-.45,.75,[64,19,402,254])
  const key=fields[m], c=tones[m], data=f.first.out[i],matrix=w['w'+key]
  const products=data.map((v,r)=>v*matrix[r][0])
  // 前后三行对应三个输入分量，每列把三项贡献加到一个输出端。
  range(3,r=>{
    const z=70*(r-1)
    s.tile('operand'+r,[-131,0,z],[27,12,32],dark)
    s.tag('operand'+r,fmt(data[r]),ink,-47,1,71)
    range(3,d=>{
      const amount=data[r]*matrix[r][d]
      const h=Math.abs(amount)*117
      const x=(d-1)*62
      const p=[x,Math.sign(amount)*h/2,z]
      s.tile('w'+key+r+d,p,[51,h,42],d?muted:amount<0?colors[3]:blue,d ? 0.55:1)
      if(!d) s.rod('multiply'+r,[-118,0,z],[x,0,z],gold,1.9)
      s.cable('join'+r+d,[x,Math.sign(amount)*h,z],[x,0,129],d?muted:c,d ? 0.85:1.7,0,d ? 0.22:.62)
    })
  })
  s.tile('plane',[0,0,0],[181,1,187],'#b9ceef',.23)
  range(3,d=>s.tile(key+i+d,[(d-1)*62,0,129],[50,16,25],d?muted:c))
  s.tag(key+i+'0','相加得 '+fmt(f[key][i][0]),c,20,25,146,true)
  s.describe('左边三个数，逐个乘这一列的权重',fmt(products[0])+' '+signed(products[1])+' '+signed(products[2])+' ≈ '+fmt(f[key][i][0]),c)
  s.panel(types[m]+' 的第一项',products.map((v,j)=>['乘 '+fmt(matrix[j][0],2),fmt(v),v<0?amber:blue]),'相加  '+fmt(f[key][i][0]),c)
  return s.view()
}

// K 在 Q 方向上的带符号投影是唯一影响这个点积的分量。
export function matchInfo(i) {
  const q=f.q[3],k=f.k[i],qLength=Math.hypot(...q)
  const product=dot(q,k),projection=product/qLength
  const angle=Math.acos(projection/Math.hypot(...k))
  return {q,k,qLength,product,projection,angle,degrees:angle*180/Math.PI}
}
export function match(i) {
  const s=stage('match',1.42,.92,[35,33,390,249])
  const {q,k,qLength,projection,product,degrees,angle}=matchInfo(i)
  const x=scale(q,1/qLength)
  const side=add(k,scale(x,-projection))
  const y=scale(side,1/Math.hypot(...side))
  const z=x.map((_,i)=>x[(i+1)%3]*y[(i+2)%3]-x[(i+2)%3]*y[(i+1)%3])
  // 半透明平面分开正分和负分。平面内的向量和查询正交。
  const point=(u,v)=>add(scale(y,u),scale(z,v))
  const plane=[point(-64,82),point(111,82),point(111,-82),point(-64,-82)]
  range(2,j=>s.face('plane'+j,plane[0],plane[j+1],plane[j+2],blue,.13))
  range(4,j=>{
    s.rod('edge'+j,plane[j],plane[(j+1)%4],'#95b7e7',1)
    s.rod('key'+j,zero,coordinate(f.k[j]),j===i?violet:muted,j===i?3.5:1.8,true)
    s.grow(zero,.18+.06*j,.72+.06*j)
  })
  const foot=scale(x,projection*100)
  const end=coordinate(k)
  s.rod('axis',zero,scale(x,-140),muted,1.3)
  s.tag('edge0','零分平面',blue,27,28,87)
  s.rod('query',zero,coordinate(q),blue,3.8,true)
  s.grow(zero,0,.5)
  s.tag('query','Q₄ 想找什么',blue,-15,-23,125,true)
  s.ball('keyEnd',end,3,violet)
  s.tag('keyEnd','拿 '+ids[i]+' 的 K 来比',violet,15,i<2?24:-23,146)
  s.face('triangle',zero,end,foot,violet,.18)
  s.rod('drop',end,foot,gold,1.45)
  s.rod('projection',zero,foot,colors[3],3.2)
  s.ball('foot',foot,5,gold)
  const arc=j=>add(scale(x,31*Math.cos(angle*j/24)),scale(y,31*Math.sin(angle*j/24)))
  range(24,j=>s.rod('arc'+j,arc(j),arc(j+1),gold,1.3))
  const rank=1+f.scores[3].filter(v=>v>f.scores[3][i]).length
  s.describe(i===1?'四个键都在负侧，e 离零分平面最近':'看橙色投影，反向伸得越长分越低',
    ids[i]+' 得 '+fmt(f.scores[3][i])+' 分，四格中排第 '+rank,violet)
  s.panel('Q₄ 与 '+ids[i]+' 的键',[['夹角',fmt(degrees,1)+'°',violet],['投影',fmt(projection),amber],
    ['点积',fmt(product)],['除以','√3']],'得分 '+fmt(f.scores[3][i]))
  return s.view()
}

export function causal(run,mask) {
  const s=stage('mask',.56,.85,[25,20,395,268])
  terrain(s,run.attn,2,65,115)
  s.tag('attn20pad','第 3 格在预测',violet,-54,12,128)
  const p=run.attn[2][3]
  s.tag(p?'attn23':'attn23pad',p?percent(p):'不可见',p?'#bd2139':gray,31,-24,77)
  const raw=run.masked[2][3]
  const denom=run.masked[2].reduce((a,b)=>a+Math.exp(b),0)
  s.describe(['先把未来位置的分数改成负无穷','填 0 分，未来反而分走最多','不遮挡，答案就提前进了输入'][mask],
    '取指数后　'+fmt(Math.exp(raw))+' ÷ '+fmt(denom)+' ≈ '+percent(p),mask?'#bc324f':sea)
  s.panel('l₃ 能偷看 l₄ 吗',[['分数',fmt(raw)],['取指数',fmt(Math.exp(raw))],['行总和',fmt(denom)]],
    mask?'泄露 '+percent(p):'未来份额  0%',mask?'#bc324f':sea)
  return s.view()
}

export function shares(run,exponent=false) {
  const s=stage(exponent?'exp':'shares',exponent?-.69:-.36,exponent ? 0.52:.65,[21,14,404,251])
  const data=run.masked.map(row=>row.map(Math.exp)), values=exponent?data:run.attn
  const sum=data[3].reduce((a,b)=>a+b,0)
  terrain(s,values,3,64,104)
  range(4,j=>{
    s.tag('attn3'+j+'pad',ids[j],values[3][j]?colors[j]:gray,0,24,43)
  })
  const i=maxIndex(values[3])
  s.tag('attn3'+i,exponent?fmt(values[3][i]):percent(values[3][i]),colors[i],0,-29,79)
  if(exponent)s.describe('负分也能变成正数，排名保持不变','字母 e　'+fmt(run.scores[3][1])+' 取指数 ≈ '+fmt(data[3][1]),sea)
  else s.describe(['每格除以总和，才是它分到的比例','挡住 h 后，分母变小，e 占得更多','只剩两个 l 分这 100%'][run.attn[3].filter(p=>!p).length],
    ids[i]+'　'+fmt(data[3][i])+' ÷ '+fmt(sum)+' ≈ '+percent(run.attn[3][i]),colors[i])
  s.panel(exponent?'l₄ 这行取指数':'l₄ 分给谁',values[3].map((p,j)=>[ids[j],exponent?fmt(p):percent(p),p?colors[j]:gray]),
    (exponent?'合计 ':'除以 ')+fmt(sum),sea)
  return s.view()
}

export function weighted(run,d) {
  const s=stage('weighted',.33,.14,[21,26,404,240])
  const ps=run.attn[3], terms=[]
  s.tile('level',[0,0,0],[286,1.5,172],'#adcef4',.32)
  range(4,i=>{
    const x=(i-1.5)*67
    const amount=ps[i]*run.v[i][d]
    terms.push(amount)
    range(3,k=>{
      const p=ps[i]*run.v[i][k], h=Math.abs(p)*320
      const z=(k-1)*56
      s.tile('pad'+i+k,[x,0,z],[58,2,50],p===0?gray:muted,.52)
      if(p) {
        s.tile('item'+i+k,[x,p*160,z],[49,h,40],d===k?colors[i]:muted,d===k?1:.28)
        s.grow('attn3'+i,.05+.1*k,.68+.1*k)
      }
    })
    s.tag('pad'+i+2,ids[i],ps[i]?colors[i]:gray,0,32,42)
  })
  const lead=maxIndex(ps),v=run.v[lead][d]
  s.tag('item'+lead+d,terms[lead]>0?'这项拉高总和':'这项拉低总和',colors[lead],20,-36,133,true)
  s.describe('用分到的比例，乘内容的第 '+(d+1)+' 项',
    ids[lead]+'　'+fmt(v)+' × '+percent(ps[lead])+' ≈ '+fmt(terms[lead]),colors[lead])
  s.panel('第 '+(d+1)+' 列的贡献',terms.map((v,i)=>[ids[i],fmt(v),ps[i]?colors[i]:gray]),
    '合计  '+fmt(run.ctx[3][d]),sea)
  return s.view()
}

function hull(s,run,ctx=run.ctx[3]) {
  const points=run.v.map(coordinate)
  const visible=points.map((p,i)=>run.attn[3][i]>0)
  points.forEach((p,i)=>{
    const on=visible[i]
    s.ball('v'+i,p,on?7:4,on?colors[i]:muted)
    s.tag('v'+i,ids[i],on?colors[i]:gray,[17,-28,41,19][i],[23,-17,6,-26][i],43)
    if(!on)return
    for(let j=0;j<i;j++)if(visible[j]) {
      s.rod('hull'+i+j,p,points[j],'#679bc9',1.4)
      for(let k=0;k<j;k++)if(visible[k]) {
        s.face('hull'+i+j+k,p,points[j],points[k],j%2?blue:sea,.105)
      }
    }
  })
  s.ball('ctx',coordinate(ctx),9,dark)
  s.ball('halo',coordinate(ctx),14,blue,.13)
  return points
}

export function sumView(run,original) {
  const s=stage('sum',.27,.63,[36,29,397,254])
  const points=hull(s,original,run.ctx[3])
  const leader=maxIndex(original.attn[3])
  const p=original.attn[3][leader]
  const other=scale(add(coordinate(original.ctx[3]),scale(points[leader],-p)),1/(1-p))
  s.rod('range',other,points[leader],gold,1.9)
  s.ball('min',other,4,gold)
  let current=zero
  const n=original.attn[3].filter(Boolean).length
  const order=n===4?[0,2,1,3]:[0,1,2,3]
  for(const i of order) if(run.attn[3][i]) {
    const next=add(current,scale(points[i],run.attn[3][i]))
    s.rod('contrib'+i,current,next,colors[i],2.04,true)
    const phase=order.indexOf(i)*.17
    s.grow(current,phase,phase+.25)
    current=next
  }
  s.rod('result',zero,current,dark,2.25,true)
  s.grow(zero,.76,1)
  s.tag('ctx','加权后的结果',ink,-16,-73,135,true)
  const share=run.attn[3][leader]
  s.describe(share===1?'只读一个位置，终点就落在它上面':share===0?'去掉这份内容，终点留在其余点之间':'份额越多，合成点越靠近这个顶点',
    ids[leader]+' 占 '+percent(share)+'　→　第一项 '+fmt(run.ctx[3][0]),colors[leader])
  s.panel('合成点的三个数',current.map((v,i)=>['第 '+(i+1)+' 项',fmt(v/100),blue]),
    ['范围　线段','范围　三角面','范围　四面体'][n-2],dark)
  return s.view()
}

export function contrast(run,mode,prior) {
  const s=stage('probe',.27,.63,[36,29,397,254])
  const points=hull(s,run),before=coordinate(f.ctx[3]),now=coordinate(run.ctx[3])
  if(run.v[1][0]===0) s.ball('oldV',coordinate(f.v[1]),5,muted,.58)
  points.forEach((p,i)=>{
    const a=run.attn[3][i]
    if (a) s.rod('pull'+i,p,now,colors[i],1+8*a)
  })
  if(run.attn[3][1]!==f.attn[3][1] || run.v[1][0]===0) {
    s.ball('previous',before,6,'#8395b3')
    s.rod('delta',before,now,gold,2.2,true)
  }
  s.tag('ctx',mode?'新的合成点':'原合成点',ink,-26,-73,126,true)
  const best=maxIndex(run.probs[3])
  const p=run.attn[3][1]
  const contribution=r=>fmt(r.v[1][0]*r.attn[3][1])
  s.describe(['线越粗，从这个位置取的比例越大','只换键，内容不变，分到的比例变小','内容清空了，仍然占着原来的份额','挡住 e，另外三格重新分配份额'][mode],
    mode===0?'e 的第一项　'+fmt(run.v[1][0])+' × '+percent(p)+' ≈ '+contribution(run):
    mode===3?'h 分到　'+percent(prior.attn[3][0])+' → '+percent(run.attn[3][0]):
    'e 的贡献　'+contribution(prior)+' → '+contribution(run),sea)
  if(mode) {
    const source=mode===3?0:1
    s.compare(mode===3?'同看 h 的份额':'同看 e 的份额',
      [[mode===3?'清空 V':'原样',prior.attn[3]],[['原样','换 K','清空 V','遮住 e'][mode],run.attn[3]]],source,colors,
      '混合首项 '+fmt(run.ctx[3][0]),'首选 '+vocab[best]+'   '+percent(run.probs[3][best]))
  }
  else s.panel('改变 e₂ 之后',[['份额',percent(run.attn[3][1]),sea],['V 第一项',fmt(run.v[1][0]),sea],
    ['混合首项',fmt(run.ctx[3][0]),blue],['猜中 o',percent(run.probs[3][3]),blue]],
    '首选 '+vocab[best]+'   '+percent(run.probs[3][best]),best===5?dark:violet)
  // 对照时让镜头固定。清空 V 只移动 e₂，其他三个顶点停在原地。
  return {...s.view(),reference:f.v.map(v=>({p:coordinate(v),size:[14,14,14]}))}
}

export function residual(run,d) {
  const s=stage('residual',-.62,.45,[17,32,401,256])
  terrain(s,run.attn,3,38,47)
  range(4,i=>{
    const z=lane(i),hot=i===3
    s.cable('bypass'+i,[-156,0,z],[165,0,z],hot?gold:muted,hot?4:1.2,168)
    s.grow([-156,0,z],.23,.94)
    s.rod('read'+i,[78,0,z],[165,0,z],hot?sea:muted,hot?4:1.6,true)
    s.ball('add'+i,[165,0,z],hot?13:7,hot?gold:muted)
    s.tile('letter'+i,[-156,0,z],[27,16,32],hot?gold:muted)
    range(3,j=>s.tile('project'+i+j,[111,17*(j-1),z],[21,14,34],hot?sea:muted))
  })
  s.tag('bypass3','两路相加',amber,27,26,96)
  s.tag('letter3','原样绕行',amber,5,31,97)
  s.tag('project32','用 Wₒ 重组',sea,0,-27,119)
  s.describe('把读到的内容，作为修正加回原输入',fmt(run.x[3][d])+' '+signed(run.projected[3][d])+' ≈ '+fmt(run.h[3][d]),amber)
  s.panel('第 '+(d+1)+' 项的两条路',[['绕行',fmt(run.x[3][d]),amber],['经 Wₒ',fmt(run.projected[3][d]),sea]],
    '相加  '+fmt(run.h[3][d]))
  return s.view()
}

export function feed(run,d) {
  const s=stage('feed',.42,.43,[31,19,401,259])
  mlp(s,run,3,true)
  s.tag('h30','输入',blue,-21,-26,57)
  s.tag('unit35','只让正数通过',violet,0,25,132,true)
  s.tag('sum3','加回',amber,22,28,59)
  s.describe('本行 '+run.active[3].filter(x=>x>0).length+' 个单元传出正数，压回三项再加',
    fmt(run.h[3][d])+' '+signed(run.down[3][d])+' ≈ '+fmt(run.block[3][d]),violet)
  s.panel('第 '+(d+1)+' 项的加工',[['先保留',fmt(run.h[3][d]),blue],['经前馈层',fmt(run.down[3][d]),sea]],
    '相加  '+fmt(run.block[3][d]),violet)
  return s.view()
}
