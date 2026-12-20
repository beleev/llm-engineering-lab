import {
  ink, paper, sea, blue, saffron, violet, gray, heat, muted, red,
  tile, face, row, front, box, device, pill, target, pulse, bot,
  umbrella, battery, ball, pipe, line, stand, mix, disc, c, shade,
  mod
} from '../draw.js'
import {
  attend, dot, rotated
} from '../calculations.js'

const labels=['下雨','明天','出门']
const colors=[blue,sea,violet]
const keys=[[2,0],[0,2],[.5,.5]]
const values=[[1,0],[0,1],[.5,.5]]
const queries=[[2,0],[0,2]]
const queryNames=['找天气','找时间']
const pct=n=>(100*n).toFixed(1)+'%'
const vector=a=>'['+a.map(x=>+x.toFixed(2)).join(', ')+']'
const read=(i=0,temp=1)=>attend(queries[i],keys,values,temp)
const clues=['外面下雨了','手机快没电了','快递到了']
const answers=['伞','充电宝','取件码']
const temps=[.5,.75,1,1.25,1.5,1.75,2,2.25,2.5]
const weight=i=>read(0,temps[i]).weights[0]
const mask=i=>attend(queries[0],[...keys,[4,0]],[...values,[1,0]],1,i?3:4)
const carry=i=>attend(queries[0],keys,[[1-i,i],...values.slice(1)])
const places=[[1,3],[4,6],[4,8],[4,4]]
const theta=p=>p*Math.PI/9
const score=i=>dot(...places[i].map(p=>rotated(theta(p))))

function prop(x,y,z,i,t) {
  if(i===0) {
    for (const [dx,dy,r] of [[-70,0,45],[5,35,66],[67,3,47],[-8,-8,54]])ball(x+dx,y+dy+77,z,r,paper,false)
    for(let j=0;j<5;j++) {
      const v=mod(.8*t+j*.48), X=x-76+38*j, Y=y+20-v*75
      pipe([[X,Y,z],[X-6,Y-16,z]],blue,8)
    }
  } else if(i===1) battery(x,y+25,z,1.45)
  else {
    tile(x,y+42,z,180,136,'#ffbd78')
    stand(x,y+42,z+26,36,136,2,heat,3)
    tile(x-54,y+20,z+31,52,40,paper)
  }
}
function context({i,t,u},quiz=false) {
  const change=1-u, k=colors[i]
  const y=332, z=-45
  const xs=[-423,-81,144,350,565]
  pulse([xs[0],y+44,z],[350,y+48,z],98,k,t*.41,9)
  for (const [j,s] of [clues[i],'出门','记得','带','？'].entries()) {
    const w=[402,224,184,158,159][j]
    tile(xs[j],y+(j===0?change*42:0),z,w,104,j===3?saffron:j===0?k:paper,s,48,j?ink:paper)
  }
  target(xs[0],y,z,450,144,(i+1)%(quiz?3:2))
  prop(-488,101,15,i,t)
  bot(-185,11,25,1.11)
  pulse([-64,102,35],[75,102,35],20,blue,t*.66)
  tile(309,101,30,423,127,paper,answers[i],55,ink)
  if(i===0)umbrella(616,99,55,1.13)
  if(i===1)battery(614,98,55,1)
  if(i===2)face('568',609,105,56,47,violet)
  target(336,100,30,600,184,(i+1)%(quiz?3:2))
}
function match({i,t,u,from}) {
  const {scores}=read(i)
  device(-488,236,0,330,340,ink,'查询 Q',vector(queries[i]),queryNames[i])
  for(const [j,y] of row(3,-166,245).entries()) {
    const col=colors[j], active=i===j
    const strength=mix(read(from).scores[j],scores[j],u)
    pulse([-289,240,0],[-75,y,0],0,active?col:gray,t*.64+j*.17,4+strength*3)
    tile(90,y,0,275,103,active?col:paper,labels[j],42,active?paper:ink)
    face('K '+vector(keys[j]),364,y,12,34,muted)
    pill(scores[j].toFixed(2),586,y,18,active?col:muted,35)
    if(j<2)target(88,y,0,310,134,j)
  }
  target(-481,235,0,359,319,1-i)
}
function probabilities({i,from,t,u},hide=false) {
  const cur=hide?mask(i):read(0,temps[i])
  const old=hide?mask(from):read(0,temps[from])
  const list=hide?[...labels,'伞']:labels
  const xs=row(list.length,hide?251:312,-153)
  for (let j=0;j<list.length;j++) {
    const x=xs[j], val=cur.weights[j], col=hide&&j===3?(i?gray:heat):colors[j]
    const height=mix(old.weights[j],val,u)*304
    tile(x,56,29,201,90,j===3?col:paper,list[j],40,ink,41)
    stand(x,259,-29,114,298,32,'#d4e4f4',25)
    stand(x,112+height/2,0,118,Math.max(6,height),36,col,23)
    face(pct(val),x,464,0,39,j===3&&i?muted:shade(col,-.18))
    if(j===3) {
      pill(i?'遮住':'未来',x,270,31,i?red:ink,30)
      target(x,244,0,228,470,1-i)
    }
  }
  device(527,239,0,320,340,ink,hide?'候选位置':'温度 T',hide?(i?'只看前文':'偷看答案'):temps[i], '总权重 100%')
  target(525,240,0,320,350,hide?1-i:(i+1)%temps.length)
}
function mixing({i,t,u,from}) {
  const part=carry(i)
  const prev=carry(from)
  const vals=[[1-i,i],...values.slice(1)]
  for (const [j,y] of row(3,-160,246).entries()) {
    const col=colors[j]
    tile(-503,y,0,298,105,col,labels[j]+'　'+pct(part.weights[j]),33,paper)
    tile(-159,y,0,295,105,paper,'V '+vector(vals[j]),38,ink)
    pulse([7,y,0],[255,250,0],0,col,t*.5+j*.28,4+12*part.weights[j])
  }
  pill('加权汇总',460,429,0,ink,33)
  tile(465,270,0,394,151,paper,vector(part.output),53,ink)
  const portion=mix(prev.output[0],part.output[0],u)
  front(461,120,0,()=>{
    box(-187,-25,374,50,17,sea)
    box(-187,-25,374*portion,50,17,blue)
  })
  target(-157,405,0,322,136,1-i)
}
function dial(x,tag,angle,color) {
  front(x,252,0,()=>{
    disc(0,9,159,'#9ab4cd')
    disc(0,0,159,paper)
    disc(0,0,137,'#e4f1fc')
    for(let j=0;j<36;j++){
      const [a,b]=rotated(j*Math.PI/18)
      line(125*a,125*b,136*a,136*b,gray,j%3?2:5)
    }
    c.beginPath();c.arc(0,0,76,0,-angle,true);c.strokeStyle=shade(color,.44);c.lineWidth=12;c.stroke()
    const [a,b]=rotated(angle)
    line(0,0,116,0,gray,3)
    line(0,0,a*113,-b*113,color,11)
    disc(a*113,-b*113,14,color)
    disc(0,0,16,ink)
  },true)
  pill(tag,x,39,30,color,32)
}
function rope({i,u,from}) {
  places[i].forEach((p,j)=>dial(-474+396*j,(j?'K':'Q')+' · 位置 '+p,theta(mix(places[from][j],p,u)),colors[j]))
  const delta=places[i][1]-places[i][0]
  device(411,233,0,454,345,ink,'旋转后点积',score(i).toFixed(3),'相差 '+delta+' 格 · '+delta*20+'°')
  target(-292,247,0,783,386,(i+1)%4)
}
function heads({i,t}) {
  for (const [j,x] of row(3,423).entries()) {
    tile(x,427,-34,288,86,paper,labels[j],42)
    for (let n=0;n<2;n++) {
      if (i!==2&&i!==n) continue
      const w=read(n).weights[j]
      pulse([x+(n-.5)*46,375,-19],[(n-.5)*696,168,16],0,colors[n],t*.58+j*.19,2+w*15)
    }
  }
  for (const [n,x] of [-348,348].entries()) {
    const active=i===n||i===2
    tile(x,102,37,504,111,active?colors[n]:gray,active?queryNames[n]+' · '+labels[n]:'暂时关闭',41,active?paper:muted)
    target(x,100,37,510,129,i===2?n:2)
  }
}

export default {
  clues:{
    hint:'后半句保持不变。换掉前半句，看「带」能用到什么线索。',
    options:clues.slice(0,2),
    result:i=>'看到「'+clues[i]+'」，续写示例变成了「'+answers[i]+'」。',
    detail:'这里是续写示意。后面会用两维向量逐步算出注意力。',
    note:'模型在「带」这个位置需要整合前文。动画把关联简化为一条线，回答是预设的对照示例。接下来把镜头放到一个注意力头内部，用可以核算的二维向量演示。',
    draw:f=>context(f),
  },
  match:{
    hint:'切换查询 Q。让它和三个位置的键 K 做点积，再除以 √2。',
    options:queryNames,
    result:i=>'「'+labels[i]+'」与查询最匹配，缩放后的分数为 '+read(i).scores[i].toFixed(2)+'。',
    detail:'Q 是要找的线索，K 是各位置用于匹配的特征。',
    note:'把「明天要下雨，出门记得带」简化成三个候选线索。为了能手算，Q 和 K 都只有两维，其他位置省略。实际模型用学到的投影从隐藏状态生成这些向量。这里的数值是教学输入。',
    draw:match,
  },
  probability:{
    hint:'固定查询和三个键。拖动温度，看 Softmax 怎么分配权重。',
    slider:'温度', options:temps.map(v=>v.toFixed(2)),track:[2,6,8,0],
    result:i=>'温度为 '+temps[i]+' 时，「下雨」分到 '+pct(weight(i))+'，其余两个位置分享剩余权重。',
    note:'Softmax 先对缩放分数取指数，再除以指数之和。三个权重总和为一，图中百分比独立舍入。温度是为了演示分布如何变尖额外加的，标准缩放点积注意力在这里用温度一。',
    draw:f=>probabilities(f),
  },
  mix:{
    hint:'保持 Q、K 不变，只替换「下雨」携带的值 V。',
    options:['原来的 V','替换第一个 V'],
    result:i=>'「下雨」的权重仍是 '+pct(carry(i).weights[0])+'，输出向量为 '+vector(carry(i).output)+'。',
    note:'键决定如何匹配，值决定读取什么。把每个 V 乘以所在位置的权重，再逐维求和。蓝绿条表示输出的两个分量。为方便比较，这组示例让每个 V 的两个分量相加等于一。',
    draw:mixing,
  },
  mask:{
    hint:'训练时原文中已有「伞」。切换因果遮罩，检查它能否影响预测。',
    options:['允许偷看','因果遮罩'],
    result:i=>'未来位置「伞」的权重为 '+pct(mask(i).weights[3])+(i?'，权重已重新分给可见位置。':'，模型可能直接抄到答案。'),
    note:'在 Softmax 之前将未来位置的分数设为负无穷，指数就等于零。此处为了看清泄漏，只画过去的三条线索和一个未来位置，省略了查询位置本身。',
    draw:f=>probabilities(f,true),
  },
  position:{
    hint:'让 Q 和 K 每格旋转 20°。先一起平移，再只移动 K。',
    options:['初始','一起移动','拉远 K','移到同一格'],
    result:i=>'两支指针相差 '+20*(places[i][1]-places[i][0])+'°，点积为 '+score(i).toFixed(3)+'。',
    note:'两支单位向量起初都向右。RoPE 对它们施加与位置有关的旋转，点积中的共同角度会抵消。这里展示一个二维子空间。一般情况下点积仍依赖原始内容，多个子空间还会使用不同频率。',
    draw:rope,
  },
  heads:{
    hint:'打开不同的注意力头，看它们怎样从同一段话读取不同的信息。',
    options:['天气头','时间头','两个都开'],
    result:i=>['第一个头偏向「下雨」。','第二个头偏向「明天」。','两个头分别汇总值，再拼接并投影。'][i],
    note:'连线越粗表示权重越大。示例给两组查询起了直观的名字，真实的注意力头由训练产生，通常没有预先指定的分工。每个头都可以有自己的投影矩阵。',
    draw:heads,
  },
  review:{
    hint:'先猜一个续写，再点选前文。想一想，变的是查询、键，还是值？',
    options:clues,
    result:i=>'示例续写「'+answers[i]+'」。前文改变后，键和值都可能改变，后续层的查询也可能改变。',
    note:'把过程连起来。当前位置提供查询，历史位置提供键和值，匹配分数经过遮罩和归一化，再按权重汇总值。注意力的输出还是向量，实际的词预测还要经过后续网络与输出层。',
    draw:f=>context(f,true),
  },
}
