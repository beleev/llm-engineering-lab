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
  device(-488,236,0,330,324,ink,'我想找',i?'时间':'天气',i?'哪一天？':'会下雨吗？')
  for(const [j,y] of row(3,-166,245).entries()) {
    const col=colors[j], active=i===j
    const strength=mix(read(from).scores[j],scores[j],u)
    pulse([-289,240,0],[-75,y,0],0,active?col:gray,t*.64+j*.17,4+strength*3)
    tile(90,y,0,275,103,active?col:paper,labels[j],42,active?paper:ink)
    const width=350*strength/Math.max(...scores)
    stand(467,y,0,350,60,12,'#dae6f2',19)
    if(width>1)stand(292+width/2,y,13,width,60,13,active?col:violet,19)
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
      pill(i?'遮住':'答案',x,270,31,i?red:ink,30)
      target(x,244,0,228,470,1-i)
    }
  }
  device(527,239,0,320,340,ink,hide?'练习填空':'合计',hide?(i?'盖住答案':'能看答案'):'100%',hide?'下一词是「伞」':(i<3?'更集中':'更分散'))
  target(525,240,0,320,350,hide?1-i:(i+1)%temps.length)
}
function mixing({i,t,u,from}) {
  const part=carry(i)
  const prev=carry(from)
  const vals=[[1-i,i],...values.slice(1)]
  for (const [j,y] of row(3,-160,246).entries()) {
    const col=colors[j]
    tile(-503,y,0,298,105,col,labels[j]+'　'+pct(part.weights[j]),33,paper)
    tile(-159,y,0,295,105,paper)
    front(-159,y,28,()=>{
      const portion=j===0?1-mix(from,i,u):vals[j][0]
      box(-123,-29,246,58,15,sea)
      box(-123,-29,246*portion,58,15,blue)
    })
    pulse([7,y,0],[255,250,0],0,col,t*.5+j*.28,4+12*part.weights[j])
  }
  pill('最后混在一起',460,420,0,ink,37)
  tile(465,270,0,394,151,paper,'蓝色 '+pct(part.output[0]),48,blue)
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
  places[i].forEach((p,j)=>dial(-474+396*j,(j?'右':'左')+' · 第 '+p+' 格',theta(mix(places[from][j],p,u)),colors[j]))
  const delta=places[i][1]-places[i][0]
  device(411,233,0,454,345,ink,'两根指针','相差 '+delta*20+'°','两个词相隔 '+delta+' 格')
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

function sign(x,y,j) {
  if (j===2) return prop(x,y-3,60,0,1)
  front(x,y,44,()=>{
    if (j===0) {
      box(-85,-83,170,157,20,paper)
      box(-85,-83,170,49,14,heat)
      for (const k of [-1,1]) line(k*50,-94,k*50,-62,ink,12)
      for (let n=0;n<6;n++) box(n%3*41-54,Math.floor(n/3)*38-13,26,25,7,n===1?blue:gray)
    } else {
      disc(0,80,38,'#b7d7e4')
      disc(0,-24,76,sea)
      c.beginPath();c.moveTo(-63,17);c.lineTo(0,83);c.lineTo(63,17);c.fillStyle=sea;c.fill()
      disc(0,-26,31,paper)
    }
  },true)
}

// 三张卡一直留在原处。换问题时只让线的粗细和这次读出的内容变化。
function ask({i,from,u,t}) {
  const xs = row(3,433)
  const words = ['明天','杭州','下雨']
  const questions = ['哪一天？','在哪儿？','天气怎样？']
  for (const [j,x] of xs.entries()) {
    const strength = mix(+(j===from),+(j===i),u)
    const col=colors[j]
    pulse([x,260,0],[x*.21,135,0],0,strength>.45?col:gray,t*.85,4+strength*14)
    sign(x,425,j)
    tile(x,330,30,326,110,strength>.45?col:paper,words[j],61,strength>.45?paper:ink)
    target(x,384,0,359,264,j)
  }
  const x = mix(xs[from],xs[i],u)
  ball(x,239,0,13,colors[i])
  tile(0,64,19,527,123,ink,questions[i],59,paper)
  target(0,68,19,535,154,(i+1)%3)
}


export default {
  ask:{
    hint:'读一句话「明天，杭州会下雨」。换个问题，看看哪条线变粗。',
    options:['问时间','问地点','问天气'],
    result:i=>[
      '问「哪一天」，你会先看「明天」。',
      '句子没变。问「在哪儿」，最有用的词变成了「杭州」。',
      '问天气，就多看「下雨」。给不同词分配不同的关注程度，叫注意力。'
    ][i],
    detail:'粗线表示影响大。细线仍然保留，其他词也可能有用。',
    note:'这是理解注意力的简化例子。每次找的信息不同，各个位置的影响力就不同。真实模型会从当前上下文生成查询，对多个位置打分，并按照相对高低汇总它们带来的信息。',
    transition:1.6,
    draw:ask,
  },
  clues:{
    hint:'后半句保持不变。换掉前半句，看「带」能用到什么线索。',
    options:clues.slice(0,2),
    result:i=>'看到「'+clues[i]+'」，续写示例变成了「'+answers[i]+'」。',
    detail:'黄色的「带」没变，前面的线索变了。',
    note:'模型在「带」这个位置需要整合前文。动画把关联简化为一条线，回答是预设的对照示例。接下来把镜头放到一个注意力头内部，用可以核算的二维向量演示。',
    draw:f=>context(f),
  },
  match:{
    hint:'右边的条越长，表示这个词越符合左边的问题。',
    options:queryNames,
    result:i=>i?'换成找时间，「明天」的条变成了最长的一条。':'找天气时，「下雨」最相关，所以它的条最长。',
    detail:'三个词一直没变，变的是你要找什么。',
    math:i=>'想找什么叫查询 Q，词的特征叫键 K。这里 Q = '+vector(queries[i])+'，最匹配的 K = '+vector(keys[i])+'。两个向量点积再除以 √2，得分为 '+read(i).scores[i].toFixed(2)+'。',
    note:'把「明天要下雨，出门记得带」简化成三个候选线索。为了能手算，Q 和 K 都只有两维，其他位置省略。实际模型用学到的投影从隐藏状态生成这些向量。这里的数值是教学输入。',
    draw:match,
  },
  probability:{
    hint:'还是找天气。把滑杆向右拖，看另外两个词能多分到多少。',
    slider:'分散程度', options:temps.map(v=>v.toFixed(2)),
    result:i=>'「下雨」分到 '+pct(weight(i))+'，剩下的 '+pct(1-weight(i))+' 由另两个词分享。',
    math:i=>'滑杆调整的是温度 T，当前为 '+temps[i]+'。把每个得分都除以 T，再用 Softmax 分配权重。',
    note:'Softmax 先对缩放分数取指数，再除以指数之和。三个权重总和为一，图中百分比独立舍入。温度是为了演示分布如何变尖额外加的，标准缩放点积注意力在这里用温度一。',
    draw:f=>probabilities(f),
  },
  mix:{
    hint:'每个词带来一些颜色。只把「下雨」带来的蓝色换成绿色。',
    options:['带来蓝色','换成绿色'],
    result:i=>'「下雨」分到的份额是 '+pct(carry(i).weights[0])+'。混合后，蓝色占 '+pct(carry(i).output[0])+'。',
    math:i=>'颜色是内容的示意，叫值 V。用 [蓝色比例, 绿色比例] 表示它。「下雨」的 V 是 '+vector([1-i,i])+'，混合后为 '+vector(carry(i).output)+'。',
    note:'键决定如何匹配，值决定读取什么。把每个 V 乘以所在位置的权重，再逐维求和。蓝绿条表示输出的两个分量。为方便比较，这组示例让每个 V 的两个分量相加等于一。',
    draw:mixing,
  },
  mask:{
    hint:'练习补全「出门记得带___」。试试把后面的「伞」遮起来。',
    options:['能看到答案','遮住答案'],
    result:i=>i?'「伞」分到 0%，AI 只好从前面的词里找线索。':'答案「伞」占了 '+pct(mask(i).weights[3])+'，AI 有可能直接抄答案。',
    note:'这种遮住后文的做法叫因果遮罩。在 Softmax 之前将未来位置的分数设为负无穷，指数就等于零。此处为了看清泄漏，只画过去的三条线索和一个未来位置，省略了查询位置本身。',
    draw:f=>probabilities(f,true),
  },
  position:{
    hint:'一个词对应一根指针，往后移一格就转 20°。比较它们的夹角。',
    options:['原位','一起移','只移右边','重合'],
    result:i=>['两词差 2 格，指针差 40°。','一起移了 3 格，指针还是差 40°。','右边再移 2 格，角度差变成了 80°。','两个词放在同一格，指针就对齐了。'][i],
    math:i=>'这种编码位置的方式叫旋转位置编码（RoPE）。这一组查询 Q 与键 K 的点积为 '+score(i).toFixed(3)+'。',
    note:'两支单位向量起初都向右。RoPE 对它们施加与位置有关的旋转，点积中的共同角度会抵消。这里展示一个二维子空间。一般情况下点积仍依赖原始内容，多个子空间还会使用不同频率。',
    draw:rope,
  },
  heads:{
    hint:'让两个小助手各找一条线索。顺着最粗的两条线看。',
    options:['找天气','找时间','一起找'],
    result:i=>['左边的助手更关注「下雨」。','右边的助手更关注「明天」。','两个助手分头找线索，再合起来。这叫多头注意力。'][i],
    note:'连线越粗表示权重越大。示例给两组查询起了直观的名字，真实的注意力头由训练产生，通常没有预先指定的分工。每个头都可以有自己的投影矩阵。',
    draw:heads,
  },
  review:{
    hint:'想想出门要带什么。换掉句子开头，看看答案怎么变。',
    options:clues,
    result:i=>'「'+clues[i]+'」给了你一条线索，所以这里接「'+answers[i]+'」。',
    note:'把过程连起来。当前位置提供查询，历史位置提供键和值，匹配分数经过遮罩和归一化，再按权重汇总值。注意力的输出还是向量，实际的词预测还要经过后续网络与输出层。',
    draw:f=>context(f,true),
  },
}

// 句子留在原位，问题变化时只移动高亮。
export const example = {
  questions: ['哪天出发？','去哪儿？'],
  results: ['问时间，AI 更关注「明天」。','问地点，AI 更关注「杭州」。'],
  actions: ['改问去哪里','改问哪天出发'],
  art: `<div class="phrase">
    <div>
      <svg viewBox="0 0 100 90">
        <rect x="14" y="14" width="72" height="70" rx="13" fill="#152960" opacity=".14"/>
        <rect x="14" y="10" width="72" height="69" rx="13" fill="#fff"/>
        <path d="M14 32V22q0-12 13-12h46q13 0 13 12v10z" fill="#f47044"/>
        <path d="M32 6v12M68 6v12" stroke="#163769" stroke-width="6" stroke-linecap="round"/>
        <path d="M28 46h4m16 0h4m16 0h4M28 63h4m16 0h4m16 0h4" stroke="#cedef2" stroke-width="9" stroke-linecap="round"/>
        <circle cx="50" cy="46" r="8" fill="#1961cf"/>
      </svg>
      明天
    </div>
    <div class="verb">
      <svg viewBox="0 0 100 90">
        <path d="M7 51q42-25 83 0" fill="none" stroke="#6b87aa" stroke-dasharray="2 9" stroke-linecap="round" stroke-width="5"/>
        <path d="m77 56 15-4-7-13" fill="none" stroke="#6b87aa" stroke-linecap="round" stroke-linejoin="round" stroke-width="5"/>
      </svg>
      去
    </div>
    <div>
      <svg viewBox="0 0 100 90">
        <ellipse cx="50" cy="78" rx="29" ry="7" fill="#153676" opacity=".14"/>
        <path d="M50 78C42 70 19 50 19 34a31 31 0 0 1 62 0c0 16-23 36-31 44Z" fill="#ff8053"/>
        <path d="M50 78C42 70 19 50 19 34a31 31 0 0 1 31-31Z" fill="#f25e3c"/>
        <circle cx="50" cy="33" r="13" fill="#fff"/>
      </svg>
      杭州
    </div>
  </div>`,
}
