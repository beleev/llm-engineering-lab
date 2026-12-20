import {
  ink, paper, sea, blue, mint, saffron, violet, gray, heat, muted,
  ice, cloud, tile, face, row, device, pill, target, pulse, bot,
  slab, stand, mix, alpha, shade
} from '../draw.js'
import {
  positions, kvBytes, allocate, shared
} from '../calculations.js'

const words = ['我','先','查','一下','天气']
const tokens = ['明天','去','杭州','要','带','伞吗']
const total = values => values.reduce((a,b)=>a+b,0)
const amount = (len,heads=8) => kvBytes(len,heads)/2**30
const fmt = n => n.toLocaleString('en-US')
const cache = '#087d7b'
function pair(x,y,z,color) {
  tile(x,y,z,172,87,shade(color,.74),'',30,ink,30)
  for(const [j,label] of ['K','V'].entries()) {
    const a=x+(j-.5)*78
    stand(a,y,z+20,66,65,12,color,14)
    face(label,a,y,z+27,36,paper,false)
  }
}
function wordFlow({i,t,u,from}) {
  bot(-564,36,12,1.36)
  tile(-56,430,-120,700,103,blue,'明天去杭州，要带伞吗？',49,paper)
  pill('已写出的词回到输入端',-55,310,-85,ink,30)
  const xs=row(4,203,-60)
  xs.forEach((x,j)=>{
    const ready=j<i, fresh=j===i-1
    const col=fresh?violet:cache
    pulse([x,185,0],[x,103,35],0,ready?col:gray,t*.55,6)
    const travel = fresh && i===from+1 ? 1-u : 0
    tile(mix(x,533,travel),225+Math.sin(travel*Math.PI)*82,0,162,92,travel>.05?saffron:ready?paper:cloud,ready?words[j]:'·',47,ready?ink:gray)
    alpha(ready?1:.19,()=>pair(x,65+(fresh && i>from ? (1-u)*77:0),45,col))
    target(x,165,20,182,276,j+1)
  })
  if (i>0) {
    const start=xs[i-1]+88
    pulse([start,56,71],[508,174,28],-30,blue,t*.63)
  }
  pill('刚预测',532,350,-37,ink,29)
  tile(533,243+8*Math.sin(t*2),10,202,126,saffron,words[i],54)
  target(533,246,10,222,158,(i+1)%words.length)
}
function cost(n,cached,t,u=1,step=false) {
  const counts=positions(6,n,cached)
  const xs=row(9,92,-171)
  row(4,-115,256).forEach((y,j)=>{
    const ready=j<n
    const tint=cached?cache:'#c14724'
    face('第 '+(j+1)+' 步',-659,y,0,32,ready?ink:muted)
    for(let k=0;k<6+j;k++) {
      const saved=cached && j>0 && k<5+j
      const isNew=ready && !saved
      const col=ready?(saved?mint:(j===0 || cached && k===5+j?violet:heat)):cloud
      const lift=ready && j===n-1 ? 35*(1-u):0
      tile(xs[k],y+lift,0,82,78,col,[...tokens,...words][k],30,isNew?paper:ready?ink:gray,26)
    }
    if(ready) pill('+'+counts[j],296,y,12,tint,32)
    if(step)target(-145,y,0,1050,112,j)
  })
  device(536,268,0,295,313,ink,'累计前向',total(counts),'个位置')
  pill(cached?'绿块只读缓存':'整段重新计算',536,55,21,cached?cache:'#b6451d',29)
  if(!step)target(536,246,0,298,402,cached?0:1)
}

const heads=[32,8,1]
const lens=[2048,4096,8192,16384,32768]
function capacity({i,v,t}) {
  const gib=amount(lens[i])
  const ratio=mix(lens[Math.floor(v)],lens[Math.ceil(v)],v%1)/32768
  device(-487,240,-30,348,334,ink,'每个词元','128 KiB','32 层 · 8 个 KV 头')
  pulse([-288,237,0],[-125,237,0],19,blue,t*.55)
  for(let j=0;j<8;j++){
    const y=12+j*55
    slab(70,y,10,353,149,43,'#cedbed',19)
    const w=Math.min(1,Math.max(0,ratio*8-j))
    if(w)slab(-105+175*w,y,11,350*w,154,45,violet,17)
  }
  face('KV 显存',489,364,0,44)
  face(gib+' GiB',489,251,0,72,violet)
  pill(fmt(lens[i])+' tokens',489,133,0,ink,33)
  target(60,245,0,365,460,(i+1)%lens.length)
}
function groups({i,t}) {
  const count=[8,2,1][i]
  const xs=row(8,127,-138), ys=row(count,1016/count,-138)
  pill('示意 · 8 个查询头',-143,481,-58,ink,30)
  for(const [j,x] of xs.entries()){
    const group=Math.floor(j*count/8), end=ys[group]
    const col=[blue,sea,violet,blue][group%4]
    pulse([x,336,0],[end+(x-end)*.11,140,5],0,col,t*.54+j*.09,6)
    tile(x,381,0,103,83,paper,'Q'+(j+1),35,col,27)
  }
  ys.forEach((x,j)=>{
    const col=[blue,sea,violet,blue][j%4]
    if(count===8)tile(x,99,7,106,79,col,'K V',31,paper)
    else pair(x,99,8,col)
  })
  device(540,236,0,300,336,ink,heads[i]+' 个 KV 头',amount(8192,heads[i])+' GiB','实际例 · 32 个 Q 头')
  target(-147,239,0,1020,380,(i+1)%3)
}
const colors=[blue,violet,sea]
function memory(lengths,block,reserved,t,u) {
  const {rows,waste,used}=allocate(lengths,block,32,reserved)
  for(const [j,n] of lengths.entries()){
    const y=386-j*146, fits=rows.some(r=>r.id===j)
    tile(-530,y,-5,292,96,fits?colors[j]:heat,'ABC'[j]+'  ·  '+n+' 格',37,paper)
    if(fits) pulse([-366,y,0],[-262,y,0],0,colors[j],t*.53)
    else face('等待',-310,y,0,34,heat)
  }
  for(let j=0;j<32;j++) {
    const r=rows.find(r=>j>=r.offset && j<r.offset+r.need)
    const filled=r && j-r.offset<r.length
    const x=-186+(j%8)*110, y=417-Math.floor(j/8)*99
    const k=r ? colors[r.id]:gray
    const boundary=j%(reserved || block)===0
    const gap=boundary && j%8?8:0
    const settle = r && filled ? 24*(1-u)*Math.sin((j+1)*.9) : 0
    tile(x+gap,y+settle,0,98-gap,84,filled?k:r?shade(k,.74):paper,filled?'ABC'[r.id]:r?'留':'·',33,filled?paper:r?k:gray,28)
  }
  pill('预留空位 '+waste+' 格',-25,17,37,ink,29)
  pill('剩余 '+(32-used)+' 格',394,17,37,cache,29)
}
const variants=[
  ['明天','去','杭州','要','带','伞','吗','？'],
  ['明天','去','杭州','要','带','外套','吗','？'],
  ['明天','去','上海','要','带','伞','吗','？'],
  ['今天','去','杭州','要','带','伞','吗','？'],
]
const hit=i=>shared(variants[0],variants[i+1],4)
function prefix({i,t}) {
  const a=variants[0], b=variants[i+1], common=shared(a,b)
  for(let j=0;j<8;j++){
    const x=(j-3.5)*145+(j<4?-40:6)
    if(j<common) pulse([x,348,0],[x,236,0],0,j<hit(i)?sea:ice,t*.5,6)
    for(const [k,arr] of [a,b].entries()) {
      const col=j<hit(i)?sea:j===common?heat:paper
      tile(x,k?182:405,0,128,101,col,arr[j],40,col===paper?ink:paper)
    }
  }
  face('A',-669,404,0,49)
  face('B',-669,182,0,49)
  pill('块 1 · '+(hit(i)?'命中':'重算'),-325,45,38,hit(i)?sea:ink,32)
  pill('块 2 · 重算',290,45,38,ink,32)
  target(0,232,0,1200,420,(i+1)%3)
}

export default {
  words:{
    hint:'每写出一个词，再把它放回去。看下方的缓存多了什么。',
    options:words, track:[1,2,3,4],
    result:i=>i ? '预测「'+words[i]+'」时，已缓存 '+i+' 个回复位置。' : '第一步先读完整个提问，得到第一个词「我」。',
    detail:'金色块是新预测。下一步，它才会有自己的 K 和 V。',
    note:'这里沿用序章的杭州天气问题。为方便观察，只画回复，不画提示词的缓存。黄色词刚被选出，等它作为输入再经过模型，才会产生自己的 Key 和 Value。词块仅为教学分段。',
    draw:wordFlow,
  },
  repeat:{
    hint:'六个输入位置，连续预测四次。点选一步，数数重复处理了多少位置。',
    options:['第 1 步','第 2 步','第 3 步','第 4 步'],
    result:i=>i===0?'第一步先处理 6 个输入位置。':positions(6,i+1,false).join(' + ')+' = '+total(positions(6,i+1,false))+' 个前向位置',
    note:'假设每轮都把整段输入送进因果 Transformer。首轮用 6 个位置预测「我」，第二轮把「我」接回去，处理 7 个位置。这里统计前向输入位置，不直接等同于时间或浮点运算量。',
    draw:({i,t,u})=>cost(i+1,false,t,u,true),
  },
  reuse:{
    hint:'同样预测四次。切换缓存，比较哪些词需要重新做投影。',
    options:['整段重算','复用 KV'],
    result:i=>i?'只需算 6 + 1 + 1 + 1 = 9 个位置，注意力仍要读取旧 K/V。':'四步一共算了 30 个位置，许多词反复出现。',
    note:'固定模型、位置和前缀后，因果注意力使后面的词无法修改前面位置的隐藏状态。保留每层的 K 和 V 就能避免对旧位置重做投影和前馈计算。当前查询仍需读取历史，不能把 30 比 9 直接解释成加速倍数。',
    draw:({i,t,u})=>cost(4,i,t,u),
  },
  size:{
    hint:'拖动上下文长度。示例使用 32 层、8 个 KV 头、128 维和 FP16。',
    options:lens.map(fmt), slider:'词元数', track:[2,3,4,2],
    result:i=>fmt(lens[i])+' × 128 KiB = '+amount(lens[i])+' GiB，只计单条序列的 KV。',
    note:'每个位置在每层都存 K 和 V。2 × 32 层 × 8 头 × 128 维 × 2 字节，等于 128 KiB。图中每层紫色托盘代表 0.5 GiB。容量估算不含权重、临时张量、分配开销与元数据。',
    draw:capacity,
  },
  heads:{
    hint:'固定 8,192 个词元。比较每个查询头独享、分组共享和全部共享。',
    options:['MHA','GQA','MQA'],
    result:i=>'32 个查询头配 '+heads[i]+' 个 KV 头，缓存占 '+amount(8192,heads[i])+' GiB。',
    detail:'图中用 8 个查询头示意分组，右侧按 32 个查询头算容量。',
    note:'左图用八个查询头说明分组比例。右边按三十二个查询头、三十二层和每头一百二十八维计算。切换的是架构假设，训练好的模型不能在推理时任意删除 KV 头。MLA 的压缩表示另有容量公式。',
    draw:groups,
  },
  queue:{
    hint:'总共 32 格，按每个请求的最大长度预留 16 格。逐个接入 A、B、C。',
    options:['只有 A','加入 B','再来 C'],
    result:i=>['A 用 9 格，另有 7 格预留给它。','两条请求只用 14 格，却已经占满 32 格。','C 只需 7 格，却用不了别人预留的 18 格。'][i],
    detail:'字母格有数据，「留」表示该请求独占的空位。',
    note:'固定预留是为了做对照。带字母的格子已写入有效数据，浅色的留字格只归该请求使用。此处演示的是预留浪费，不代表所有连续分配器都会如此。',
    draw:({i,t,u})=>{memory([9,5,7].slice(0,i+1),4,16,t,u);target(0,230,0,1320,435,(i+1)%3)},
  },
  pages:{
    hint:'需求仍是 9、5、7 格。改成按页申请，让三个请求共享一个空闲池。',
    options:['预留 16 格','每页 4 格','每页 2 格'],
    result:i=>['C 在等位置。','12 + 8 + 8 = 28 格，三条请求都进来了。','10 + 6 + 8 = 24 格。尾页浪费减少，页表变长。'][i],
    note:'每个请求独立向上取整，最后一页可能只用一部分。逻辑位置通过页表映射到物理块，图中按分配顺序画出。分页改善容量利用，单步注意力仍需读取历史。',
    draw:({i,t,u})=>{memory([9,5,7],[16,4,2][i],i?0:16,t,u);target(0,230,0,1320,435,(i+1)%3)},
  },
  prefix:{
    hint:'同一模型和隔离域，每块 4 个词元。换掉第二个问题的一部分。',
    options:['换物品','换城市','换日期'],
    result:i=>'连续相同 '+shared(variants[0],variants[i+1])+' 个位置，按整块复用 '+hit(i)+' 个。橙色是首个差异。',
    note:'两个请求只有从头连续一致的部分可以直接复用。某个词不同时，它后面相同的词也拥有不同的上下文。这里按完整块计，逐词前缀树可以有另一种粒度。实际服务还要核对租户域、模型和适配器版本。',
    draw:prefix,
  },
  review:{
    hint:'目标是同时容纳三条请求，还要空出至少 8 格。选一种分配方式。',
    options:['每条预留 16 格','4 格一页','2 格一页'],
    result:i=>['只接纳了两条。试着减小分配单位。','都能接纳，还剩 4 格，离目标差 4 格。','达标！还剩 8 格。每个位置需要的 KV 大小并没有变。'][i],
    note:'缓存复用减少重复前向，分组共享改变每词元的存储量，分页改变分配单位。三个变量分别作用在不同环节。继续实验时，可以用同一批请求比较更多页大小。',
    draw:({i,t,u})=>{memory([9,5,7],[16,4,2][i],i?0:16,t,u);target(0,230,0,1320,435,(i+1)%3)},
  },
}
