import {
  ink, paper, sea, blue, mint, saffron, violet, gray, heat, muted,
  ice, cloud, tile, face, row, device, pill, target, pulse, bot,
  slab, stand, mix, alpha, shade, front, box, line
} from '../draw.js'
import {
  positions, kvBytes, allocate, shared
} from '../calculations.js'

const words = ['我','先','查','一下','天气']
const tokens = ['明天','去','杭州','要','带','伞吗']
const total = values => values.reduce((a,b)=>a+b,0)
const amount = len => kvBytes(len,8)/2**30
const fmt = n => n.toLocaleString('en-US')
const cache = '#087d7b'
function pair(x,y,z,color) {
  tile(x,y,z,172,87,shade(color,.74),'',30,ink,30)
  for(const [j,label] of ['找','读'].entries()) {
    const a=x+(j-.5)*78
    stand(a,y,z+20,66,65,12,color,14)
    face(label,a,y,z+27,36,paper,false)
  }
}
function wordFlow({i,t,u,from}) {
  bot(-564,36,12,1.36)
  tile(-56,430,-120,700,103,blue,'明天去杭州，要带伞吗？',49,paper)
  pill('写过的词，下一步记下来',-55,310,-85,ink,30)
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
  pill('刚写好',532,350,-37,ink,29)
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
  device(536,268,0,295,313,ink,'累计计算',total(counts),'格')
  pill(cached?'绿格用旧笔记':'整段重新计算',536,55,21,cached?cache:'#b6451d',29)
  if(!step)target(536,246,0,298,402,cached?0:1)
}

const lens=[2048,4096,8192,16384,32768]
function capacity({i,v,t}) {
  const gib=amount(lens[i])
  const ratio=mix(lens[Math.floor(v)],lens[Math.ceil(v)],v%1)/32768
  device(-487,240,-30,348,334,ink,'每段文字','128 KiB','一份笔记')
  pulse([-288,237,0],[-125,237,0],19,blue,t*.55)
  for(let j=0;j<8;j++){
    const y=12+j*55
    slab(70,y,10,353,149,43,'#cedbed',19)
    const w=Math.min(1,Math.max(0,ratio*8-j))
    if(w)slab(-105+175*w,y,11,350*w,154,45,violet,17)
  }
  face('笔记占用',489,364,0,44)
  face(gib+' GiB',489,251,0,72,violet)
  pill(fmt(lens[i])+' 段',489,133,0,ink,33)
  target(60,245,0,365,460,(i+1)%lens.length)
}
function groups({i,t}) {
  const count=[8,2,1][i]
  const xs=row(8,127,-138), ys=row(count,1016/count,-138)
  pill('8 个查笔记的助手',-143,481,-58,ink,30)
  for(const [j,x] of xs.entries()){
    const group=Math.floor(j*count/8), end=ys[group]
    const col=[blue,sea,violet,blue][group%4]
    pulse([x,336,0],[end+(x-end)*.11,140,5],0,col,t*.54+j*.09,6)
    tile(x,381,0,103,83,paper,String(j+1),35,col,27)
  }
  ys.forEach((x,j)=>{
    const col=[blue,sea,violet,blue][j%4]
    tile(x,99,7,count===8?106:174,79,col,'笔记',33,paper)
  })
  device(540,236,0,300,336,ink,'需要的笔记',count+' 本',['各用一本','分组共用','全部共用'][i])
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
  pill('已占但空着 '+waste+' 格',-25,17,37,ink,29)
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
  pill('第 1 页 · '+(hit(i)?'借用':'重算'),-325,45,38,hit(i)?sea:ink,32)
  pill('第 2 页 · 重算',290,45,38,ink,32)
  target(0,232,0,1200,420,(i+1)%3)
}

// 用同一排词做两遍，保持新词的位置不动，突出哪些旧结果可以留下。
function notes({ i, from, u }) {
  const parts = ['明天','会','下雨','吗']
  const red = '#b5451c', green = '#007968'
  row(4,320).forEach((x,j) => {
    const newWord = j === 3
    const appears = i > 0 && from === 0 && newWord
    const tone = newWord ? violet : blue
    const effect = Math.min(1,Math.max(0, u*1.9-j*.28))
    if (newWord && !i) {
      tile(x,410,0,270,132,cloud,'＋',73,muted)
      target(x,410,0,284,154,1)
      return
    }
    const processing = i >= 2 && (newWord || i===2)
    const used = i===3 && !newWord
    const col = used ? green : processing ? red : tone
    const label = used ? '用旧的' : newWord ? i===1?'待计算':'算一次' : i===2?'重算':'算过了'
    const y = 410+(appears ? (1-u)*80 : 0)
    tile(x,y,0,270,132,newWord?saffron:paper,parts[j],71,ink)
    if (i!==1 || !newWord) {
      pulse([x,330,0],[x,252,0],0,col,effect*.98,11)
    }
    const lift = from!==i && !(i===3 && newWord) ? 40*Math.sin(effect*Math.PI) : 0
    tile(x,147+lift,0,245,168,i===1 && newWord ? cloud : shade(col,.82))
    front(x,147+lift,26,()=>{
      box(-105,-67,210,134,15,paper)
      line(-75,-36,-7,-36,col,10)
      line(-75,-13,72,-13,shade(col,.65),8)
      if (used) {
        line(36,-43,48,-31,col,8)
        line(48,-31,73,-56,col,8)
      }
    })
    face(label,x,119+lift,31,46,col)
    target(x,244,0,275,455,(i+1)%4)
  })
}


export default {
  notes:{
    hint:i=>[
      'AI 读完了「明天 会 下雨」。点下一步，在句尾加一个「吗」。',
      '只有黄色这段是新的。先试试把前面算过的结果全丢掉。',
      '橙色表示这次要算。假如上次把结果记下来了呢？',
      '打勾的 3 份直接用。橙色的 1 份才是这次要算的。'
    ][i],
    options:['原句','加「吗」','全重算','留笔记'],
    transition:1.9,
    result:i=>[
      'AI 每读一段就算出一份结果，现在有 3 份。',
      '前面 3 段没变。要是没保存刚才的结果呢？',
      '旧结果丢了。前面重算 3 次，加上「吗」，共算 4 次。',
      '有笔记，只需新算「吗」。这本笔记叫 KV Cache。'
    ][i],
    detail:'上面是词，下面是每个词算出来的结果。',
    note:'把同一段输入分成四小段来理解。旧词只能看到它之前的内容，末尾新增的词不会改写旧词的结果。每层为每个词保留两组数，一组用来找线索（K），另一组带回内容（V）。下次会读这些记录，省去重复计算。图里按处理的位置计数。',
    draw:notes,
  },
  words:{
    hint:'黄色是刚写的词。点下一步，看看它到了哪里。',
    options:words,
    result:i=>i ? '把「'+words[i-1]+'」记下来，再写「'+words[i]+'」。现在有 '+i+' 份回复笔记。' : '读完问题，AI 先写了一个「我」。这时还没有回复笔记。',
    detail:'每份笔记分两栏，一栏帮你找到它，另一栏存着它的内容。',
    note:'这里沿用序章的杭州天气问题。为方便观察，只画回复，不画提示词的缓存。笔记上的「找」对应 K（键），「读」对应 V（值）。黄色词刚被选出，等它作为输入再经过模型，才会产生自己的 Key 和 Value。词块仅为教学分段。',
    draw:wordFlow,
  },
  repeat:{
    hint:'每一行写一个新词。有颜色的格子都要算，浅色的行还没轮到。',
    options:['第 1 步','第 2 步','第 3 步','第 4 步'],
    result:i=>i===0?'先算 6 格，写出「我」。下一步能直接用这 6 格吗？':
      '为了写「'+words[i]+'」，连同旧词又算了 '+(6+i)+' 格。累计算了 '+total(positions(6,i+1,false))+' 格。',
    note:'假设每轮都把整段输入送进因果 Transformer。首轮用 6 个位置预测「我」，第二轮把「我」接回去，处理 7 个位置。这里统计前向输入位置，不直接等同于时间或浮点运算量。',
    draw:({i,t,u})=>cost(i+1,false,t,u,true),
  },
  reuse:{
    hint:'同样写四个词，切换到「用笔记」，看看哪些格子变绿。',
    options:['全重算','用笔记'],
    result:i=>i?'绿格只需读旧笔记。这次共算 9 格，比刚才少算 21 格。':'每一行都从头算。6 + 7 + 8 + 9，一共算了 30 格。',
    note:'固定模型、位置和前缀后，因果注意力使后面的词无法修改前面位置的隐藏状态。保留每层的 K 和 V 就能避免对旧位置重做投影和前馈计算。当前查询仍需读取历史，不能把 30 比 9 直接解释成加速倍数。',
    draw:({i,t,u})=>cost(4,i,t,u),
  },
  size:{
    hint:'紫色托盘装着笔记。试着把对话加长一倍，看它多占几层。',
    options:lens.map(fmt), slider:'文字段数',
    result:i=>fmt(lens[i])+' 段文字，笔记占 '+amount(lens[i])+' GiB 显存。段数翻倍，占用也翻倍。',
    detail:'显存是显卡放数据的地方。这里只计算这段对话的笔记。',
    note:'模型把文字切成的小段叫词元。显存就是显卡存放数据的地方。每个词元在每层都存 K 和 V。示例按 FP16 计算。2 × 32 层 × 8 头 × 128 维 × 2 字节，等于 128 KiB。图中每层紫色托盘代表 0.5 GiB。容量估算不含权重、临时张量、分配开销与元数据。',
    draw:capacity,
  },
  heads:{
    hint:'上排 8 个小助手要查笔记。试试让它们共用下排的笔记本。',
    options:['各用一本','分组共用','共用一本'],
    result:i=>['8 个助手各用一本，一共要 8 本。','每 4 个助手共用一本，只要 2 本。','全部共用，只留 1 本。这种共用方式由模型设计决定。'][i],
    detail:'连到同一本的助手，可以查同一份记录。',
    note:'图里的助手就是查询头。每个头独用一套 K/V 叫 MHA，分组共用叫 GQA，全部共用叫 MQA。按 32 个查询头、32 层、每头 128 维、8,192 个词元和 FP16 算，32、8 和 1 个 KV 头分别需要 4、1 和 0.125 GiB。切换的是架构假设，训练好的模型不能在推理时任意删除 KV 头。MLA 的压缩表示另有容量公式。',
    draw:groups,
  },
  queue:{
    hint:'三个人各有几页笔记。柜子有 32 格，先给每人预留 16 格。',
    options:['只有 A','加入 B','再来 C'],
    result:i=>['A 用 9 格，另有 7 格预留给它。','两个人只用了 14 格，却已经把 32 格全订完了。','C 只需 7 格，却用不了别人预留的 18 格。'][i],
    detail:'字母格有数据，「留」表示该请求独占的空位。',
    note:'固定预留是为了做对照。带字母的格子已写入有效数据，浅色的留字格只归该请求使用。此处演示的是预留浪费，不代表所有连续分配器都会如此。',
    draw:({i,t,u})=>{memory([9,5,7].slice(0,i+1),4,16,t,u);target(0,230,0,1320,435,(i+1)%3)},
  },
  pages:{
    hint:'A、B、C 各要 9、5、7 格。试着按需要领，每次只领几格。',
    options:['预留 16 格','每页 4 格','每页 2 格'],
    result:i=>['C 还在等。A 和 B 订下的空格，C 用不了。','A 拿 12 格，B 和 C 各拿 8 格。三个人都能放下了。','只用 24 格，还剩 8 格。每次领得少，最后一页就空得少。'][i],
    note:'每个请求独立向上取整，最后一页可能只用一部分。逻辑位置通过页表映射到物理块，图中按分配顺序画出。分页改善容量利用，单步注意力仍需读取历史。',
    draw:({i,t,u})=>{memory([9,5,7],[16,4,2][i],i?0:16,t,u);target(0,230,0,1320,435,(i+1)%3)},
  },
  prefix:{
    hint:'从左往右比较两句话。每 4 格一页，遇到第一个橙色词就停。',
    options:['换物品','换城市','换日期'],
    result:i=>'开头有 '+shared(variants[0],variants[i+1])+' 格一样。'+(hit(i)?'第一页可以直接借用。':'凑不满一页，两页都要重新算。'),
    note:'两个请求只有从头连续一致的部分可以直接复用。某个词不同时，它后面相同的词也拥有不同的上下文。这里按完整块计，逐词前缀树可以有另一种粒度。实际服务还要核对租户域、模型和适配器版本。',
    draw:prefix,
  },
  review:{
    hint:'A、B、C 还是要 9、5、7 格。试试每次给多少格最合适。',
    options:['每条预留 16 格','4 格一页','2 格一页'],
    result:i=>['只放下两个人的笔记。试试每次少给几格。','都能放下，还剩 4 格，离目标差 4 格。','刚好剩 8 格！少给空格留位置，就能把空间腾出来。'][i],
    note:'缓存复用减少重复前向，分组共享改变每词元的存储量，分页改变分配单位。三个变量分别作用在不同环节。继续实验时，可以用同一批请求比较更多页大小。',
    draw:({i,t,u})=>{memory([9,5,7],[16,4,2][i],i?0:16,t,u);target(0,230,0,1320,435,(i+1)%3)},
  },
}

// 用一行词对照“从头算”和“复用”，新词的位置与颜色始终不变。
export const example = {
  results: ['没留结果，4 个词都要算。', '前 3 个词用上次的结果，只算「吗」。'],
  actions: ['用上次的结果', '再试试从头算'],
  art: `<div class="word-strip">
    ${['明天','会','下雨'].map(word=>`<div class="paper">
      <strong>${word}</strong>
      <div class="state"><span class="before">重算</span><span class="after">✓ 沿用</span></div>
    </div>`).join('')}
    <div class="paper fresh"><strong>吗</strong><div class="state">新算</div></div>
  </div>`,
}
