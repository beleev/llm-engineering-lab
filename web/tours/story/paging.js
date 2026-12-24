import { stage,range } from '../basic/volume.js'
import { kvBytes } from '../calculations.js'
import { xia, schedule } from './server.js'
import { blue,sea,violet,amber,ink } from './art.js'
import { note } from './frames.js'
import { closeup } from './teaching.js'

const pale='#b8cee6'

// 同一层内，行表示查询位置，列表示被读取的位置。最后一行是这次新增的工作。
export function cacheWork() {
  const s=stage('cache-work',.34,.89,[42,20,366,248])
  const old=9, pairs=old*(old+1)/2
  range(old+1,i=>range(i+1,j=>{
    const p=[(j-4.5)*27,0,(i-4.5)*19]
    const c=i<old?pale:j<old?blue:sea
    s.tile('pair'+i+'-'+j,p,[24,i<old?6:14,16],c)
    if(i===old) s.grow([p[0],0,p[2]-19],j/18,(j+9)/18)
  }))
  s.tag('pair4-2','旧的 '+pairs+' 对',ink,-57,-28,110)
  s.tag('pair9-3','读历史',blue,-32,32,83)
  s.tag('pair9-9','读自己',sea,22,-39,83,true)
  s.describe('一格表示一次查询与一个键的配对','追加「有」只多一行　9 + 1 = 10 对',sea)
  s.panel('每头的有效配对',[['全重算',pairs+10+' 对'],['旧三角',pairs+' 对',blue],['只新增','10 对',sea]],'省下 '+pairs+' 对',sea)
  return closeup('展开最后一行','存了历史，为什么句子越长还要读得越多？',
    '沿三角形一行行数。第一个字只看自己，第二个字看两格。新增的「有」能看到整整十格。',s.view(),
    '旧行看不到未来。保存各层的键和值后，只要为新字算最后一行，再按这行的权重取回十个值。',
    note('哪些工作还得做','每层、每个查询头都要把新查询和可见的键逐个匹配。这里数的是有效配对。','逐行核对',
      [['旧行','1 + … + 9',pairs+' 对'],['新行','9 + 1','10 对'],['下一个字','10 + 1','11 对']],
      '缓存省下旧位置的投影和重复计算，仍要读历史的键和值。下一步来算它占多少空间。'),
    '假设参数、位置和前缀固定，使用单向的全长注意力。三角形只计有效的 Q 与 K 配对，实际内核还可能计算部分被遮住的格。')
}

export function kvView(heads) {
  const s=stage('cache-groups',.19,.54,[26,32,395,226])
  const per=32/heads, kib=kvBytes(1,heads)/1024, mib=kvBytes(4096,heads)/2**20
  const x=i=>(i-15.5)*11, center=i=>x((i+.5)*per-.5)
  range(32,i=>{
    const j=Math.floor(i/per)
    s.tile('q'+i,[x(i),72,-32],[9,17,22],violet)
    s.rod('share'+i,[x(i),62,-32],[center(j),6,18],j===0?violet:pale,1.3)
  })
  range(heads,j=>{
    const w=Math.min(10*per,37)
    s.tile('k'+j,[center(j),0,18],[w,18,29],blue)
    s.tile('v'+j,[center(j),-29,18],[w,18,29],sea)
  })
  s.tag('q13','32 个 Q',violet,13,-28,91)
  s.tag('k0','K × '+heads,blue,-27,-31,72,true)
  s.tag('v'+(heads-1),'V × '+heads,sea,27,27,72,true)
  s.describe(per===1?'每个查询头各存一份键和值':'每 '+per+' 个查询头共用一份键和值',
    heads+' 组 × 512 B × 32 层 = '+kib+' KiB',blue)
  s.panel('一条序列的缓存',[['每组','512 B'],['每格',kib+' KiB',blue],['4096 格',mib+' MiB',sea]],heads===32?'逐头存储':'容量缩至 1/'+per,sea)
  return closeup('拆开一格缓存','紫色的查询头一个没少，显存差在哪里？',
    '从紫色方块沿线往下走。线汇到同一处的查询头，读取同一个蓝色的键和绿色的值。',s.view(),
    '一份键和值各有 128 个数，每个数 2 字节。缓存 4096 格一共需要 '+mib+' MiB。',
    note('只数需要保留的量','当前的 Q 用完就可以丢弃，后续的字需要用到 K 和 V。先算一组，再乘组数、层数和位置数。','每层有 '+heads+' 组',
      [['一组','2 × 128 × 2','512 B'],['一格',heads+' × 32 组',kib+' KiB'],['整段','4096 格',mib+' MiB']],
      '各头有自己的查询，所以即使读同一组 K 和 V，得到的注意力分布也可能不同。'),
    '示例只计单条序列各层的 KV 张量。每组的 512 字节包括一个键向量和一个值向量。1 KiB = 1024 B，1 MiB = 1024 KiB。')
}

export function pageMap(pool,shared) {
  const s=stage('physical-pages',-.2,.44,[27,43,397,226])
  const {size,tables,slots,ok,before,need}=pool
  const pages=tables.get(3), total=32/size, count=Math.ceil(xia.length/size)
  const x=i=>(i-(total-1)/2)*(360/total), w=360/total-5
  range(total,i=>{
    const {owners}=slots[i*size]
    const c=owners.length>1?blue:owners.includes(3)?amber:owners.length?pale:sea
    s.tile('p'+i,[x(i),-45,19],[w,24,66],c)
    if(!ok&&!owners.length)s.tag('p'+i,'空页 P'+i,sea,-15,30,90)
  })
  range(count,i=>{
    const a=(i-(count-1)/2)*94, borrowed=i*size<shared
    const c=ok?borrowed?blue:amber:violet
    s.tile('l'+i,[a,48,-22],[86,13,45],c)
    range(Math.min(size,xia.length-i*size),j=>{
      s.tile('word'+i+'-'+j,[a+80*((j+.5)/size-.5),60,-22],[80/size-2,10,37],c)
    })
    if(ok) {
      const j=pages[i]
      s.rod('map'+i,[a,42,-22],[x(j),-31,19],c,2.5,true)
      s.tag('p'+j,'P'+j,c,(i-(count-1)/2)*15,44,43,true)
    }
  })
  s.tag('l0','小夏的 9 格',ink,-43,-43,111)
  if(!ok)s.tag('l1','还差 1 页',violet,40,-28,106,true)
  const tail=xia.length-1, last=pages?.at(-1), offset=tail%size
  const out=ok?'第 9 格 → P'+last+' 的第 '+(offset+1)+' 格':'剩 '+before/size+' 页，至少需要 '+need/size+' 页'
  s.describe(ok?'按上排的词序，沿箭头查下排的页号':'空页不够，先保留原来的分配',out,ok?amber:violet)
  s.panel('小夏的页表',[['共需要',count+' 页'],['可共读',shared/size+' 页',blue],['需新领',need/size+' 页',amber],['原空页',before/size+' 页',sea]],
    ok?'读到「风力」':'等归还 1 页',ok?sea:violet)
  const rows=ok?pages.map((p,i)=>['第 '+(i+1)+' 页','P'+p,i*size<shared?'与小明共读':'新分配']):
    [['需要',count+' 页'],['现有',before/size+' 页'],['已分配','0 页']]
  return closeup('追到第九格',ok?'最后的「风力」藏在哪一页？':'空闲的一页为什么没有箭头？',
    '上排按词序切页，下排是显存里的物理页。'+(shared?'蓝色页可以共读，只给新词分橙色页。':'用第九格查一次页表。'),s.view(),out+'。',
    note('把词序换成地址','从零计数，第九格的编号是 8。用 8 除以 '+size+'，商 '+Math.floor(tail/size)+' 是逻辑页号，余数 '+offset+' 是页内偏移。','逻辑页按阅读顺序排列',rows,
      ok?'查表得到 P'+last+'，再向后偏移 '+offset+' 格。读取时不用把显存搬成连续的一段。':'这台教学服务器要一次拿齐所需的新页才准入，整条请求继续等待。'),
    '物理页从 P0 开始编号。'+(ok?'小夏的页表为 '+pages.map(p=>'P'+p).join('、')+'。复用前缀的物理页只存一份，所有读者都离开后才能回收。':'9 格需要 2 个 8 格页，只有 1 个空页。没有准入就没有可查的映射。'))
}

export function scheduleView(chunk) {
  const s=stage('decode-schedule',.31,.69,[34,24,382,242])
  const {timeline,gap}=schedule(chunk), end=Math.ceil(12/chunk)
  const first=timeline.findIndex(t=>t.write)+1
  const width=336/timeline.length
  timeline.forEach(({n,write},i)=>{
    const x=(i+.5)*width-168
    range(4,j=>{
      const active=j<n||write&&j===3, id='tick'+i+'-'+j
      s.tile(id,[x,active?5:0,(j-1.5)*43],[width-5,active?23:7,39],j<n?blue:active?sea:pale)
      if(active)s.grow([x,-25,(j-1.5)*43],i/10,(i+4)/10)
    })
  })
  s.tag('tick0-0','第 1 轮',ink,-20,-28,87)
  s.tag('tick'+(end-1)+'-0','攻略读完',blue,12,-32,101)
  s.tag('tick'+(first-1)+'-3','接着写',sea,8,45,91,true)
  s.describe('每列一轮，蓝格读攻略，绿格出新字',
    '上个字在第 0 轮 → 等 '+first+' 轮才续上',sea)
  s.panel('同样 16 格工作',[['读完','第 '+end+' 轮',blue],['写完','第 '+timeline.length+' 轮',sea],['最大间隔',gap+' 轮',amber]],'总共 '+timeline.length+' 轮',sea)
  return closeup('数两字间的空档','哪几轮还有余力写一个字？',
    '按列从左往右读。短回答要拿到前一个字，才能开始算下一个字，每轮最多写一个。',s.view(),
    chunk===3?'每轮保留一个位置，读攻略晚一轮结束，短回答却早三轮写完。':'攻略读完以后，短回答每轮只能用掉一格。灰格空着也无法提前知道后面的字。',
    note('每一轮的预算都有限','蓝格合计十二个，绿格合计四个。灰格代表没有用上的预算。这里同时比较任务完成时间和用户等待。','从第 0 轮刚输出一个字算起',
      [['读攻略',end+' 轮'],['短回答出字',timeline.flatMap((t,i)=>t.write?[i+1]:[]).join('、')+' 轮'],['空余预算',timeline.length*4-16+' 格']],
      '用分块预填充错开两种任务，能缓解长输入挡住解码的情况。实际速度还取决于每轮耗时。'),
    '每轮最多处理四格。短回答是同一条自回归序列，这里没有使用推测解码。时间线从第 1 轮开始。')
}
