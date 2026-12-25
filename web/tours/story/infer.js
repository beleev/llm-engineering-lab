import { choose,note } from './frames.js'
import { lesson as f } from './teaching.js'
import { detail } from './experiment.js'
import { cacheWork,kvView,pageMap,scheduleView,speculation } from './paging.js'
import { kvBytes,kvHeads } from '../calculations.js'
import { promptA,promptD,admission,replay,reusable,schedule } from './server.js'
import { streamAttention,readClues } from './attention.js'
import { stage,range } from '../basic/volume.js'
import { fix } from '../course/ink.js'
import { blue,sea,violet,amber,ink,palette } from './art.js'
import { bench } from './workbench.js'

const names=['请求 A','请求 B','请求 C','请求 D'],pale='#c6d8ed'

function opening() {
  return bench({place:0,look:-1,legend:'请求 A · 计时开始',rows:[['输入',promptA.length+' 格'],['输出','0 个字'],['缓存池','32 格']],output:'等待首字',caption:promptA.join('')})
}

function reply(decode,heads) {
  if(heads) {
    const s=stage('kv-bank',.37,.35,[20,20,403,231])
    range(heads,i=>{
      const x=(i-(heads-1)/2)*11
      range(10,k=>{
        s.tile('k'+i+'-'+k,[x,0,12*k],[9,13,10],blue)
        s.tile('v'+i+'-'+k,[x,-21,12*k],[9,13,10],sea)
      })
    })
    range(32,i=>{
      const x=(i-15.5)*11,y=(Math.floor(i*heads/32)-(heads-1)/2)*11
      s.ball('q'+i,[x,103,12],5,violet)
      s.rod('path'+i,[x,96,12],[y,9,12],violet,1.1)
    })
    s.tag('q16','32 个查询',violet,0,-28,119,true)
    s.tag('v0-9',heads+' 组 K、V',sea,-16,34,125)
    s.describe('每层沿纵深保存 10 个位置的蓝色 K 和绿色 V','同组查询访问同一份历史，仍各自算权重')
    s.panel('每层分组',[['每组查询',32/heads,violet],['KV 组',heads,sea],['头维度',128]],kvBytes(1,heads)/1024+' KiB / 位置')
    return s.view()
  }
  const s=stage('prefill',.17,.39,[20,24,391,228])
  range(decode?10:9,i=>{
    const x=(i-4.5)*33
    const c=decode?(i<9?amber:sea):blue
    s.tile('token'+i,[x,0,0],[29,17,62],c)
    range(3,j=>s.tile('hidden'+i+j,[x,23+j*19,0],[29,13,56],c,.78))
  })
  const x=decode?148.5:115.5
  s.rod('read',[x,71,0],[x,128,0],sea,2,true)
  s.ball('out',[x,140,0],10,sea)
  s.tag('out',decode?'「的」':'「好」',sea,-56,-18,72,true)
  s.tag('token3',decode?'重复 9 格':'输入 9 格',decode?amber:blue,-24,42,115)
  s.describe('一列一个位置，向上通过模型各层',decode?'读入「好」后预测「的」':'末列输出分布，选出第一个字')
  s.panel('逐次生成',[['旧位置',decode?9:0,amber],['新位置',decode?1:9,blue],['末尾',decode?'好':'暗']],decode?'好的':'好',sea)
  return s.view()
}

// 故意把最高分放进最后一个块，展示直接相加会在哪一步出错。
export function blockExample() {
  const m=readClues(),[old,last]=streamAttention(m,[[1,2],[0]])
  return {m,old,last}
}
function flash(done) {
  const {m,old,last}=blockExample(),s=stage('online-softmax',.3,.47,[24,20,392,234])
  const weights=m.scores.map(x=>Math.exp(x-(done?last:old).max))
  ;[1,2,0].forEach((id,i)=>{
    const x=(i-1)*92,c=[sea,blue,violet][id],seen=done||id!==0
    s.tile('base'+id,[x,-4,0],[85,7,82],seen?c:pale)
    if(seen)s.tile('w'+id,[x,63*weights[id],0],[67,126*weights[id],64],c)
    s.tag('base'+id,['左灯','右灯','背景'][id],c,0,34,73)
  })
  const state=done?last:old
  s.tag(done?'w0':'w1',done?'新最大值':'第一块',done?sea:blue,0,-73,117,true)
  s.describe('柱高为减去当前最大分数后的指数',done?'旧两柱乘 '+fix(last.scale)+'，再加一根高 1 的柱':'第一块只读右灯和背景，暂不读左灯')
  s.panel('在线 softmax',[['最大值',fix(state.max)],['分母',fix(state.total)],['左分子',fix(state.acc[0]),sea]],'左侧 '+fix(state.out[0]))
  return detail(done?'合入最大分数':'分块读注意力',done?'参考值变了，前一块的数还能用吗？':'不存整张分数表，怎么得到相同结果？',
    done?'左灯的分数更大。把旧分母和两个旧分子一起缩小，换到同一个基准再合并。':'回到第二阶段的三个位置。先只读右灯和背景，记下最大分数、分母和加权向量。',s.view(),
    done?'左分量为 1 ÷ '+fix(last.total)+' ≈ '+fix(last.out[0])+'，与一次读完三格一致。':'右灯贡献 1，背景贡献 0。暂时除以 2 得到 0.5，下一块还会改变分母。',
    'FlashAttention 按块读写，避免把整张注意力矩阵写回显存。合并时旧项乘 exp(旧最大值 − 新最大值)。完整因果注意力的配对次数仍然是平方量级。',
    ['以同一个最大值为基准','分别累加一项分母与两个分子。最后才做除法，中途不必保留每个位置的分数。','逐块累积',[['旧项缩放',done?fix(last.scale):'初始块'],['分子',state.acc.map(v=>fix(v)).join('、')],['分母',fix(state.total)],['输出',state.out.map(v=>fix(v)).join('、')]]])
}

function rack(pool,inspect=false,arrive=false) {
  const {slots,left,size,tables}=pool
  const s=stage('kv-slots',.2,.75,[19,18,406,236])
  const tail=slots.filter(o=>o.owners.length&&!o.filled).length
  slots.forEach(({owners,filled},i)=>{
    const x=(i%8-3.5)*42,z=Math.floor(i/8)*52
    const c=palette[owners[0]]??pale
    s.tile('slot'+i,[x,0,z],[39,7,45],c)
    if(filled)s.tile('item'+i,[x,16,z],[35,25,41],c)
    if(owners.length>1)s.tile('joint'+i,[x,31,z],[35,6,41],amber)
    if((i+1)%size===0&&i%8!==7)s.tile('edge'+i,[x+21,13,z],[2,26,46],ink)
  })
  for(const [id,pages] of tables) {
    const k=pages[0]*size+(id===3&&pages[0]===0?2:0)
    s.tag('slot'+k,'ABCD'[id],palette[id],id===3?23:-23,id===3?33:-34,41,true)
  }
  s.describe('高格已写入，低色块已分配，浅灰可以再分',inspect?'C 需要 7 格，不能借用其他请求的尾页':'32 格中有 '+tail+' 格留在已分配的尾页')
  s.panel('每页 '+size+' 格',[['有效',32-left-tail,blue],['尾页空位',tail,amber],['可分',left,sea]],inspect?'C 等待':arrive&&!pool.ok?'D 还在等':'可分 '+left/size+' 页',inspect||arrive&&!pool.ok?amber:sea)
  return s.view()
}
function prefixRows(diff,prefix,match) {
  const s=stage('radix',.22,.62,[25,15,390,232])
  range(9,i=>{
    const x=(i-4)*38
    s.tile('a'+i,[x,0,-52],[34,24,48],blue)
    s.tile('d'+i,[x,0,52],[34,24,48],i<match?blue:amber)
    if(i<match)s.rod('link'+i,[x,0,-29],[x,0,29],sea,3)
  })
  const k=prefix===1?0:8
  s.tag('a'+k,promptA[k],blue,0,-39,45,true)
  s.tag('d'+k,diff[k],amber,0,39,45,true)
  s.describe('绿色连接可共用的连续前缀',prefix===2?'访问范围不同，禁止共读':prefix?'首字不同，后面各格的历史也不同':'只有最后一个字需要新算')
  s.panel('前缀缓存',[['请求 A','…调暗',blue],['请求 D','…调亮',amber],['可共读',match+' 格',sea]],'新算 '+(9-match)+' 格')
  return s.view()
}

function paintTime(chunk) {
  const s=stage('latency',.37,.48,[20,27,397,226])
  const {timeline,gap}=schedule(chunk)
  let read=0,written=0
  timeline.forEach(({n,write},i)=>{
    const x=(i-(timeline.length-1)/2)*47
    s.tile('clock'+i,[x,0,0],[42,4,144],pale)
    range(n,j=>s.tile('read'+read++,[x,13,j*34-52],[38,22,30],blue))
    if(write)s.tile('write'+written++,[x,13,52],[38,22,30],sea)
  })
  s.tag('read0','读手册',blue,0,-36,88)
  s.tag('write0','继续写',sea,0,34,88,true)
  s.describe('每列一轮，分给蓝色和绿色共四个位置','蓝色占满一轮，绿色就得再等一轮')
  s.panel('分块预填充',[['读完',Math.ceil(12/chunk)+' 轮',blue],['写完',timeline.length+' 轮',sea]],'最大间隔 '+gap+' 轮')
  return s.view()
}
function report(size,match,chunk) {
  const s=stage('first-token',.25,.44,[23,20,392,234])
  const first=replay(size,match)
  ;[replay(16),first].forEach((list,j)=>list.forEach((v,i)=>{
    s.tile('ttft'+i+j,[(i-1.5)*68,v*16,j*63],[54,v*32,54],j?sea:pale)
    if(j)s.tag('ttft'+i+j,'ABCD'[i],ink,0,38,37)
  }))
  s.describe('后排固定分配，前排按页分配，越矮越快','从各自抵达算到第一个字出现')
  s.panel('按轮对照',[['原来',replay(16).join('、')],['本次',first.join('、'),sea],['最大字距',schedule(chunk).gap+' 轮']],'首轮 '+first.filter(n=>n===1).length+' / 4')
  return s.view()
}

function pageTable({tables,size}) {
  return [['请求','物理页号（按读取顺序）','映射容量'],
    ...[...tables].map(([id,pages])=>[names[id],pages.map(n=>'P'+n).join(' → '),pages.length*size+' 格'])]
}
export default function infer({sharing=0,inspect=0,page=0,prefix=0,policy=0}={}) {
  const heads=kvHeads[sharing], kib=kvBytes(1,heads)/1024, mib=kvBytes(4096,heads)/2**20
  const size=page?8:4,match=reusable(size,prefix), chunk=policy?4:3
  const fixed=admission(16), triple=admission(size)
  const release=admission(size,true),solo=admission(size,true,true),joint=admission(size,true,true,match)
  const route=p=>p.ok?'D 用 '+p.tables.get(3).map(n=>'P'+n).join(' → '):'D 还在等空页'
  const diff=prefix===1 ? ['请',...promptD.slice(1)] : promptD
  const first=replay(size,match), ok=first.filter(n=>n===1).length
  const cost='A、B、C 各占 '+[0,1,2].map(i=>triple.tables.get(i).length*size).join('、')+' 格。'
  const why='一页 '+size+' 格。先把长度除以页长，向上取整，再乘回页长。'+cost+
    '共用掉 '+(32-triple.left)+' 格，尾页浪费 '+(32-triple.left-21)+' 格。小页节省尾部空间，但页表更长。'
  return [
    [f('接收消息','一条调灯请求，多久才有回应？','我说“帮我把书旁的灯调暗”。把这次请求记为 A，从收到输入开始计时。',
      opening(),'教学服务器有 32 格空间。每格能记住一个词算过的内容。','这里把输入切成九个教学单位，最后的「暗」算一格。32 格只计这次用于存 K、V 的空间，不计模型权重。',{
      note:note('从空白的回答开始', 'A 的问题先到。服务器要读完问题，才能给出第一个字。如果需要排队，等待也计入首字延迟。', '先记下两种尺度',
        [['A 的输入','9 格'],['缓存总量','32 格'],['已输出','0 个字']], '这里一格代表一个教学单位。「暗」占一格，实际模型怎样切词取决于词表。')}),
     f('读完这 9 格','第一个字从哪里来？','最后一格读完，就能预测回答的开头。',reply(false),
      'A 收到「好」。模型刚才只读了问题，下一个字要把「好」也读进去。','读入整段提示叫预填充（prefill）。在最后一个位置得到下一个词的概率，按策略取出第一个词。之后逐词生成叫解码（decode）。',{
      note:note('第一个字来自哪里', '让九格输入一起经过模型。最后一格看过整个问题，它给出的概率分布就能用来选第一个字。', '预填充结束时',
        [['已算过','9 格'],['选出的字','好'],['接下来读','好']], '一次读完整段提示叫预填充。接下来把刚选出的字送回模型，逐个往后写，叫解码。')})],
    [f('接着写一个字','只多写了一个字，怎么又从头算了一遍？','先让模型每次都读完整句。数一数，哪几格刚才已经算过了？',reply(true),
      '为了写出「的」，这次算了 10 格。其中 9 格的历史和刚才完全一样。','因果注意力让旧位置看不见新词。固定参数和位置时，前九格在每层得到的键和值不会因为后面追加一个词而变化。',{
      closeups:[cacheWork(),flash(false),flash(true)],note:note('旧的九格会变吗', '要接着写「的」，模型多读了一个「好」。因果遮罩只允许读前文，旧位置看不到这个新字。', '从头算一次',
        [['重复位置','9 格'],['新增位置','1 格'],['共需投影','10 格']], '模型参数和位置都相同时，前九格每一层的键和值保持不变。这给了我们复用它们的机会。')}),
     f('留下前九格','只新算一格，要为历史留多少空间？','读九格旧记录，只给「好」新算一格。看紫色的查询头怎样共用下面的键和值。',reply(true,heads),
      '固定 32 个查询头。'+(heads===32?'每个头各存一组':heads===1?'全部共享一组':'每 4 个头共享一组')+'，缓存 4096 格需要 '+mib+' MiB。',
      '每层为每个位置保存 K 和 V。每格共 2 × '+heads+' 个 KV 头 × 128 维 × 32 层 × 2 字节 = '+kib+' KiB。只计单条序列的 KV 数据。这里比较三种模型结构，固定示例文字，实际切换结构需要相应权重。',{
      closeups:[kvView(heads)],choice:choose('sharing','每层的键值组数','MHA · 32','GQA · 8','MQA · 1'),labSteps:{'infer-kv-footprint':sharing+1},
      trace:[['缓存位置','组数 / 层','缓存量'],...[1,10,4096].map(n=>[n,heads,n===4096?mib+' MiB':n*kib+' KiB'])],
      note:note('共享键和值，节省多少显存','紫色的查询头 Q 始终有 32 个。线汇在一起的头共用一个键 K 和一个值 V，各有 128 个数。','32 层，每个数 2 字节',
        [['每组每层','512 字节'],['一个位置',kib+' KiB'],['4096 个位置',mib+' MiB']],
        '每层只给新字算新的键和值，查询仍要读取历史。'+(heads===32?'切到 GQA，看看四个头如何共用一组。':'缓存缩小到原来的 1/'+(32/heads)+'。真实速度还受其他计算影响。'))})],
    [f('再接两条请求','明明有 18 格没用，C 却进不来','回到首字刚出来的时刻。A 写了 9 格，B 写了 5 格，每条请求提前领了 16 格。',
      rack(fixed,inspect),inspect?'格子还没写满，但使用权已经给了 A 和 B。':'C 需要 7 格。试着从空白格里拨给它。',
      '两条请求实际用了 9 + 5 = 14 格，预留了 16 × 2 = 32 格。低色块部分有 7 + 11 = 18 格，不能直接借给第三条请求。',{
      choice:choose('inspect','C 的请求','看分配','试着接入 C'),
      note:note('空着的格子归谁', '按请求预留整块空间时，A 和 B 各占十六格。低色块画出的地方虽没写满，已经分配给这两条请求。', '两份预留占完 32 格',
        [['A','16 − 9','余 7'],['B','16 − 5','余 11'],['能给 C','0 格','等待']], '把分配单位缩小，长起来时再领下一页，就能少占一些用不上的空间。')})],
    [f('改成按页领取','给 C 分空间，4 格还是 8 格一页？','写满一页才领下一页。低色块是已分配的空位，灰格可以另分给其他请求。',
      rack(triple),cost+'这次选择会带到下一条请求。',why,
      {trace:pageTable(triple),resume:'按 '+size+' 格一页继续',choice:choose('page','每页容量','4 格一页','8 格一页'),
      note:note('最后一页装满了吗', 'PagedAttention 把缓存切成等大的页。每条请求要几页，就把实际长度除以页长，向上取整。', '每页 '+size+' 格，三条请求共用 21 格内容',
        [['分配给三条请求',...Array.from(triple.tables.values(),v=>v.length*size)],['尾页空格',...Array.from(triple.tables.values(),(v,i)=>v.length*size-[9,5,7][i])]], '总共占 '+(32-triple.left)+' 格，还能分配 '+triple.left+' 格。切换页长，比较尾页空格和页数。')})],
    [f('让 B 先离开','B 的回答写完了','它的页立刻归还。A 和 C 的位置保持不动。',rack(release),
      'D 带着 9 格新问题来了。先试着给它单独分配。',why+'\nB 释放 8 格，原有空位加上它等于 '+release.left+' 格。连续组批允许下一轮直接补入请求。',{trace:pageTable(release),
      note:note('写完就把页交回来', 'B 先写完了。调度器收回它的页，在下一轮检查是否能把排队的请求补进来。', 'D 进来前的空间',
        [['原本可分',triple.left+' 格'],['收回',(release.left-triple.left)+' 格'],['现在可分',release.left+' 格']], '这叫连续批处理。能提前补入请求，还得看回收的页够不够装下新问题。')}),
     f('接入 D',solo.ok?'空页不挨着，D 也进来了':'空着一整页，怎么还不够？','你选了每页 '+size+' 格。D 需要 '+solo.need+' 格，可用 '+solo.before+' 格。',rack(solo,false,true),
      solo.ok?'按页号顺序就能读完 9 格，不用挪动 C。现在一格也分不出去了。':'D 需要两页，只剩一页。如果它和 A 问的几乎一样呢？',
      '页号从 0 开始。'+(solo.ok?'D 的第 1、2、3 个逻辑页分别映射到物理页 3、4、7。':'9 格要 2 个 8 格页，只有 B 归还的 1 页空着。连续组批不能消除容量限制。'),{closeups:[pageMap(solo,0)],trace:pageTable(solo),step:2,
      note:note('把分开的页按序读', 'D 有九格输入。先算需要几页，再把逻辑页号映射到实际空闲的物理页。', '每页 '+size+' 格时',
        [['需要',solo.need/size+' 页'],['可用',solo.before/size+' 页'],['分配',solo.ok?solo.tables.get(3).join(' → '):'暂时等待']], solo.ok?'这些页在内存里分散存放。按照页表的顺序读，就能还原完整输入。':'空闲页不足以容纳九格。试试复用已经算过的共同开头。')})],
    [f('对齐两个问题','前八格能否共用同一份缓存？','回到 D 刚来的瞬间。先核对能否共享，再给它分配空间。',
      prefixRows(diff,prefix,match),
      match?'八格开头完全一致。D 可以直接读 A 的页，只补算「亮」。':prefix===1?'第一格已经变了。后面即使字形相同，读到的历史也不同。':'同一段内容也要隔离。D 需要重新计算自己的九格。',
      '这里固定模型、适配器和位置。先核对共享范围，再取最长相同前缀，向下对齐整页。命中 '+match+' 格，新算 '+(9-match)+' 格。页键还必须包含父页信息。所在范围不同就禁止共享。',
      {resume:match?'复用 '+match+' 格':'从头分配',choice:choose('prefix','共享条件','改句尾','改开头','换授权范围'),
      note:note('只复用连续相同的开头', '从第一个词开始比，到第一个不同的词停下。教学服务器只共享完整页，还要先核对授权范围。', '当前请求能省几格',
        [['页长',size+' 格'],['前缀命中',match+' 格'],['仍需计算',(promptD.length-match)+' 格']], prefix===2?'授权范围不同，即使文字相同，也要单独计算。':prefix?'开头变了，后续词看到的历史也变了，不能直接复用。':'最后一个词单独计算。前面的整页可以引用同一份缓存。')}),
     f('按匹配结果分配',joint.ok?'D 拿到第一个字了':'D 还得等 C 答完','仍然是 '+size+' 格一页。'+(match?'蓝橙两色的格子有两条请求在读。':'这一次没有可借的页。'),
      rack(joint,false,true),'新增需要 '+joint.need+' 格，入场前有 '+joint.before+' 格。'+(joint.ok?'还剩 '+joint.left+' 格。':'还差 '+(joint.need-joint.before)+' 格。'),
      '新增页数为 ceil(('+promptD.length+' − '+match+') ÷ '+size+')。'+(joint.ok?route(joint)+'。每页最后一位读者退出后才能回收。':'入场失败时不占用部分页。下一轮再检查空闲页。'),{closeups:[pageMap(joint,match)],trace:pageTable(joint),step:prefix+2,
      note:note('共享后还要几页', '命中的页继续由两条请求共同读取。只给余下的词申请新页，分配失败时保留原来空闲的页。', 'D 的入场条件',
        [['分配前',joint.before+' 格'],['新增需求',joint.need+' 格'],['分配后',joint.left+' 格']], joint.ok?'D 已经入场。等最后一位使用者退出，共享页才可以回收。':'本轮没有足够的空页。换成较小的页，或回去核对哪些前缀可以共享。')})],
    [f('接收整本手册','有人上传了整本手册，短回答停了','下一批，空间够了。每轮只能算 4 格，手册一次占满了连续三轮。',paintTime(4),
      '短回答刚写了一个字，要到第 4 轮才能再出一个字。','独立测试第二批流量。12 格长输入与一个还需写 4 个字的短回答竞争每轮 4 格的预算。长输入独占时，前三轮没有解码机会。',{step:3,
      note:note('显存有空，计算也有空吗', '换一批请求。每轮最多算四格，长手册有十二格，短回答还要生成四个字。', '长输入先占满每一轮',
        [['第 1 至 3 轮','各读 4 格'],['第 4 轮','短回答续写'],['字间隔','4 轮']], '缓存解决能否放得下。每轮怎样分配计算预算，决定了老用户要等多久。')}),
     f('给短回答留位置','每轮读多少手册？','试着把一轮中的最后一格留给短请求。',paintTime(chunk),
      chunk===3?'手册第 4 轮才读完，比原来晚一轮。短回答每轮都有新字。':'手册第 3 轮就读完了。代价是旧请求连等三轮。','分块预填充把 12 格分成若干批。每轮先读 '+chunk+' 格，剩余位置供旧请求解码。最长字间隔为 '+schedule(chunk).gap+' 轮。这里按轮计时，不等同于真实 GPU 耗时。',
      {resume:'按每轮 '+chunk+' 格重放',closeups:[scheduleView(chunk)],choice:choose('policy','每轮读入','读 3 格，写 1 格','优先读 4 格'),step:4,
      note:note('给正在输出的请求留一格', '改变每轮新读入的格数。余下的预算可以给正在生成的短回答，观察两条时间线怎么一起变。', '每轮共 4 格预算',
        [['读入',chunk+' 格'],['手册读完','第 '+Math.ceil(12/chunk)+' 轮'],['最长字间隔',schedule(chunk).gap+' 轮']], policy?'手册先读完了，短回答要等到第四轮才能接着写。':'这叫分块预填充。长输入多读一轮，短回答能每轮接着写。')})],
    [f('重放两批请求','让同一批请求再来一次，谁还在排队？','沿用你的设置，每页 '+size+' 格、共享 '+match+' 格，每轮读手册 '+chunk+' 格。',report(size,match,chunk),
      'C 从等 5 轮变成等 1 轮。首轮就收到字的有 '+ok+' 条，原来只有 2 条。'+(ok<4?'D 还要多等一轮。':'接着看能否少等几轮就写完回答。'),
      '第一批按到达顺序服务。A、B、C 第 1 轮到，D 第 2 轮到。各需 4、1、2、4 轮，首轮末返回首字。假设读入算力足够，生成时尾页够用。\n最初按 16 格整批入场，等最慢的 A 结束才换批。调整后每一轮都检查余量。四条请求的首字等待为 '+first.join('、')+' 轮。第二批只测短回答最长字间隔，结果是 '+schedule(chunk).gap+' 轮。',{
      closeups:[0,1,2].map(speculation),
      note:note('把首字和后续字分开量', '重放两批请求。第一批记录从到达到收到首字要多久，第二批记录两个字之间最长等多久。', '沿用刚才选择的设置',
        [['C 首字',first[2]+' 轮'],['首轮收到字',ok+' 条'],['最长字间隔',schedule(chunk).gap+' 轮']], '缩短排队和减少生成停顿需要不同的调整。这里按轮比较，实际部署还要测每轮耗时。')})]
  ]
}
