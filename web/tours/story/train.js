import { choose,note } from './frames.js'
import { lesson as f } from './teaching.js'
import { detail } from './experiment.js'
import { stage,range } from '../basic/volume.js'
import { memoryBank,packedMask,votes,costView,exchange } from './parallel.js'
import { pipelineSteps } from '../course/train.js'
import { sum,fix } from '../course/ink.js'
import { blue,sea,violet,amber,ink } from './art.js'

const gray='#c9d9ef',colors=[blue,violet,'#438aab',sea]

function copies() {
  const s=stage('duplicates',.35,.48)
  range(8,i=>{
    const z=(i%2)*104-52,x=(Math.floor(i/2)-1.5)*89
    s.tile('sheet'+i,[x,0,z],[76,7,93],i?gray:sea)
    ;[51,44,26,51].forEach((w,j)=>s.tile('glyph'+i+j,[x-26+w/2,4,z+j*15-26],[w,2,6],i?blue:'#ddfffb'))
  })
  s.tag('sheet0','保留',sea,-26,-43,68,true)
  s.tag('sheet7','逐字相同',blue,2,44,101)
  s.describe('先比较规范化后的文本','这条指令的采样权重从 8 降到 1')
  s.panel('设备操作样本',[['文件','8 份'],['内容','1 种',sea],['重复','7 份',amber]],'只取一份',sea)
  return s.view()
}

function packing(done) {
  const s=stage('pack',.18,.84,[23,23,390,234])
  ;[6,5,3,2].forEach((n,i)=>{
    const z=done?(i===0||i===3?-40:40):(i-1.5)*63
    const start=done&&i>1?8-n:0
    range(done?n:8,k=>s.tile('segment'+i+k,[(k+start-3.5)*43,k<n?10:3,z],[39,k<n?20:6,52],k<n?colors[i]:gray))
    if(start)s.tile('cut'+i,[(start-4)*43,15,z],[3,35,58],amber)
  })
  s.tag('segment00','6 格',blue,0,-32,62)
  s.tag(done?'segment30':'segment26',done?'补入 2 格':'填充',done?sea:ink,0,32,101)
  s.describe(done?'两篇接在一起，跨篇处用橙线隔开':'每行补到八个位置，灰色为填充',done?'6 + 2 和 5 + 3 刚好填满':'16 个有效位置，另有 16 个空位')
  s.panel('槽位利用率',[['有效',16,blue],['填充',done?0:16,amber],['分配',done?16:32]],done?'100%':'50%',done?sea:amber)
  return s.view()
}

function gather({local,released,total,received}) {
  const s=stage('all-gather',.25,.45,[22,20,391,235])
  colors.forEach((c,i)=>{
    const x=(i-1.5)*78
    s.tile('gpu'+i,[x,-5,55],[74,8,69],'#889cbd')
    s.tile('shard'+i,[x,10,55],[67,22,57],c)
    if(!released) {
      s.rod('pass'+i,[x,24,55],[x,104,-22],c,2.6,true)
      s.tile('layer'+i,[x,119,-22],[75,27,74],c)
      s.nodes.at(-1).origin='shard'+i
    }
  })
  s.tag('shard0','本地分片',blue,-16,35,97,true)
  s.tag(released?'shard2':'layer2',released?'远端保留':'本层临时副本',sea,10,-35,133)
  s.describe(released?'释放拼出的整层，各卡仍保留本地分片':'卡 1 收到其余三张卡的副本','本次接收 '+received+' MB，累计 '+total+' MB')
  s.panel('卡 1 的权重',[['常驻',local+' MB'],['临时',released?'0 MB':'400 MB',violet],['本次接收',received+' MB',blue]],'累计 '+total+' MB')
  return s.view()
}

function reduction(weighted) {
  const s=stage('allreduce',.2,.31,[26,20,389,238])
  const mean=combine(weighted)
  counts.forEach((n,i)=>{
    const x=88*(i-1.5),c=i%2?sea:blue
    range(n,j=>s.tile('vote'+i+j,[x,grads[i]*8,(j-(n-1)/2)*22+47],[68,grads[i]*16,18],c))
    s.rod('reduce'+i,[x,grads[i]*16+3,47],[0,125,-25],c,weighted?n:3,true)
  })
  s.tile('mean',[0,145,-25],[130,26,64],weighted?sea:amber)
  s.tag('mean','均值 '+mean,weighted?sea:amber,0,-31,99,true)
  s.tag('vote00','每格 1',blue,-15,30,83)
  s.tag('vote15','每格 3',sea,5,32,83)
  s.describe('线越粗，这张卡在合并中占的份额越大',weighted?'按位置加权，六格的权重是两格的三倍':'按卡平均，每张卡都占四分之一')
  const units=weighted?counts:counts.map(()=>1)
  s.panel('归约梯度',[['分子',sum(units.map((n,i)=>n*grads[i]))],['分母',sum(units)],['商',mean]],'梯度 '+mean,weighted?sea:amber)
  return s.view()
}

function wholeBatch(weighted) {
  const mean=combine(weighted),full=combine(true)
  const s=stage('single-reduction',-.23,.4,[27,20,387,232])
  let pos=0
  counts.forEach((n,i)=>range(n,j=>{
    const x=(pos++-7.5)*21,h=grads[i]*36
    s.tile('vote'+i+j,[x,h/2,0],[19,h,58],grads[i]===1?blue:sea)
  }))
  // 把局部均值复制为原位置数，保留这一批的总和。
  s.tile('plane',[0,36*full,0],[344,2,105],violet,.45)
  s.rod('multiple',[-172,36*mean,53],[172,36*mean,53],weighted?sea:amber,2)
  s.tag('plane','整批 '+full,violet,28,-56,105)
  s.tag('multiple','四卡 '+mean,weighted?sea:amber,7,35,94,true)
  s.describe('恢复到 16 个位置，紫面是整批的平均值',weighted?'按位置合并，线与平面重合':'直接按卡平均，线落在平面下方')
  s.panel('同一批的梯度',[['整批',full,violet],['四卡',mean],['偏差',mean-full]],weighted?'两边相等':'少了 '+(full-mean),weighted?sea:amber)
  return s.view()
}

export function moments(grads,beta=.5) {
  const avg=values=>values.reduce((v,g)=>v*beta+(1-beta)*g,0)/(1-beta**values.length)
  const m=avg(grads),v=avg(grads.map(g=>g*g))
  return {m,v,step:m/Math.sqrt(v)}
}

function adamView() {
  const s=stage('adam-scale',.38,.47,[30,24,384,230])
  const pair=[[1,1],[3,0]].map(g=>moments(g))
  pair.forEach(({m,v,step},i)=>{
    ;[m,v,step].forEach((n,j)=>s.tile('g'+i+j,[i*174+j*41-128,n*24,0],[37,n*48,49],[blue,violet,sea][j]))
    s.tag('g'+i+'0',i?'先 3 后 0':'连续两个 1',blue,5,48,113)
    s.tag('g'+i+'1','平方均值 '+v,violet,0,-v*20-28,123)
  })
  s.describe('蓝色均值相同，紫色越高，绿色步子越短','方向由一阶矩给出，二阶矩调整步幅')
  s.panel('除以均方根',[['1 再 1','1 / √1',blue],['3 再 0','1 / √3',violet]],'1 与 '+fix(pair[1].step),sea)
  return detail('追踪 Adam 的两份记录','平均梯度一样，更新量为什么不同？','两个参数各看两次梯度。两次的权重为 1/3 和 2/3。绿色是除以均方根之后的步长。',s.view(),
    '第二组出现过较大的梯度 3，平方后贡献 9。两组一阶矩相同，第二组只走约 58%。',
    '两种衰减率都取 0.5，从零初始化。两步后除以 1 − 0.5² 做偏差修正。这里省略 ε，展示的是更新量绝对值与学习率之比。',
    ['多存的两份数用在这里','第一份记录跟踪梯度的加权平均，第二份跟踪梯度平方的加权平均。','偏差修正后',pair.map(({m,v,step},i)=>[i?'3、0':'1、1','m = '+m,'v = '+v,fix(step)])])
}

function pipeline(order) {
  const s=stage('pipe-batches',.09,.68,[23,17,398,237])
  const steps=pipelineSteps(1-order)
  let active=0
  const live=steps[0].map(v=>active+=Math.sign(v)),peak=Math.max(...live)
  steps.forEach((line,i)=>line.forEach((v,j)=>{
    s.tile('work'+i+'-'+(v||'idle'+j),[(j-4.5)*37,6,i*47+21],[34,v?18:5,42],v>0?blue:v<0?sea:gray)
    if(!i)range(live[j],k=>s.tile('hold'+j+k,[(j-4.5)*37,7+17*k,-56],[31,14,44],violet))
  }))
  s.tag('hold'+live.indexOf(peak)+(peak-1),'峰值 '+peak+' 份',violet,0,-33,94,true)
  s.tag('work0-1','前向',blue,-3,35,64)
  s.tag('work1--4','反向',sea,14,32,64)
  s.describe('两排格子是两段计算，时间从左向右','紫色记录第一段尚未做反向的激活数')
  s.panel('每一段',[['工作','8 格',blue],['空等','2 格'],['空等占比','20%']], '峰值 '+peak+' 份',violet)
  return s.view()
}

function recovery(every) {
  const {saved,lost}=restore(every)
  const s=stage('snapshot',-.27,.42,[24,28,396,230])
  range(11,i=>{
    const x=(i-5)*32,ok=i<saved
    s.tile('step'+i,[x,8,35],[29,16,75],ok?blue:amber)
    if((i+1)%every===0) {
      s.rod('write'+i,[x,22,35],[x,77,0],sea,2,true)
      range(4,k=>s.tile('save'+i+k,[x,82+k*9,0],[48,7,55],sea))
    }
  })
  s.tag('save'+(saved-1)+'3','已存到 '+saved,sea,0,-34,101,true)
  s.tag('step10','中断',amber,15,29,77)
  s.describe('每个绿色存档包括四个分片','橙色的 '+lost+' 步没有写入存档')
  s.panel('回滚到完整快照',[['已算',11],['已存',saved,sea],['补算',lost,amber]],'从第 '+(saved+1)+' 步开始')
  return s.view()
}

function check(leak) {
  const s=stage('held-out',.21,.58,[22,20,396,236])
  range(leak?18:10,i=>{
    const x=((i%5)-2)*54,z=Math.floor(i/5)*50
    s.tile('problem'+i,[x,0,z],[50,7,43],gray)
    if(i<6||i>=10)s.tile('hit'+i,[x,19,z],[40,30,34],i<6?sea:amber)
  })
  s.tag('hit2','新题答对',sea,-5,-39,101)
  s.tag(leak?'hit17':'problem8',leak?'原题送分':'答错',amber,0,36,100,true)
  s.describe('绿色只数新题，橙色代表见过的题','固定十道新题，答对的依然只有六道')
  s.panel('对照评测',[['新题','6 / 10',sea],['原题',leak?'8 / 8':'未加入',amber]],leak?'14 / 18 ≈ 77.8%':'6 / 10 = 60%')
  return s.view()
}


export const memorySizes=n=>[14,14,84].map((v,i)=>i>=3-n?v/4:v)
function memory(level,single=false) {
  return memoryBank(memorySizes(level),level,single)
}
// 只统计卡 1 为这一层接收的权重，不含梯度、发送量和通信缓冲。
export function gatherCost(stage) {
  const layer=400, local=layer/4, remote=layer-local
  const released=stage===1
  return {layer,local,released,received:released?0:remote,total:remote*(stage===2?2:1)}
}

const counts=[2,6,2,6],grads=[1,3,1,3]
export const combine=weighted=>weighted ? sum(grads.map((v,i)=>v*counts[i]))/sum(counts) : sum(grads)/4

export function restore(every) {
  const saved=Math.floor(11/every)*every
  return {saved,lost:11-saved,cost:saved/every+11-saved}
}

export default function train({release=0,vote=0,order=0,save=0,leak=0}={}) {
  const intervals=[4,2,6]
  const costs=intervals.map(interval=>({interval,...restore(interval)}))
  const every=intervals[save],{saved,lost,cost}=restore(every)
  const transfer=gatherCost(release)
  const value=combine(!vote)
  const merge='按每个有效位置等权，四张卡的和为 2 + 18 + 2 + 18 = 40，除以 16 得 2.5。按卡平均是 (1 + 3 + 1 + 3) ÷ 4 = 2。默认按卡平均时，可先按各卡有效位置数调整本地损失。'
  const restored='用第 '+saved+' 步的存档，补算 '+lost+' 步。'
  return [
    [f('收集助理训练数据','给助理训练，四张卡怎么分工？','上次由我们手写打分规则。这次让模型从手册里学。先看收来的八份说明，有几份不同？',copies(),
      '如果全部保留，模型会把同一段话练八遍。我们先去重。','对规范化后完全一致的文本只留一份。近似转载可以先按片段相似度筛出候选，再核对，避免误删不同的设备指令。',{
      note:note('先数有几篇不同的说明', '同一篇说明被转载八次，按文件抽样就会反复抽到同一段话。先把重复的副本找出来。', '核对同一篇文章',
        [['收到','8 份'],['保留','1 份'],['移除','7 份']], '对完全相同的内容可以直接去重。两篇都提到调灯时，还要核对设备指令等细节，避免误删。')})],
    [f('只留一份说明','四篇说明只用了一半的位置，能省多少？','四篇长度分别是 6、5、3、2。每篇单独占一行，灰格也要参与这一批的计算。',packing(false),
      '四篇合起来只有 16 格，却占了 32 格的位置。','这是按固定长度补齐、没有跳过填充计算的例子。有效率为 (6+5+3+2) ÷ 32 = 50%。',{
      note:note('灰格也占着位置', '每篇说明占一行，每行补齐到八格。灰格不提供学习目标，这次计算却仍为它们留了位置。', '四行一共 32 格',
        [['有效','6 + 5 + 3 + 2'],['补齐','32 − 16 = 16'],['利用率','16 ÷ 32 = 50%']], '同一批文字，换个排列就有机会把空位省下来。先找能凑成八格的两篇。')}),
     f('让短文补空位','把四篇说明拼成两行','6 格配 2 格，5 格配 3 格。橙色竖线把两篇文章隔开。',packing(true),
      '16 格都用上了。把文章连起来后，第二篇的第一个字能看见第一篇吗？','这里保持文档独立。用分块因果遮罩隔开注意力，忽略跨边界的预测目标，按需重置位置。接下来用 16 个有效位置演示资源分配。',{step:3,
      closeups:[packedMask()],note:note('同一行也要分清文章', '长文后面接一篇短文。两篇挨着存放，只让每个字读取自己那篇的前文。', '把四行装成两行',
        [['第一行','6 + 2 = 8'],['第二行','5 + 3 = 8'],['利用率','16 ÷ 16 = 100%']], '这叫序列打包。竖线处还要跳过跨篇预测，免得上一篇的结尾被拿来猜下一篇的开头。')})],
    [f('装进一张显卡','14 GB 的模型，开训怎么要 112 GB？','就算数据收拾好了，40 GB 的卡也装不下整套训练状态。从下往上是权重、梯度和更新记录。',memory(0,true),
      '训练还要存梯度、精度更高的主权重，以及 Adam 用来记住更新方向和大小的两份记录。','70 亿参数，每个参数用 2 字节半精度权重、2 字节梯度、4 字节主权重、两份各 4 字节的 Adam 状态。合计 16 字节，按十进制是 112 GB。',{
      note:note('把每个参数的账算全', '70 亿个参数，半精度权重占 14 GB。训练时还得记下梯度、主权重和两份更新记录。', '按每个参数的字节数计算',
        [['权重和梯度','2 + 2'],['主权重和动量','4 + 4 + 4'],['合计','16 字节']], '70 亿乘 16 字节得到 112 GB。中间结果还没算进来，单张 40 GB 卡已经放不下。')})],
    [f('再接三张卡','四张显卡一共 160 GB，够放 112 GB 吗？','先让每张卡各读一批文章。看每摞的高度。红色平面标记了单卡的容量上限。',memory(0),
      '算力可以分摊，四份相同的副本仍然各占 112 GB。先挑最大的紫色部分拆开。','只做数据并行时，每张卡都有独立的模型、梯度、优化器状态。只有把状态分片，才可能减少单卡占用。',{
      note:note('卡数变了，副本也多了','把同一套模型复制到四张卡上。每张卡处理不同的输入，但更新用的三类数据都要在本地备齐。','每张卡都对照自己的上限',
        [['每卡需要','112 GB'],['每卡容量','40 GB'],['超出','72 GB']],'加卡可以让不同数据同时计算。要让大模型放得下，还得改变训练状态的存放方式。')}),
     f('先拆最大的那份','每张卡只管四分之一的更新记录','蓝色权重和绿色梯度暂时都保留完整副本，只分紫色部分。',memory(1),
      '84 GB 分成四份，每卡放 21 GB。加回其他两份，每卡还有 49 GB，依然装不下。','这种做法对应 ZeRO-1。进一步分梯度时，每卡常驻 14 + 3.5 + 21 = 38.5 GB。运行还需要额外空间。',{step:2,
      note:note('先把更新记录分开', '四张卡各保存一份权重和梯度。最大的 84 GB 更新状态分成四份，每张卡负责其中一份。', 'ZeRO 第一级的单卡用量',
        [['权重和梯度','14 + 14 GB'],['更新状态','84 ÷ 4 = 21 GB'],['合计','49 GB']], '比 40 GB 多出 9 GB。再把梯度分开，每张卡就少存 10.5 GB。')}),
     f('再拆绿色梯度','刚刚塞下，还有多少空间能用？','绿色的梯度也按四张卡拆分。蓝色权重仍是一份完整的副本。',memory(2),
      '每卡常驻 38.5 GB，只剩 1.5 GB。计算时如果中间结果太大，仍可能放不下。','ZeRO-2 将梯度和优化器状态分片。各卡归约并留下自己的梯度片段，更新负责的参数，再交换更新后的权重。',{
      step:3,note:note('分完梯度能省多少','每张卡只保留自己负责的那一段梯度。权重暂时不动，对比上一步绿条缩短了多少。','ZeRO 第二级的单卡用量',
        [['权重','14 GB'],['梯度','14 ÷ 4 = 3.5 GB'],['更新状态','21 GB']],'三者相加为 38.5 GB。只算常驻状态已经能放下。把权重也分开，就能给中间结果多留出些空间。')}),
     f('最后拆蓝色权重','四张卡，合存一套训练状态','把蓝色的权重也分成四份。看四摞数据离红色平面还有多远。',memory(3),
      '每卡常驻 28 GB，留下 12 GB 给临时数据。真正计算某一层时，还得把这一层拼回来。','这对应 ZeRO-3。112 ÷ 4 = 28 GB，只算常驻训练状态。还须检查暂时聚合的层、通信缓冲和前向中间结果占用的峰值。',{step:4,
      note:note('合起来仍有完整模型', '把三类状态都均分到四张卡。需要某一层时，先从其他卡取回缺的权重，用完再释放。', 'ZeRO 第三级的单卡用量',
        [['权重和梯度','3.5 + 3.5 GB'],['更新状态','21 GB'],['合计','28 GB']], '每张卡余下 12 GB。临时拼回的权重、通信缓冲和中间结果都要从这里分配。')}),
     f('试算其中一层','每张卡只有四分之一，怎么计算完整的一层？','跟着卡 1 看一层 400 MB 的权重。先拼齐做前向，算完释放，再做反向。',gather(transfer,release),
      ['本地已有 100 MB，只需再接收 300 MB。算完立刻释放会怎样？','完整层的临时副本已释放。反向还要用到这一层，试试再取一次。','同一层又取了一次。保留完整层可以少收 300 MB，但要让它一直占着显存。'][release],
      '这里演示 ZeRO-3 在前向后重新分片。每次 all-gather，四张卡都拼齐本层。单卡只从其余三张卡接收 3 × 100 MB。只统计这层权重的单卡接收量，未计发送、梯度通信和缓冲开销。',{
      step:4,choice:{...choose('release','当前层的临时空间','前向拼齐','算完释放','反向再取'),actions:['拼回本层','释放临时副本','反向再拼一次']},
      trace:[['阶段','本次接收','累计接收'],...['前向收集','释放','反向收集'].slice(0,release+1).map((s,i)=>{
        const {received,total}=gatherCost(i)
        return [s,received+' MB',total+' MB']
      })],
      note:note('释放之后的通信代价','每张卡都保留四分之一。计算这一层时，通过 all-gather 向另外三张卡收集缺少的分片。', '只看卡 1 收到的权重',
        [['本地常驻',transfer.local+' MB'],['本次接收',transfer.received+' MB'],['累计接收',transfer.total+' MB']],
        transfer.released?'临时副本已释放，本地的 100 MB 还在。反向再次用到同一层时，需要重新收集。':'一层权重有 '+transfer.layer+' MB。保留完整层直到反向可以省掉第二次收集，代价是更长时间占用显存。')})],
    [f('分发同一批数据','四张卡各读一批，更新时听谁的？','四张卡分别读 2、6、2、6 个位置。每格里的数是对同一个参数的修改建议。',reduction(!vote),
      '按'+(vote?'卡':'有效位置')+'平均会得到 '+value+'。跟着一个参数，看每张卡实际发出什么。',merge,{closeups:[votes(counts,grads,vote),exchange(counts,grads,vote,1),exchange(counts,grads,vote,2)],resume:vote?'复算按卡均值':'复算位置均值',trace:[['显卡','有效位置','局部均值','合并权重'],...counts.map((n,i)=>['卡 '+(i+1),n,grads[i],vote?'1/4':n+'/16'])],choice:choose('vote','各算一票的单位','按有效位置','按显卡'),
      note:note('一张卡该算几票', '四张卡各自算出平均建议。第二张卡读了六格，第一张卡只读两格，每格等权时第二张卡应占三倍权重。', vote?'每张卡各算一票':'每个有效位置各算一票',
        [['建议均值','1、3、1、3'],['票数',vote?'1、1、1、1':'2、6、2、6'],['合并结果',value]], '切换合并方法。把各卡均值乘以有效位置数，就能还原每张卡的建议总和。')}),
     f('用整批复算','合并后，和单卡结果一致吗？','现在不分卡，把 16 份建议全部加起来，再除以 16。',wholeBatch(!vote),
      vote?'直接平均让小批次的影响过大。把各卡总和相加后除以 16 就能修正。':'合并正确。各卡用一致的全局梯度更新自己负责的那部分参数。',merge,{step:3,closeups:[adamView()],
      note:note('用整批结果做校验', '把同一批数据交给一张卡。它看到十六个有效位置，建议之和是 40，平均值就是 2.5。', '同一个参数的两种算法',
        [['四卡合并',value],['整批计算',40/16],['相差',Math.abs(value-2.5)]], vote?'卡上样本数不等，直接平均各卡结果会偏向小批次。回上一步按有效位置试试。':'两种算法对上了。可以把合并出的梯度交给各卡更新对应参数。')})],
    [f('沿时间看两段计算','把模型分成前后两段，为什么还有卡在等？','换个分工试验。只看相邻两段，蓝格做前向，绿格做反向，灰格是空等。',pipeline(order),
      order?'先积攒四份结果，之后才按相反顺序释放。':'前后向穿插，第一段最多只留两份结果。两段依然各有两格空等。','这里单独比较流水线并行。每段 10 个时间槽，8 个工作、2 个空等。前后向交替（1F1B）让在途激活峰值从 4 降到 2，气泡率仍是 20%。',
      {choice:choose('order','计算顺序','前后穿插','先做完前向'),step:2-order,
      note:note('等空位和存结果是两笔账', '每做一次前向，先保留一份结果，等反向用完才能释放。看蓝格和绿格在时间上隔了多远。', '第一段计算的时间线',
        [['各段工作','8 格'],['各段空等','2 格'],['最多暂存',order?'4 份':'2 份']], '这两种排法都有 20% 的空等时间。前后向穿插能让更早产生的结果更早释放。')})],
    [f('跑到第 11 步','训练到半夜，第三张卡掉线了','最后一次存好的状态还在。改变存档间隔，看看有多少橙格要重做。',recovery(every),
      restored+'每次存档也占一格时间。','假设每次都成功把所有分片写入同一份完整快照。恢复模型、优化器、调度器、随机状态和数据位置。额外时间 = 存档次数 + 未保存步数。这里固定了故障时刻。',
      {closeups:[costView(costs,save)],resume:'从第 '+saved+' 步恢复',choice:choose('save','多久存一次','每 4 步','每 2 步','每 6 步'),step:[2,1,3][save],
      note:note('恢复要从完整存档开始', '故障发生在第 11 步。回到最近一次完整存档，后面没有保存的步数都要补算。', '每 '+every+' 步存一次',
        [['已存到','第 '+saved+' 步'],['补算',lost+' 步'],['额外用时',cost+' 格']], '每存一次也花一格时间。恢复时还要找回优化器、随机状态和下一批数据的位置。')})],
    [f('从存档恢复','换一批没见过的设备指令，它学会了多少？',restored+'额外花了 '+cost+' 格时间。训练结束后，先用新题验收。',check(leak),
      leak?'分数提高了，可它在新题上仍只答对六道。开头清理过的转载也可能污染评测。':'新题正确率是 60%。它能续写操作手册，能直接回答我的问题吗？','示意评测固定 10 道新题的结果。加入 8 道见过且全答对的题后，14 ÷ 18 ≈ 77.8%。评测前要检查训练与测试之间的重叠。',{choice:choose('leak','评测资料','只看新题','混入原题'),
      note:note('分数变高，再看题目', '这次验收固定十道没见过的题，其中六道答对了。把练过的题混进来，观察总分怎么变。', '当前评测集',
        [['新题','6 / 10'],['练过的题',leak?'8 / 8':'未加入'],['总正确率',leak?'77.8%':'60%']], '两次验收在新题上的成绩完全相同。先检查训练集和评测集有没有重复，才能判断模型是否进步。')})]
  ]
}
