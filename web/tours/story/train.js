import {choose, note} from './frames.js'
import { lesson as f,diagram } from './teaching.js'
import { memoryBank,packedMask,votes,costView } from './parallel.js'
import {pipelineSteps} from '../course/train.js'
import {pct,sum} from '../course/ink.js'
import {ink,gray,blue,sea,violet,white,orange,amber,ceramic,glass,rim,palette,local,
  part,tap,key,deck,cable,shadow,slab,box,dot,path,ln,label,times,many,caption} from './art.js'

function fan(x,y,r) {
  return dot(x,y,r,glass,'#a6bde2',1.6)+
    times(7,i=>'<g transform="rotate('+i*360/7+' '+x+' '+y+')">'+
      local(x,y,r/20,path('M0 0Q-16 -9 -4 -17Q6 -18 0 0','#849fca',1,'','#7391ba'))+'</g>')+
    dot(x,y,r*.24,rim)
}
function rack(x,y,s,id) {
  return part('gpu'+id,local(x,y,s,shadow(0,78,82,12)+slab(-56,-83,112,156,glass,12,8)+
    times(4,j=>slab(-47,-73+35*j,94,28,'#36537b',5,4)+fan(-28,-59+35*j,10)+
      times(4,k=>ln(-7+k*7,-65+35*j,-7+k*7,-54+35*j,'#a8bfdc',3))+
      dot(34,-59+35*j,3,j===2?orange:'#67e8c4'))))
}
function copies() {
  return deck(violet)+rack(375,148,.81,0)+rack(474,130,.94,1)+rack(576,148,.81,2)+
    times(8,i=>part('copy'+i,slab(29+i*14,21+i*8,163,140,ceramic,10,5)+
      ln(42+i*14,33+i*8,42+i*14,145+i*8,blue,4)))+
    label(213,110,'西湖游记',ink,142,24)+times(3,i=>ln(158,139+i*15,261-i*16,139+i*15,'#a4b4ca',5))+
    key(244,200,'× 8',86,41,blue,white,24)+label(474,21,'训练机房',violet,173,22)
}
function packing(done) {
  const lines=done?['AAAAAADD','BBBBBCCC']:['AAAAAA','BBBBB','CCC','DD']
  return label(334,24,'一行放 8 格　·　同色来自同一篇游记',ink,611,21)+
    slab(26,48,608,180,glass,21)+many(lines,(word,i)=>{
      const y=done?94+i*82:74+i*42
      return label(88,y,'第 '+(i+1)+' 行',white,95,19)+times(8,j=>{
        const k='ABCD'.indexOf(word[j]),x=147+j*59
        if(k<0) return box(x,y-15,54,30,'#8497b0',6)
        const id=word[j]+(j-word.indexOf(word[j]))
        return part('article'+id,slab(x,y-15,54,30,palette[k],6,4)+label(x+27,y,word[j],white,42,19))
      })+(done?ln(144+(6-i)*59,y-25,144+(6-i)*59,y+25,'#ffc35b',3):'')
    })+caption('16 个有效位置 ÷ '+8*lines.length+' 个计算位置 = '+pct(2/lines.length))
}
// 显存条共用刻度，40 GB 的红线固定不动。常驻状态与临时汇集的层分开画。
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
function gather({local,released,total},stage) {
  return label(124,24,'每片 '+local+' MB',ink,234,21)+label(480,24,'卡 1 的临时空间',ink,282,21)+
    many(palette,(c,i)=>{
      const y=64+i*49
      return part('gpu'+i,slab(30,y-21,187,42,glass,10,4)+fan(57,y,16)+label(104,y,'卡 '+(i+1),white,66,19)+
        slab(154,y-12,48,24,c,5,3))+
        (released?'':cable(223,y,358,98+32*i,c,4,i!==0))
    })+tap((stage+1)%3,slab(366,48,236,192,ceramic,21)+
      many(palette,(c,i)=>part('piece'+i,slab(394,85+i*32,179,27,released?'#c8d5e9':c,6,3)+(released?'':label(484,98+i*32,i?'从卡 '+(i+1)+' 接收':'本地已有',white,169,17))))+
      label(484,65,released?'已释放':stage?'反向 · 卡 1':'前向 · 卡 1',released?gray:blue,200,18))+
    caption('卡 1 累计接收　'+total+' MB　·　'+(released?'仍保留本地分片':'虚线是本地分片'),sea)
}
const counts=[2,6,2,6],grads=[1,3,1,3]
export const combine=weighted=>weighted ? sum(grads.map((v,i)=>v*counts[i]))/sum(counts) : sum(grads)/4
function reduction(weighted,compare=false) {
  const value=combine(weighted), center=compare?92:145
  return label(226,25,'每个格子是一份建议',ink,392,22)+label(556,25,'合并结果',ink,151,21)+
    many(counts,(n,i)=>{
      const y=72+i*49, width=weighted?n*1.6:5
      return part('gpu'+i,slab(14,y-20,118,40,glass,10,4)+fan(36,y,15)+label(87,y,'卡 '+(i+1),white,70,18))+
        times(n,j=>key(165+41*j,y,grads[i],35,33,palette[i],white,19))+
        cable(396,y,491,center+(i-1.5)*21,palette[i],width)+
        (n<6?ln(165+41*(n-1)+24,y,397,y,palette[i],width):'')
    })+part('mean',key(563,center,value,126,91,weighted?sea:amber,white,32))+
    (compare?label(564,161,'整批计算',ink,154,19)+key(563,202,combine(true),126,53,sea,white,28):'')+
    caption(compare?'整批共 40 ÷ 16 = 2.5　·　'+(weighted?'两边吻合':'相差 0.5'):weighted?'按位置等权　·　16 票':'按卡等权　·　4 票')
}
function pipeline(order) {
  const steps=pipelineSteps(1-order)
  let active=0
  const live=steps[0].map(v=>active+=Math.sign(v)), peak=Math.max(...live)
  return label(330,22,'沿时间向右读　·　数字是小批编号',ink,611,21)+
    many(steps,(line,i)=>{
      const y=69+62*i
      return part('gpu'+i,slab(12,y-25,635,50,glass,9,4)+fan(42,y,19)+label(94,y,'卡 '+(i+1),white,62,18))+
        many(line,(v,k)=>part('batch'+i+'-'+(v||'idle'+k),key(161+k*50,y,v?Math.abs(v):'·',44,36,v>0?blue:v<0?sea:gray,white,21)))
    })+label(70,202,'卡 1 暂存',gray,128,20)+
    many(live,(v,i)=>times(v,k=>slab(140+i*50,217-12*k,41,9,v===peak?orange:'#99b0da',3,2)))+
    caption('峰值 '+peak+' 份　·　每张卡仍空等 2 格')
}
export function restore(every) {
  const saved=Math.floor(11/every)*every
  return {saved,lost:11-saved,cost:saved/every+11-saved}
}
function recovery(every) {
  const {saved,lost,cost}=restore(every)
  return label(330,25,'第 11 步结束　·　卡 3 掉线',amber,570,22)+
    part('gpu2',slab(17,52,629,83,glass,14,6)+fan(59,93,29))+
    times(11,i=>{
      const x=120+i*49,checkpoint=(i+1)%every===0
      return key(x,93,i+1,42,49,i<saved?sea:amber,white,21)+
        (checkpoint?ln(x,137,x,162,blue,3)+key(x,186,'存',47,41,blue,white,20):'')
    })+caption('存了 '+saved/every+' 次　＋　重做 '+lost+' 步　＝　额外 '+cost+' 格时间')
}
function check(leak) {
  const n=leak?8:0
  return deck(violet)+rack(108,136,.94,0)+label(382,28,'没见过的题，答对 6 / 10',ink,452,21)+
    times(10,i=>key(201+i*44,81,i<6?'✓':'×',39,46,i<6?sea:amber,white)+
      (i<n?key(201+i*44,146,'✓',39,46,violet,white):''))+
    label(393,205,'加入 '+n+' 道原题　·　总分 '+pct((6+n)/(10+n)),leak?violet:sea,414,22)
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
    [f('收集杭州游记','一张显卡装不下，四张怎么一起训？','先清点训练材料。光是这篇西湖游记，就从不同网站收了八遍。',diagram(copies(),'8 份文件说的是同一件事','保留 1 份，少重复学 7 次',sea),
      '如果全部保留，模型会把同一段话练八遍。我们先去重。','对规范化后完全一致的文本只留一份。近似转载可以先按片段相似度筛出候选，再核对，避免误删不同的行程。',{
      note:note('先数有几篇不同的游记', '同一篇游记被转载八次，按文件抽样就会反复抽到同一段话。先把重复的副本找出来。', '核对同一篇文章',
        [['收到','8 份'],['保留','1 份'],['移除','7 份']], '对完全相同的内容可以直接去重。两篇都提到西湖时，还要核对行程等细节，避免误删。')})],
    [f('只留一份游记','加上另外三篇，为什么有一半是空的？','四篇长度分别是 6、5、3、2。每篇单独占一行，灰格也要参与这一批的计算。',diagram(packing(false),'灰格虽然不计分，仍占位置','32 格里空了 16 格',amber),
      '四篇合起来只有 16 格，却占了 32 格的位置。','这是按固定长度补齐、没有跳过填充计算的例子。有效率为 (6+5+3+2) ÷ 32 = 50%。',{
      note:note('灰格也占着位置', '每篇游记占一行，每行补齐到八格。灰格不提供学习目标，这次计算却仍为它们留了位置。', '四行一共 32 格',
        [['有效','6 + 5 + 3 + 2'],['补齐','32 − 16 = 16'],['利用率','16 ÷ 32 = 50%']], '同一批文字，换个排列就有机会把空位省下来。先找能凑成八格的两篇。')}),
     f('让短文补空位','把长短游记拼成两行','6 格配 2 格，5 格配 3 格。橙色竖线把两篇文章隔开。',diagram(packing(true),'短文接在长文后面','橙线两边要隔开读取',sea),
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
     f('试算其中一层','每张卡只有四分之一，怎么计算完整的一层？','跟着卡 1 看一层 400 MB 的权重。先拼齐做前向，算完释放，再做反向。',diagram(gather(transfer,release),['四片拼齐才能算这一层','释放副本，自己的分片还在','反向时缺的三片要重传'][release],release===1?'常驻分片仍有 100 MB':'本次再收 '+transfer.received+' MB',sea),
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
    [f('分发同一批数据','四张卡各读一批，更新时听谁的？','四张卡分别读 2、6、2、6 个位置。每格里的数是对同一个参数的修改建议。',diagram(reduction(!vote),vote?'四张卡各占四分之一':'六格的卡应该有三倍权重','合并后的梯度是 '+value,vote?amber:sea),
      '合并得到 '+value+'。下一步把四张卡还原成一批，看看能不能对上。',merge,{closeups:[votes(counts,grads,vote)],resume:vote?'复算按卡均值':'复算位置均值',trace:[['显卡','有效位置','局部均值','合并权重'],...counts.map((n,i)=>['卡 '+(i+1),n,grads[i],vote?'1/4':n+'/16'])],choice:choose('vote','各算一票的单位','按有效位置','按显卡'),
      note:note('一张卡该算几票', '四张卡各自算出平均建议。第二张卡读了六格，第一张卡只读两格，每格等权时第二张卡应占三倍权重。', vote?'每张卡各算一票':'每个有效位置各算一票',
        [['建议均值','1、3、1、3'],['票数',vote?'1、1、1、1':'2、6、2、6'],['合并结果',value]], '切换合并方法。把各卡均值乘以有效位置数，就能还原每张卡的建议总和。')}),
     f('用整批复算','合并后，和单卡结果一致吗？','现在不分卡，把 16 份建议全部加起来，再除以 16。',diagram(reduction(!vote,true),'拆分不应改变同一批的答案',vote?'按卡平均，偏小了 0.5':'按位置平均，和整批相同',vote?amber:sea),
      vote?'直接平均让小批次的影响过大。把各卡总和相加后除以 16 就能修正。':'合并正确。各卡用一致的全局梯度更新自己负责的那部分参数。',merge,{step:3,
      note:note('用整批结果做校验', '把同一批数据交给一张卡。它看到十六个有效位置，建议之和是 40，平均值就是 2.5。', '同一个参数的两种算法',
        [['四卡合并',value],['整批计算',40/16],['相差',Math.abs(value-2.5)]], vote?'卡上样本数不等，直接平均各卡结果会偏向小批次。回上一步按有效位置试试。':'两种算法对上了。可以把合并出的梯度交给各卡更新对应参数。')})],
    [f('沿时间看两段计算','把模型分成前后两段，为什么还有卡在等？','换个分工试验。只看相邻两段，蓝格做前向，绿格做反向，点是空等。',diagram(pipeline(order),'蓝格存结果，绿格才释放',order?'攒到 4 份才开始释放':'边算边释放，最多留 2 份',sea),
      order?'先积攒四份结果，之后才按相反顺序释放。':'前后向穿插，第一段最多只留两份结果。两段依然各有两格空等。','这里单独比较流水线并行。每段 10 个时间槽，8 个工作、2 个空等。前后向交替（1F1B）让在途激活峰值从 4 降到 2，气泡率仍是 20%。',
      {choice:choose('order','计算顺序','前后穿插','先做完前向'),step:2-order,
      note:note('等空位和存结果是两笔账', '每做一次前向，先保留一份结果，等反向用完才能释放。看蓝格和绿格在时间上隔了多远。', '第一段计算的时间线',
        [['各段工作','8 格'],['各段空等','2 格'],['最多暂存',order?'4 份':'2 份']], '这两种排法都有 20% 的空等时间。前后向穿插能让更早产生的结果更早释放。')})],
    [f('跑到第 11 步','训练到半夜，第三张卡掉线了','最后一次存好的状态还在。改变存档间隔，看看有多少橙格要重做。',diagram(recovery(every),'回到第 '+saved+' 步的存档','还差 11 − '+saved+' = '+lost+' 步',amber),
      restored+'每次存档也占一格时间。','假设每次都成功把所有分片写入同一份完整快照。恢复模型、优化器、调度器、随机状态和数据位置。额外时间 = 存档次数 + 未保存步数。这里固定了故障时刻。',
      {closeups:[costView(costs,save)],resume:'从第 '+saved+' 步恢复',choice:choose('save','多久存一次','每 4 步','每 2 步','每 6 步'),step:[2,1,3][save],
      note:note('恢复要从完整存档开始', '故障发生在第 11 步。回到最近一次完整存档，后面没有保存的步数都要补算。', '每 '+every+' 步存一次',
        [['已存到','第 '+saved+' 步'],['补算',lost+' 步'],['额外用时',cost+' 格']], '每存一次也花一格时间。恢复时还要找回优化器、随机状态和下一批数据的位置。')})],
    [f('从存档恢复','换一批没见过的行程，它学会了多少？',restored+'额外花了 '+cost+' 格时间。训练结束后，先用新题验收。',diagram(check(leak),leak?'混入八道见过且答对的题':'只拿十道新题验收',leak?'总分上涨，新题仍只对 6 道':'6 ÷ 10 = 60%',leak?amber:sea),
      leak?'分数提高了，可它在新题上仍只答对六道。开头清理过的转载也可能污染评测。':'新题正确率是 60%。它学会续写了一些行程，可它知道怎样直接回答旅客吗？','示意评测固定 10 道新题的结果。加入 8 道见过且全答对的题后，14 ÷ 18 ≈ 77.8%。评测前要检查训练与测试之间的重叠。',{choice:choose('leak','评测资料','只看新题','混入原题'),
      note:note('分数变高，再看题目', '这次验收固定十道没见过的题，其中六道答对了。把练过的题混进来，观察总分怎么变。', '当前评测集',
        [['新题','6 / 10'],['练过的题',leak?'8 / 8':'未加入'],['总正确率',leak?'77.8%':'60%']], '两次验收在新题上的成绩完全相同。先检查训练集和评测集有没有重复，才能判断模型是否进步。')})]
  ]
}
