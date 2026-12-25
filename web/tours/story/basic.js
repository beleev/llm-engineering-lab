import { detail } from './experiment.js'
import { bench } from './workbench.js'
import * as spatial from '../basic/spatial-views.js'
import { frame, choose, note } from './frames.js'
import { first,round,percent,fmt,maxIndex } from '../basic/figures.js'
import { greedySteps } from '../basic/training.js'
import { vocab,softmax,attention,mixValues,mixAttention,finishBlock,blockForward,forward,readout,lossOf,rate } from '../basic/model.js'
import { intro } from '../basic/intro.js'
import { notes, checkpoint, generation } from '../basic/notes.js'
import { backtrack } from '../basic/reverse.js'
import { scoreView,adamView,pairUpdate,questionLoss,checkpoints } from '../basic/loss-views.js'

const {w,f:base}=first
const vector=a=>a.map(x=>fmt(x)).join('，')
const ids=['h₁','e₂','l₃','l₄']
// 只改变可见范围。继续通过投影、前馈层和输出层，得到这次对照的预测。
export function windowRun(width) {
  if (width===4) return base
  const layer=blockForward(w,base.x,true,width)
  return {ids:base.ids,x:base.x,...layer,...readout(w,layer.block)}
}
export function probeScore(delta) {
  const scores=base.logits[3].slice()
  scores[3]+=delta
  const p=softmax(scores)[3]
  const loss=first.loss+(Math.log(base.probs[3][3])-Math.log(p))/4
  return {delta,score:scores[3],p,loss,grad:(p-1)/4}
}
export function adamStep(step) {
  const prev=round(step-1), next=round(step)
  return {step,start:prev.w.tok[2][0],end:next.w.tok[2][0],gradient:prev.b.grads.tok[2][0],
    m:next.m.tok[2][0]/(1-.9**step),rms:Math.sqrt(next.v.tok[2][0]/(1-.999**step))}
}
// 章节实验和总览都调用模型里的同一次注意力计算。对照只改中间结果，不修改权重。
export function probeKV(mode) {
  const k=base.k.slice(),v=base.v.slice()
  if (mode===1) k[1]=k[3]
  if (mode===2) v[1]=v[1].map(()=>0)
  let result=attention(base.q,k,v)
  if (mode===3) {
    const masked=base.masked.map((row,i)=>row.map((s,j)=>i===3 && j===1?-Infinity:s))
    result=mixValues(masked,v)
  }
  const tail=finishBlock(w,base.x,result.ctx)
  return {k,v,...result,...readout(w,tail.block)}
}

// 只比较第三道题的未来位置。0 分在取指数后依然有权重。
export function probeMask(mode) {
  const masked=base.masked.map(row=>row.slice())
  masked[2][3]=[-Infinity,0,base.scores[2][3]][mode]
  return mixValues(masked,base.v)
}
function f(action,title,why,visual,result,proof,options) {
  return frame(action,title,why,visual.words,result,proof,{...options,world:visual})
}

// 手动改变一个份额，其他位置保持原来的比例。下一步的实验独立从原模型出发。
export function moveShare(run,tick) {
  const row=run.attn[3], leader=maxIndex(row)
  if(tick==null || tick===Math.round(1000*row[leader])) return run
  const p=tick/1000
  const shares=row.map((a,j)=>j===leader?p:a*(1-p)/(1-row[leader]))
  const attn=[...run.attn.slice(0,3),shares]
  return {...run,attn,ctx:mixAttention(attn,run.v)}
}

// 首次启动与末尾的验收都用同一份贪心解码。20 次更新只用于最后一幕。
const untrained='h'+greedySteps(w).map(r=>r.next).join('')
const wake=[{value:0,label:'待机'},{value:85,label:'启动并试读'},{value:169,label:'打开计算核心'}]
function startup(pass) {
  const progress=Math.max(0,Math.round((pass-210)/.79))
  const opening=intro(progress)
  const stops=[...wake,...opening.dial.stops.map(item=>({...item,value:210+Math.round(.79*item.value)}))]
  const index=pass<210?wake.findLastIndex(item=>item.value<=pass):3+opening.index
  const dial={...opening.dial,key:'pass',value:pass,stops,index,text:stops[index].label,label:'从开机到预测'}
  if(index>=3) return f('追踪最后一格',opening.question,opening.look,spatial.overview(null,'hell',progress/1000,opening),
    opening.result,'这里的单头 Transformer 在浏览器里训练，只用 hello。训练后再给它一个 h，检查能否记住原词。',{note:opening.note,dial})
  const live=index>0
  return f('第一次开机',['只给它一个 h，能写出 hello 吗？','第一次试读，写成了 '+untrained,'为什么第二个字母就错了？'][index],
    ['桌上是你的新助手。先保存初始参数，用同一道题比较训练前和训练后。','它每次选概率最高的字母，把刚写出的字母接在输入后，再猜下一格。','先把正确前缀 hell 送进模型。沿着第 4 格走一遍，看看下一个字母怎样产生。'][index],
    bench({live,wave:index===1,open:index===2,legend:'语言测试  /  01',rows:[['输入','h'],['目标','hello'],['输出',live?untrained:'—']],
      output:['等待开机','第 2 格出错','检查参数'][index],caption:['初始权重已就位 · 训练 0 次','h  →  '+untrained.split('').join('  '),'从整台助手进入一层模型'][index]}),
    live?'目标是 e，模型却先写了 '+untrained[1]+'。后面的字母都在用这个错误的前缀。':'先让它试一次。最后再给它同一个 h，检查四次续写。',
    '这是一个小型字符语言模型，手动推进时读取相应训练快照。每步执行嵌入、因果注意力、前馈网络和词表投影。输出使用 argmax，没有随机抽签。',
    {dial,note:note(live?'把第一次输出留作对照':'一台还没学过 hello 的助手',
      live?'每次把新字母送回模型。第一次猜错之后，模型读到的上下文也变了。':'要判断训练有没有起作用，先固定输入和选字规则，记下没有训练时的结果。',
      '首轮测试',[['提供的字母','h'],['需要续写','4 格'],['模型输出',live?untrained:'待启动']],
      '这里只检查模型能否记住一个单词。理解指令和调用设备还需要后面的训练与工具。')})
}

export default function basic({pass=0,training=0,source=0,role=0,key=0,mask=0,probe=0,share,component=0,row=component,span=0,shift=0,reverse=0,change=0}={}) {
  const count=[20,5,1][training], snapshot=round(count)
  const answers=greedySteps(snapshot.w)
  const i=[3,1,0,2][source]
  const which='qkv'[role], heading=which.toUpperCase(), col=w['w'+which].map(row=>row[0])
  const j=[1,0,2,3][key], pair=spatial.matchInfo(j)
  const experiment=probeKV(probe),masked=probeMask(mask)
  const dim=component, width=4-span
  const run=windowRun(width), mix=run.attn[3], leader=maxIndex(mix)
  const result=moveShare(run,share),amount=result.attn[3][leader]
  const best=maxIndex(experiment.probs[3])
  const nextId=maxIndex(run.probs[3]), pick=vocab[nextId]
  const back=backtrack(reverse,notes.merge)
  const check=probeScore([0,.5,-.5][shift])
  const update=adamStep(change===2?4:1),delta=pairUpdate(update.step)
  const word='h'+answers.map(r=>r.next).join('')
  return [
    [startup(pass),
     f('拆成四道题','同一个单词，怎么出四道题？','每行是一道题。第一行只开一格，最后一行全开。浅色空格是还不能看的字母。',spatial.targets(),
      '前面三个答案是 e、l、l。跟住最后一行，看它怎样猜 o。','每个字母对应一个编号。输入为 h e l l，标签为 e l l o，两者错开一格。遮住未来的位置，四道题就可以一起算。',{note:notes.labels,step:2})],
    [f('查同一行表','两个 l 为什么重合了？','先看它们共同的字母编号。每个数对应空间里的一个方向，三个数合起来画成一支箭头。',spatial.positions(false),
      '两个 l 都查第 2 号，取到完全相同的三个数。光看字母，还分不出先后。','本例的字母表存着六个三维向量。两个 l 会读同一个可训练的词嵌入。旋转画面也分不开它们，因为起点和终点完全相同。',{
      step:1,note:note('两次读同一个向量','每个字母编号都对应一行参数。模型把这一行当作字母的表示，叫词嵌入。','只按字母编号查表',
        [2,3].map(t=>[ids[t],vector(w.tok[2])]),'这里每行恰好有三个数，所以能用三维箭头如实表示。两个 l 的位置不同，下一步把这条信息加进去。')}),
     f('加上位置','怎样把两个 l 分开？','蓝色箭头是同一个 l。从它的尖端出发，分别加上第 3 和第 4 格的位置向量，两个终点分开了。',spatial.positions(true),
      '相同的字母加上不同的位置向量，现在指向了不同方向。接下来只跟着橙色的 l₄。','查到的 l 都是 ['+vector(w.tok[2])+']。加上各自的位置后，第 3 格变为 ['+vector(base.x[2])+']，第 4 格变为 ['+vector(base.x[3])+']。',{note:notes.position,step:1.1}),
     f('统一尺度','进入注意力层前，先把长度调到相近','把 l₄ 的三个数除以同一个正数。橙色是原长度，蓝色是这次调整后的长度。',spatial.norm(),
      '三项一起缩放，方向保持不变。接下来，这一行数据要同时做三件事。','RMSNorm 先对三个输入求平方均值，加上 0.00001 后开平方。每项除以这个尺度，再乘上各自的可学习增益。此时三个增益都等于 1，训练后方向也可能改变。',{
      step:2.1,note:note('用一把尺子量三个数','每个位置都单独求自己的尺度。把这一行的三个数平方、平均、再开方，得到均方根。','最后一个 l 的 RMSNorm',
        [['输入',vector(base.x[3])],['共同除数',fmt(base.first.rms[3])],['输出',vector(base.first.out[3])]],
        '实际计算在开方前加一个小量来避免除零。这里三个增益都是 1，原输入还会留下来，等稍后加回。')})],
    [f('拆开注意力层',ids[i]+' 这行输入怎样变成三份？','看左边的分叉。沿亮线走，蓝色发出查询，紫色用来匹配，绿色带着要传给别人的内容。',spatial.split(i),
      ['最后一个 l 会拿自己的 Q 和四个位置的 K 比，自己的 K 也在其中。','读 e 时，先用它的 K 打分，再按分到的比例拿走它的 V。','换到 h，三张权重表仍在原位。变的是输入和算出的三份结果。','两个 l 用同样的三张表。加上的位置不同，算出的 Q、K、V 也不同。'][source],
      '同一份归一化输入 X 分别乘以 WQ、WK、WV。三张表各有 3 × 3 个可训练参数，四个位置共享这三张表。这里展示训练前的初始权重。',{
      resume:'用 '+ids[i]+' 计算',choice:{...choose('source','查看哪一个字母','l₄','e₂','h₁','l₃'),actions:['看最后的 l','看 e 的三路','换到 h','对比两个 l']},step:3,
      trace:[['投影','输入','第一列','第一项'],...['q','k','v'].map(m=>[m.toUpperCase(),vector(base.first.out[i]),vector(w['w'+m].map(row=>row[0])),fmt(base[m][i][0])])],
      note:note('三张表各有分工','想象 l₄ 读 e₂。先用 Q₄ 和 K₂ 判断要读多少，再从 V₂ 取内容。选一个字母，看看它能同时扮演哪三种角色。',ids[i]+' 的三份结果',
        [['查询 Q',vector(base.q[i])],['键 K',vector(base.k[i])],['值 V',vector(base.v[i])]],
        '只改 Q₄，直接改变第 4 行匹配分。改 K₂，能看见 e₂ 的行都可能受影响。改共享权重 WK，四个位置的键都会重算。')}),
     f('算出第一项',heading+' 的第一个数是怎样算出来的？','每列接出一个数。看亮起的第一列，三个输入分别乘权重，正积朝上，负积朝下。',spatial.multiply(i,role),
      ids[i]+' 的 '+heading+' 第一项是 '+fmt(base[which][i][0])+'。'+['把它和另两项放在一起，就是这个位置发出的查询。','输入没变，换成键的权重表，结果就能用来和查询打分。','这三个数才是按比例取回的内容。接下来先算比例。'][role],
      '写成行向量，'+heading+' = X × W'+heading+'。输入和权重第一列做点积，得到输出第一项。每个字母都使用同一张表。画面保留三位小数，计算使用完整精度。',{
      choice:{...choose('role','查看哪张权重表','查询 Q','键 K','值 V'),actions:['算查询 Q','算键 K','算值 V']},step:[3.1,3.2,3.3][role],
      trace:[['输入','第一列','乘积'],...col.map((v,t)=>[fmt(base.first.out[i][t],4),fmt(v,4),fmt(v*base.first.out[i][t],4)])],
      note:note('一列算出一个数','矩阵的每一列都指定了三个输入各占多少。负权重还会改变对应输入对结果的作用方向。',ids[i]+' 乘 W'+heading+' 的第一列',
        [['输入',vector(base.first.out[i])],['权重',vector(col)],['点积',fmt(base[which][i][0])]],
        '三列给出三个数。四个位置各算一行，整张 '+heading+' 就有 4 行 3 列。接下来比较最后一个 l 的查询与每个位置的键。')}),
     f('比较方向','最后一个 l 和 '+ids[j]+' 有多匹配？','固定蓝色的查询，换紫色的键。沿蓝箭头量出紫箭头的投影，反方向记为负。',spatial.match(j),
      '投影 '+fmt(pair.projection)+' 乘查询长度 '+fmt(pair.qLength)+'，再除以 √3，得到 '+fmt(base.scores[3][j])+'。'+(j===1?'这是四格里的最高分。':'比 e₂ 的 '+fmt(base.scores[3][1])+' 低。'),
      '点积等于查询长度 × 键在查询方向上的带符号投影，也等于两者长度之积乘夹角余弦。这里用真实三维向量，拖动时屏幕上的夹角会变，实际点积保持不变。分数还要除以键宽度的平方根 √3。',{
      step:4,choice:{...choose('key','和哪个位置的键比较','e₂','h₁','l₃','l₄'),actions:['和 e 比','和 h 比','和第 3 格比','和自己比']},
      trace:[['分量','查询 Q₄','键 K','乘积'],...pair.q.map((v,t)=>[t+1,fmt(v),fmt(pair.k[t]),fmt(v*pair.k[t])])],
      note:note('点积同时看方向和长度','把键沿查询方向量一下。朝着同一侧取正，反向取负。这个带符号的长度乘以查询的长度，就是点积。','Q₄ 与 '+ids[j]+' 的键',
        [['查询长度',fmt(pair.qLength)],['投影',fmt(pair.projection)],['两者相乘',fmt(pair.product)]],
        '再除以 √3 得到 '+fmt(base.scores[3][j])+'。分量越多，点积的波动往往越大。缩放可以避免后面分配份额时过早集中。')}),
     f('遮住后文','把未来的分数填成 0，就看不见了吗？','先看第 3 行。只读到 hel 时，模型要猜下一格，不能提前看到答案 l。留意最右边的空格。',spatial.causal(masked,mask),
      ['填 −∞ 后，取指数得到 0。这一格才真正退出分配。','0 分取指数得到 1，比其他三项都大。未来位置分走了 '+percent(masked.attn[2][3])+'。','不遮挡就会看到答案。这里即使是负分，仍然会拿到份额。'][mask],
      '四个查询和四个键得到一张 4 × 4 的分数表。只改变第三行的第四格。填 −∞ 让这一格的指数恰好为 0，分母也会随之减小。模型训练时所有行都要挡住未来。',{
      step:5,choice:{...choose('mask','怎样挡住未来','填 −∞','填 0','不遮挡'),actions:['挡住未来','试试填 0','去掉遮挡']},
      trace:[['第三行','原分数','选用分数','分到的份额'],...ids.map((name,k)=>[name,fmt(base.scores[2][k]),fmt(masked.masked[2][k]),percent(masked.attn[2][k])])],
      note:note('0 分也能分到一份','每行代表一次查询。现在只改第三行最右一格，观察它从其他三格拿走了多少份额。','l₃ 给未来位置 l₄ 的份额',
        [['原始打分',fmt(base.scores[2][3])],['改后分数',fmt(masked.masked[2][3])],['分到的份额',percent(masked.attn[2][3])]],
        '如果把分数写成 0，取指数就变成 1。这里其他三个分数都小于零，未来位置反而占得最多。下一步恢复正确遮罩，只看末行。')}),
     f('把分数变成正数','四个分数都小于零，怎么分？','回到最后一排。把刚算出的匹配分逐个取指数，柱子就都有了正的高度。找出最高的绿色柱。',spatial.shares(base,true),
      '最高的是字母 e。下一步用它的柱高除以四根柱子的高度之和，算出它占了多少。','这里的 e 是自然常数，约为 2.718。exp(0) 等于 1，exp(−∞) 才等于 0。实际计算会先减去最大分数再取指数，最终比例相同。',{
      step:4.1,note:note('用指数保留次序','分数有正有负，直接用来分配比例会出问题。取指数后，所有能看到的位置都有正的权重。','从 e₂ 开始算',
        [['原分数',fmt(base.scores[3][1])],['取指数',fmt(Math.exp(base.scores[3][1]))],['四项之和',fmt(base.scores[3].reduce((a,v)=>a+Math.exp(v),0))]],
        '这里还没有归一化。接下来除以总和，每个位置才得到自己所占的比例。')}),
     f('让最后的 l 提问','少看几个字母，谁的份额会变大？','每行的柱高合计为 1。亮起的最后一行能看 '+width+' 格。遮掉一格，看剩下的柱子怎样分。',spatial.shares(run),
      ids[leader]+' 拿到 '+percent(mix[leader])+'。'+(span?'被挡住的位置不参与分配，剩下的位置重新分完 100%。':'这就是开场的比例。挡住 h 后，分数不变，份额会怎样？'),
      '先把 Q₄ 与每个 K 点积，除以 √3。窗口外的分数设为 −∞，取指数后就是 0。对可见项做 softmax，分母只对它们的指数求和。',{
        resume:'按 '+width+' 格取值',choice:{...choose('span','窗口包含当前位置','全部 4 格','最近 3 格','最近 2 格'),actions:['看全部','挡住 h','只留两个 l']},step:6,
        trace:[['位置','键 K','原始分','遮罩后','份额'],...ids.map((s,j)=>[s,vector(run.k[j]),fmt(run.scores[3][j]),fmt(run.masked[3][j]),percent(mix[j])])],
        note:note('同一个分数，份额会变','只改变能看的范围，查询 Q 和标记 K 都不变。先把可见位置的分数取指数，再除以这一组的总和。','用 '+ids[leader]+' 算一次 softmax',
          [['匹配分',fmt(run.scores[3][leader])],['取指数',fmt(Math.exp(run.scores[3][leader]))],['可见项的总和',fmt(run.masked[3].reduce((z,s)=>z+Math.exp(s),0))],['分到的份额',percent(mix[leader])]],
          '分母变小，留下的每一项都会分到更多。接下来用这组新份额重算，一直看到最后的预测。')}),
     f('按份额取回内容',ids[leader]+' 分到 '+percent(mix[leader])+'，它带回多少？','每个字母有三项内容。切换列，看四个加权后的数。高于平面就加，低于平面就减。',spatial.weighted(run,dim),
      '这一列相加得到 '+fmt(run.ctx[3][dim])+'。'+ids[leader]+' 分到的比例最大，贡献的正负取决于它在这一列提供的数。',
      '所有分量使用同一行注意力权重，逐项混合 V。计算使用完整精度，画面中的近似数相加可能有舍入差。',{
      step:7.1,resume:'合成三列',choice:choose('component','追踪内容 V 的哪一列','第 1 列','第 2 列','第 3 列'),
      trace:[['来自','份额','V','加权后'],...ids.map((s,j)=>[s,percent(mix[j]),vector(run.v[j]),vector(run.v[j].map(v=>v*mix[j]))])],
      note:note('把份额乘在内容上','匹配分决定取多少，V 决定拿到什么。这个数有正有负，所以不同位置的贡献也会相互抵消。','追踪 '+ids[leader]+' 的第 '+(dim+1)+' 个数',
        [['取出',fmt(run.v[leader][dim])],['乘 '+percent(mix[leader]),fmt(mix[leader]*run.v[leader][dim])],['四行相加',fmt(run.ctx[3][dim])]],
        '这样重复三次，得到 ['+vector(run.ctx[3])+']。注意力最大的字母，未必在每一列里都贡献最多。')}),
     f('移动合成点','能把合成点拖出边界吗？','每个顶点是一份 V。拖动滑杆，把更多份额分给 '+ids[leader]+'，观察深蓝色合成点。',spatial.sumView(result,run),
      amount===1?'所有份额给同一处，合成点恰好落在它的 V 上。':amount===0?'这一项退出混合，合成点落到其余位置围出的边界上。':'每份权重都非负，合起来是 1。合成点只能在可见顶点围出的范围里移动。',
      '这叫凸组合。滑杆直接调整一个位置的份额，其他位置保持原有比例。合成点沿着这个顶点与其余各点加权平均值之间的线段移动。0 和 100% 是手动设置的边界。后面的输出投影和残差可以越过这个范围。',{
      step:7,dial:{key:'share',label:ids[leader]+' 的份额',value:Math.round(amount*1000),text:percent(amount),
        index:amount===0?1:amount===1?2:0,
        stops:[{value:Math.round(mix[leader]*1000),label:'原份额'},{value:0,label:'降到 0%'},{value:1000,label:'拉到 100%'}]},
      trace:[['字母','份额','加权后的三个数'],...ids.map((s,t)=>[s,percent(result.attn[3][t]),vector(result.v[t].map(v=>v*result.attn[3][t]))])],
      note:note('混合有边界','每一项都乘上同一份权重。把加权后的彩色箭头首尾相接，终点就是所有 V 的加权平均。','当前手动分配的份额',
        ids.map((id,t)=>[id,percent(result.attn[3][t])]),
        '把可见窗口缩到两个位置，合成点只能沿线段移动。三个点围出三角形，四个不共面的点围出四面体。这个限制只适用于这一头混合 V 的结果。')}),
     f('只改一个条件',['清空 e 的内容，等于看不到它吗？','只换键，取回的数会变吗？','把 e 的内容清空，谁会多分一点？','e 的贡献都是 0，预测怎么变了？'][probe],['恢复四格输入。绿色的 e 占 '+percent(base.attn[3][1])+'。先看清深蓝色的合成点在哪里，再比较它怎么移动。','把 e 的键换成最后一个 l 的键。对比右边两条色带，看看绿色段缩短了多少。','恢复原来的键，把 e 的三个数都清零。对比右边两条色带，再看左边的合成点。','对比清空和遮住两次实验。蓝色是 h，绿色是 e。找一找，蓝色在哪一行更宽？'][probe],spatial.contrast(experiment,probe,probe===3?probeKV(2):base),
      ['接下来每次只改一个条件。先换匹配用的 K，再清空提供内容的 V，最后挡住整个位置。','两个键完全相同，所以 e₂ 和 l₄ 现在各占 '+percent(experiment.attn[3][1])+'。','e₂ 移到原点，仍占 '+percent(experiment.attn[3][1])+'。其他三份没有变大。','清空内容保留份额，遮住位置会重新分配。三份内容都被放大，这次首选从 s 变成了 '+vocab[best]+'。'][probe],
      '固定查询 Q₄。换键把 K₂ 换成 K₄，清空值把 V₂ 置零，遮住则在第 4 行把 e₂ 的分数设为 −∞。每次从同一个四格样本开始，经输出投影、两条残差、前馈层和输出表重新算概率，模型权重保持不变。',{
      choice:{...choose('probe','独立对照','原样','只换 K','只清空 V','遮住 e₂'),actions:['回到原样','换掉 e 的键','清空 e 的内容','让 e 不参与']},step:probe===1?4:probe===3?5:7,
      trace:[['位置','原份额','现在','V 第一项','贡献'],...ids.map((s,t)=>[s,percent(base.attn[3][t]),percent(experiment.attn[3][t]),fmt(experiment.v[t][0]),fmt(experiment.v[t][0]*experiment.attn[3][t])])],
      note:note('空内容也会占份额','换键会让其他位置也重新分配份额。清空值只把一个顶点移到原点。遮住它，另外三个才会重新分完 100%。',['原始输入','把 K₂ 换成 K₄','把 V₂ 变为零向量','只挡住 l₄ 对 e₂ 的读取'][probe],
        [['e₂ 的份额',percent(experiment.attn[3][1])],['合计第一项',fmt(experiment.ctx[3][0])],['首选 '+vocab[best],percent(experiment.probs[3][best])]],
        '清空 V₂ 后的混合向量，恰好是遮住 e₂ 后的向量乘 '+percent(1-base.attn[3][1])+'。长度变了，加回原输入后连方向都可能改变。下一步恢复 '+width+' 格窗口。')}),
     f('接回原来的 l','读完其他字母，原来的 l 还在吗？','恢复 '+width+' 格窗口。上路保留原输入，下路用输出表重新组合三个数。跟着第 '+(dim+1)+' 个数看。',spatial.residual(run,dim),
      '这一步叫残差连接。就算下路的修正是 0，上路依然能把原来的 l 送到下一层。',
      '下路使用全部三个混合结果与 Wₒ 的第 '+(dim+1)+' 列做点积。三个分量都有机会影响每一个输出。',{
      step:8,trace:[['输入项','混合结果','Wₒ 这一列','乘积'],...run.ctx[3].map((v,k)=>[k+1,fmt(v),fmt(w.wo[k][dim]),fmt(v*w.wo[k][dim])])],note:note('给原输入留一条路','把混合的三个数一起送入输出矩阵 Wₒ。结果和原输入一样宽，正好可以直接相加。','新表示的第 '+(dim+1)+' 个数',
      [['原输入',fmt(run.x[3][dim])],['投影后',fmt(run.projected[3][dim])],['相加',fmt(run.h[3][dim])]],
      '这条直达的路叫残差连接。下一步只在这个位置加工，暂时不用再读别的字母。')}),
     f('打开前馈层','三个数先变成六个，为什么又变回三个？','在最前一行，紫色单元保留正数，灰色单元归零。转到侧面，看看有哪条线跨到了别的行。',spatial.feed(run,row),
      '前馈层只加工本行。六个单元提供更多组合，压回三个数，才能与原来三个数逐项相加。',
      '先归一化，乘第一张前馈矩阵加偏置。ReLU 把负数归零。第二张矩阵和偏置把结果压回原来的宽度。最后按列加回原表示。',{
      step:9.3,choice:{...choose('row','跟踪相加的位置','第 1 列','第 2 列','第 3 列'),initial:component},
      trace:[['阶段','结果'],['展开',vector(run.up[3])],['ReLU',vector(run.active[3])],['压回',vector(run.down[3])],['加回',vector(run.block[3])]],
      note:note('第二次保留原信息','左右两边每一行相加。中间六个数由三个输入共同计算，每个压回的数都能用到保留下来的信号。','看第 '+(row+1)+' 个数的变化',
        [['加工前',fmt(run.h[3][row])],['加工量',fmt(run.down[3][row])],['加回',fmt(run.block[3][row])]],'输出重新变成三个数。可以再接一层，也可以乘输出表，得到六个候选字母的分数。') }),
     f('揭开第一次预测','我在等 o，它却猜了 '+pick,'回到整层。最后一个位置读了 '+width+' 格，再给六个字母打分。对比首选和正确答案 o。',spatial.overview(run),
      '给 o 的概率只有 '+percent(run.probs[3][3])+'。取负对数，这道题的损失是 '+fmt(-Math.log(run.probs[3][3]))+'。给正确答案的概率越高，损失就越小。',
      '将块输出做 RMSNorm，和输出表的每一列做点积，得到六个分数。softmax 把分数转为概率。本次四题平均损失为 '+fmt(lossOf(run))+'。',{
        step:10.2,trace:[['字母','打分','概率'],...vocab.map((s,j)=>[s,fmt(run.logits[3][j]),percent(run.probs[3][j])])],
        note:note('选得最多和答对是两件事','最后的位置向六个候选分别打分。损失只看模型给原文 o 留了多大机会。','当前窗口为 '+width+' 格',
          [['首选 '+pick,percent(run.probs[3][nextId])],['目标 o',percent(run.probs[3][3])],['末题损失',fmt(-Math.log(run.probs[3][3]))]],
          '交叉熵取正确答案概率的负对数。窗口只用来做对照。接下来恢复全部四格，沿原训练样本反推。')})],
    [f('倒着找原因','把 o 的分数抬高一点，会怎样？','高度是四题平均损失。蓝线调 o，紫线调 s。沿蓝线移动金色点，看看往哪边走是下坡。',scoreView(check),
      ['梯度是 '+fmt(check.grad,4)+'。在这里把 o 的分数提高 0.01，预计平均损失会下降约 '+fmt(-check.grad*.01,5)+'。','只提高 o 的分数，猜 o 的概率升到 '+percent(check.p)+'。四题中只动了一题，平均损失也下降了。','反过来，猜 o 的概率降到了 '+percent(check.p)+'。下一步回到原分数，从梯度 '+fmt(first.b.ds[3][3],4)+' 开始往回找。'][shift],
      '最后一题的损失是 −ln P(o)。对它的目标分数求导得 P(o) − 1。四题平均后再除以 4。方向和大小都随当前分数变化。',{
      note:note('从损失反推该改哪里','分数动一点，损失往哪边走、变多快，可以用梯度描述。其余三题没有变，所以末题只占总变化的四分之一。','只动末题的 o',
        [['末题损失',fmt(-Math.log(check.p))],['末题的梯度',fmt(check.p-1,4)],['平均后的梯度',fmt(check.grad,4)]],
        '对 o 的分数，梯度是 (P(o) − 1) ÷ 4。越接近答对，梯度越接近零。继续沿各条路径反向传递，就能算出每个参数的梯度。'),
      choice:choose('shift','暂时调整 o 的得分','原分数','提高 0.5','降低 0.5'),step:1.1}),
     f('沿原路传回',back.title,back.why,back.world,back.result,back.proof,{
       note:back.note,step:back.step,...(back.trace?{trace:back.trace}:{}),
       choice:{...choose('reverse','反向传播走到哪一层','输出表','归一化','前馈层','注意力','两个 l'),actions:['回到输出表','穿过归一化','穿过前馈层','穿过注意力层','合并两个 l']}
     })],
    [f('改一次参数','梯度掉头，Adam 会立刻转向吗？','只让 l 的前两个数在曲面上移动。蓝色朝当前最陡的下坡。'+(change===1?'先看起点和蓝线。':'看橙色的实际步子和蓝色差多少。'),adamView(update,change===1,delta),
      change===2?'第一项的梯度是 '+fmt(update.gradient,4)+'，历史均值仍是 '+fmt(update.m,4)+'。单改两项会变差，一起改 138 项却进步了。':change===1?'拿到梯度 '+fmt(update.gradient,4)+' 后，先朝反方向找下坡。Adam 还会按过去的梯度调整每一项的步长。':'第一步的历史均值和均方根相等，第一项从 '+fmt(update.start,4)+' 变成 '+fmt(update.end,4)+'。两项分别调整，方向就可能偏离蓝线。',
      'Adam 按 0.9 和 0.999 分别累积梯度与梯度平方，再除以 1 − βᵗ 做偏差校正。方向取校正均值，尺度取校正二阶矩的平方根。位移 = −'+rate+' × 方向 ÷ (尺度 + 10⁻⁸)。',{
      trace:[['首项梯度','校正后均值','均方根','实际位移'],[fmt(update.gradient,5),fmt(update.m,5),fmt(update.rms,5),fmt(update.end-update.start,5)]],
      note:note('眼前的斜坡和过去的梯度','高度是四题平均损失。只更新两个参数，另外 136 个固定。改全部这一项单独重算，结果不在这张曲面上。','第 '+update.step+' 步，l 的第一项',
        [['方向 ÷ 尺度',fmt(update.m/update.rms,4)],['乘 −'+rate,fmt(update.end-update.start,4)],['参数',fmt(update.start,4)+' → '+fmt(update.end,4)]],
        '当前梯度为 '+fmt(update.gradient,4)+'，平滑后为 '+fmt(update.m,4)+'。第 4 次，两者已经异号，历史仍在影响方向。'),
      choice:{...choose('change','同一参数的更新','第 1 次','更新前','第 4 次'),order:[1,0,2],actions:['走第 1 步','看更新前','看第 4 次']},step:1.2}),
     f('重做原题','改了一次，o 的概率反而降了','回到第一次更新。每一对柱子是一道题，越低越好。对比后排的原高度和前排的新高度。',questionLoss(),
      '四题共用参数。平均损失下降，最后一题猜对的概率却从 '+percent(first.f.probs[3][3])+' 掉到了 '+percent(round(1).f.probs[3][3])+'。','四题平均损失从 '+fmt(first.loss)+' 降到 '+fmt(round(1).loss)+'。只看正确的 o，概率从 '+percent(first.f.probs[3][3])+' 降到 '+percent(round(1).f.probs[3][3])+'。',{note:notes.average,step:2})],
    [f('挑选练习次数','练过几次后，敢只给它一个 h 吗？','从近到远是 21 个时刻。每排六个候选字母，绿色是 o。选一次练习，看看它能否从 h 写完整个词。',checkpoints(count),
      ['练到 20 次，o 已经排第一。现在撤掉正确前文，只给一个 h，看它能不能自己写完。','练了 5 次，猜 o 的概率已经上升。可一旦前面写错了，它还能读到 hell 吗？','只练 1 次，模型反而更少猜 o。继续练，沿绿色这排看它能否超过别的字母。'][training],'每个时刻都保留当时的权重和 Adam 状态。下面四次只做前向计算，每次把概率最高的字母写回输入，不再更新参数。',{note:checkpoint(count,snapshot),step:3,preset:count,resume:'用第 '+count+' 次续写',choice:{...choose('training','用哪一次的模型','20 次','5 次','1 次'),order:[2,1,0],actions:['练到 20 次','练到 5 次','练 1 次']}}),
     ...answers.map((answer,i)=>{
       const {prefix,probs,best,next}=answer
       return f(i?'再写一个字母':'只给它 h','读到 '+prefix+'，它接了 '+next,
       '第 '+count+' 次练习后的同一层。输入有几个字母就开几行，用最后一行选出下一个字母。',spatial.overview(forward(snapshot.w,prefix),prefix),
       i===3?(word==='hello'?'它自己写完了 hello。要让它看懂书与台灯的位置，输入还得换个办法。':'它写出了 '+word+'。最早的偏差也会留在输入里。回到选择次数那一步，试试 20 次。'):
       '接下来只把 '+prefix+next+' 交给它。前面选错了，这里也不会偷偷改回来。',
       '此时 P('+next+' | '+prefix+') = '+percent(probs[best])+'。每个字母都要重新计算。这里采用贪心生成，只检查记忆单个训练样本的效果。',{note:generation(answer,i),
       closeups:i===3?[detail('回到工作台','同样只给一个 h，哪里变了？','输入和选字规则保持不变。把训练前的输出与刚才四次续写拼成的词对照。',
         bench({wave:word==='hello',legend:'语言测试  /  01',rows:[['训练前',untrained],['练习',count+' 次'],['训练后',word]],caption:'模型只练过一个词，接下来要读取图像',output:word==='hello'?'通过试读':'仍有错字'}),
         word==='hello'?'模型记住了这个词。接下来让它分清桌上哪盏灯离书更近。':'这一次仍有错误。可以返回上一步，查看模型何时选错了字母。',
         '整个续写只提供一个 h。每次取最大概率字母拼回前缀。记住这个样本无法证明模型会处理新任务。',
         ['固定输入，比较两份权重','给模型的提示始终只有一个字母。后面的四个位置全部依赖它自己的输出。','逐次取最大概率',[['训练前',untrained],['练习 '+count+' 次后',word]]])]:undefined,
       step:count===20?5+i/10:3,preset:count===20?undefined:count})
     })]
  ]
}
