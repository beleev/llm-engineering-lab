import * as spatial from '../basic/spatial-views.js'
import { frame, choose, note } from './frames.js'
import { first,round,percent,fmt,maxIndex } from '../basic/figures.js'
import { greedySteps } from '../basic/training.js'
import { vocab,softmax,attention,blockForward,readout,lossOf,rate } from '../basic/model.js'
import { notes, checkpoint, generation } from '../basic/notes.js'
import { ink,gray,blue,sea,amber,violet,white,ceramic,part,tap,
  key,deck,robot,dial,cable,shadow,slab,dot,path,ln,label,many } from './art.js'

const {w,f:base,b}=first
const vector=a=>a.map(x=>fmt(x)).join('，')
const ids=['h₁','e₂','l₃','l₄'], colors=[blue,sea,violet,amber]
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
  return {k,v,...attention(base.q,k,v)}
}
function f(action,title,why,visual,result,proof,options) {
  if (typeof visual==='string') return frame(action,title,why,visual,result,proof,options)
  return frame(action,title,why,visual.words,result,proof,{...options,world:visual})
}

function predict(prefix,probs,next) {
  const best=maxIndex(probs),scale=103/Math.max(...probs)
  return deck()+robot(81,157,.65)+
    many([...(prefix+next)],(s,i)=>part('input'+i,key(217+i*72,37,s,61,54,i===prefix.length?sea:blue,white,29)))+
    many(probs,(p,i)=>{
      const x=177+i*81,h=p*scale*.84, c=i===best?sea:gray
      return shadow(x,198,38,8)+part('vote'+i,slab(x-24,193-h,48,h,c,6,4),true)+
        label(x,171-h,percent(p),c,79,19)+label(x,218,vocab[i],c,56,25)
    })
}
function backward(shift,check) {
  return deck()+label(112,34,'o 的分数',blue,191,22)+label(333,34,'选 o 的概率',sea,190,22)+
    label(544,34,'四题平均损失',amber,199,22)+
    tap((shift+1)%3,dial(112,125,56,check.delta*148)+label(112,211,fmt(check.score),ink,144,24))+
    cable(177,122,246,122)+key(332,122,percent(check.p),155,74,sea,white,28)+cable(415,122,460,122,sea)+
    key(545,122,fmt(check.loss,4),149,74,amber,white,25)+
    cable(544,188,195,188,amber)+label(375,217,'当前位置的梯度　'+fmt(check.grad,4),amber,351,21)
}
function merge() {
  return deck()+part('knob',dial(121,138,57,0,violet))+
    label(122,34,'共用一个参数',violet,216,21)+label(122,222,fmt(b.grads.tok[2][0],4),ink,137,23)+
    dot(260,138,25,ink)+label(260,138,'+',white,39,29)+cable(230,138,185,138,violet)+
    many([2,3],(i,j)=>{
      const y=80+j*104
      return key(580,y,ids[i],60,43,colors[i],white,25)+cable(546,y,486,y,colors[i])+
        key(412,y,fmt(b.dx[i][0],4),132,50,colors[i],white)+cable(338,y,285,123+j*30,colors[i],4)
    })
}
function adam(change,a) {
  const after=change!==1
  const value=after?a.end:a.start
  return deck()+tap(after?1:0,part('knob',dial(119,132,56,(value-w.tok[2][0])*730,violet)))+
    label(119,37,'l 的第一个参数',violet,220,20)+label(119,217,fmt(value,4),ink,169,24)+
    slab(235,11,393,210,ceramic,19)+label(429,40,'Adam　·　第 '+a.step+' 次更新',ink,353,21)+
    many([['当前梯度',a.gradient],['平滑后的方向',a.m],['平滑后的尺度',a.rms]],([name,v],i)=>
      label(339,79+i*36,name,gray,166,19)+label(522,79+i*36,fmt(v,4),i?blue:violet,156,22))+
    ln(252,175,611,175,'#a6bce0')+label(432,197,after?'实际位移　'+fmt(a.end-a.start,4):'等待第一次更新',sea,349,20)+
    cable(227,132,183,132,violet,4,after)
}
function average() {
  return deck()+robot(96,157,.8,true)+many(['四题平均损失','末题选 o 的概率'],(s,i)=>{
    const x=286+222*i,c=i?amber:sea
    return slab(x-102,20,204,192,ceramic,19)+label(x,51,s,ink,188,21)+
      many([first,round(1)],(o,j)=>{
        const v=i?o.f.probs[3][3]:o.loss, h=i?v*420:v*34, u=x-44+j*88
        return slab(u-30,163-h,60,h,j?c:'#a7bbd8',5,4)+label(u,143-h,i?percent(v):fmt(v),j?c:gray,83,19)+
          label(u,189,j?'改后':'改前',j?c:gray,76,19)
      })
  })
}
function timeline(count) {
  return slab(12,8,636,265,ceramic,23)+
    many(['平均损失','末题选 o'],(s,i)=>{
      const c=i?sea:blue, y=115+104*i
      const value=j=>i?round(j).f.probs[3][3]:round(j).loss
      const height=j=>y-value(j)*(i?81:37)
      return label(94,y-53,s,c,150,21)+label(94,y-21,i?percent(value(count)):fmt(value(count)),ink,144,24)+
        ln(193,y,614,y,'#aebdd4',2)+path('M'+Array.from({length:21},(_,j)=>[193+j*21,height(j)].join(' ')).join('L'),c,4)+
        many([20,5,1],(j,k)=>tap(k,dot(193+j*21,height(j),18,'transparent')+
          dot(193+j*21,height(j),j===count?10:6,c,white,2)))
    })+many([1,5,20],j=>label(193+j*21,248,j+' 次',count===j?blue:gray,79,19))
}

export default function basic({training=0,source=0,role=0,key=0,probe=0,component=0,row=component,span=0,shift=0,change=0}={}) {
  const count=[20,5,1][training], snapshot=round(count)
  const answers=greedySteps(snapshot.w)
  const i=[3,1,0,2][source]
  const which='qkv'[role], heading=which.toUpperCase(), col=w['w'+which].map(row=>row[0])
  const j=[1,0,2,3][key], pair=spatial.matchInfo(j)
  const experiment=probeKV(probe)
  const dim=component, width=4-span
  const run=windowRun(width), mix=run.attn[3], leader=maxIndex(mix)
  const nextId=maxIndex(run.probs[3]), pick=vocab[nextId]
  const check=probeScore([0,.5,-.5][shift])
  const update=adamStep(change===2?4:1)
  const word='h'+answers.map(r=>r.next).join('')
  return [
    [f('藏起 o','只给一个 h，它能自己写完 hello 吗？','先给这台小模型四个字母。看它能不能接出最后的 o。',spatial.overview(),
      '模型只认识六个字母。用这一个单词，就能出四道练习题。','这是一层、单头的 Transformer，浏览器里有 138 个可训练参数。训练只用 hello，最后只检验能否记住这个词。',{note:notes.alphabet}),
     f('拆成四道题','同一个单词，怎么出四道题？','左边是它能看到的字母，右边是它应该猜中的答案。',spatial.targets(),
      '前面三个答案是 e、l、l。跟住最后一行，看它怎样猜 o。','每个字母对应一个编号。输入为 h e l l，标签为 e l l o，两者错开一格。遮住未来的位置，四道题就可以一起算。',{note:notes.labels,step:2})],
    [f('查同一行表','两个 l 为什么重合了？','先看它们共同的字母编号。每个数对应空间里的一个方向，三个数合起来画成一支箭头。',spatial.positions(false),
      '两个 l 都查第 2 号，取到完全相同的三个数。光看字母，还分不出先后。','本例的字母表存着六个三维向量。两个 l 会读同一个可训练的词嵌入。旋转画面也分不开它们，因为起点和终点完全相同。',{
      step:1,note:note('两次读同一个向量','每个字母编号都对应一行参数。模型把这一行当作字母的表示，叫词嵌入。','只按字母编号查表',
        [2,3].map(t=>[ids[t],vector(w.tok[2])]),'这里每行恰好有三个数，所以能用三维箭头如实表示。两个 l 的位置不同，下一步把这条信息加进去。')}),
     f('加上位置','怎样把两个 l 分开？','蓝色是原来的字母。沿浅色线分别加上位置，紫色落在第 3 格，橙色落在第 4 格。',spatial.positions(true),
      '相同的字母加上不同的位置向量，现在指向了不同方向。接下来只跟着橙色的 l₄。','查到的 l 都是 ['+vector(w.tok[2])+']。加上各自的位置后，第 3 格变为 ['+vector(base.x[2])+']，第 4 格变为 ['+vector(base.x[3])+']。',{note:notes.position,step:1.1}),
     f('统一尺度','进入注意力层前，先把长度调到相近','把 l₄ 的三个数除以同一个正数。橙色是原长度，蓝色是这次调整后的长度。',spatial.norm(),
      '三项一起缩放，方向保持不变。接下来，这一行数据要同时做三件事。','RMSNorm 先对三个输入求平方均值，加上 0.00001 后开平方。每项除以这个尺度，再乘上各自的可学习增益。此时三个增益都等于 1，训练后方向也可能改变。',{
      step:2.1,note:note('用一把尺子量三个数','每个位置都单独求自己的尺度。把这一行的三个数平方、平均、再开方，得到均方根。','最后一个 l 的 RMSNorm',
        [['输入',vector(base.x[3])],['共同除数',fmt(base.first.rms[3])],['输出',vector(base.first.out[3])]],
        '实际计算在开方前加一个小量来避免除零。这里三个增益都是 1，原输入还会留下来，等稍后加回。')})],
    [f('拆开注意力层','一个字母要同时做哪三件事？','沿着三条路看。蓝色说明想找什么，紫色让其他字母来匹配，绿色是能带走的内容。',spatial.split(i),
      '每个位置都走这三条路。切换字母，三张表保持不动，右边三组数会改变。',
      '同一份归一化输入 X 分别乘以 WQ、WK、WV。三张表各有 3 × 3 个可训练参数，四个位置共享这三张表。这里展示训练前的初始权重。',{
      choice:choose('source','查看哪一个字母','l₄','e₂','h₁','l₃'),step:3,
      trace:[['投影','输入','第一列','第一项'],...['q','k','v'].map(m=>[m.toUpperCase(),vector(base.first.out[i]),vector(w['w'+m].map(row=>row[0])),fmt(base[m][i][0])])],
      note:note('三张表各有分工','输入相同，乘的权重不同。每行都会得到查询 Q、键 K 和值 V。换一个字母再看，矩阵中橙色的是第一列。',ids[i]+' 的三份结果',
        [['查询 Q',vector(base.q[i])],['键 K',vector(base.k[i])],['值 V',vector(base.v[i])]],
        'WQ、WK、WV 是训练中调整的参数。Q、K、V 是模型这次读到输入后算出的结果。')}),
     f('算出第一项',heading+' 的第一个数是怎样算出来的？','从 W'+heading+' 抽出橙色的第一列。把 '+ids[i]+' 的三个输入分别与它相乘，最后把乘积相加。',spatial.multiply(i,role),
      '第一项是 '+fmt(base[which][i][0])+'。另外两列也这样算。切换 Q、K、V，看看哪一列数变了。',
      '写成行向量，'+heading+' = X × W'+heading+'。输入和权重第一列做点积，得到输出第一项。每个字母都使用同一张表。画面保留三位小数，计算使用完整精度。',{
      choice:choose('role','查看哪张权重表','查询 Q','键 K','值 V'),step:[3.1,3.2,3.3][role],
      trace:[['输入','第一列','乘积'],...col.map((v,t)=>[fmt(base.first.out[i][t],4),fmt(v,4),fmt(v*base.first.out[i][t],4)])],
      note:note('一列算出一个数','矩阵的每一列都指定了三个输入各占多少。负权重还会改变对应输入对结果的作用方向。',ids[i]+' 乘 W'+heading+' 的第一列',
        [['输入',vector(base.first.out[i])],['权重',vector(col)],['点积',fmt(base[which][i][0])]],
        '三列给出三个数。四个位置各算一行，整张 '+heading+' 就有 4 行 3 列。接下来比较最后一个 l 的查询与每个位置的键。')}),
     f('比较方向','最后一个 l 和 '+ids[j]+' 有多匹配？','蓝色是 l₄ 的查询，紫色是 '+ids[j]+' 的键。'+(j===1?'两者几乎垂直，投影很短。试试换成 l₄。':'沿虚线把键投到蓝色轴上，观察橙色线段。'),spatial.match(j),
      '两支箭头夹角约 '+fmt(pair.degrees,1)+'°。投影落在反方向，点积为负。切换另一个键比较分数。',
      '点积等于查询长度 × 键在查询方向上的带符号投影，也等于两者长度之积乘夹角余弦。这里用真实三维向量，拖动时屏幕上的夹角会变，实际点积保持不变。分数还要除以键宽度的平方根 √3。',{
      step:4,choice:choose('key','和哪个位置的键比较','e₂','h₁','l₃','l₄'),
      trace:[['分量','查询 Q₄','键 K','乘积'],...pair.q.map((v,t)=>[t+1,fmt(v),fmt(pair.k[t]),fmt(v*pair.k[t])])],
      note:note('点积同时看方向和长度','把键沿查询方向量一下。朝着同一侧取正，反向取负。这个带符号的长度乘以查询的长度，就是点积。','Q₄ 与 '+ids[j]+' 的键',
        [['查询长度',fmt(pair.qLength)],['投影',fmt(pair.projection)],['两者相乘',fmt(pair.product)]],
        '再除以 √3 得到 '+fmt(base.scores[3][j])+'。分量越多，点积的波动往往越大。缩放可以避免后面分配份额时过早集中。')}),
     f('遮住后文','四道题一起算，怎样防止提前看到答案？','横着读一行。前面的字母只看自己和左边，后面还没出现的位置打叉。',spatial.causal(),
      '最后一行能看到四个位置。接下来只看这四个分数，比较每个位置能分到多少。',
      'Q 是 4 × 3，K 转置后是 3 × 4。相乘再缩放，得到 4 × 4 的分数表。因果遮罩把后文设为负无穷，取指数后恰好为零。',{
      step:5,note:note('每行代表一次查询','每个查询都和四个键算分。预测第一个 l 后的字母时，如果能看到第二个 l，就提前拿到了答案。','把未来的位置遮住',
        [['第 1 行','只看 h'],['第 3 行','可看 h e l'],['第 4 行','可看 h e l l']],
        '遮罩用负无穷代替被挡住的分数。直接填 0 仍有可能分到份额，下一步看看原因。')}),
     f('把分数变成正数','四个分数都小于零，怎么分？','把每个分数变成 e 的相应次方。负数也会得到正数，原来的大小顺序保留。',spatial.shares(base,true),
      'e₂ 的匹配分离零最近，取指数后也最大。下一步把每项除以四项总和。','这里的 e 是自然常数，约为 2.718。exp(0) 等于 1，exp(−∞) 才等于 0。实际计算会先减去最大分数再取指数，最终比例相同。',{
      step:4.1,note:note('用指数保留次序','分数有正有负，直接用来分配比例会出问题。取指数后，所有能看到的位置都有正的权重。','从 e₂ 开始算',
        [['原分数',fmt(base.scores[3][1])],['取指数',fmt(Math.exp(base.scores[3][1]))],['四项之和',fmt(base.scores[3].reduce((a,v)=>a+Math.exp(v),0))]],
        '这里还没有归一化。接下来除以总和，每个位置才得到自己所占的比例。')}),
     f('让最后的 l 提问','少看几个字母，谁的份额会变大？','最后一个 l 只能看最近 '+width+' 格。换个范围，比较相同标记的匹配分和份额。',spatial.shares(run),
      ids[leader]+' 拿到 '+percent(mix[leader])+'。'+(span?'被挡住的位置不参与分配，剩下的位置重新分完 100%。':'试试挡住 h。e 的匹配分没变，份额却会变。'),
      '先把 Q₄ 与每个 K 点积，除以 √3。窗口外的分数设为 −∞，取指数后就是 0。对可见项做 softmax，分母只对它们的指数求和。',{
        choice:choose('span','窗口包含当前位置','全部 4 格','最近 3 格','最近 2 格'),step:6,
        trace:[['位置','键 K','原始分','遮罩后','份额'],...ids.map((s,j)=>[s,vector(run.k[j]),fmt(run.scores[3][j]),fmt(run.masked[3][j]),percent(mix[j])])],
        note:note('同一个分数，份额会变','只改变能看的范围，查询 Q 和标记 K 都不变。先把可见位置的分数取指数，再除以这一组的总和。','用 '+ids[leader]+' 算一次 softmax',
          [['匹配分',fmt(run.scores[3][leader])],['取指数',fmt(Math.exp(run.scores[3][leader]))],['可见项的总和',fmt(run.masked[3].reduce((z,s)=>z+Math.exp(s),0))],['分到的份额',percent(mix[leader])]],
          '分母变小，留下的每一项都会分到更多。接下来用这组新份额重算，一直看到最后的预测。')}),
     f('按份额取回内容',ids[leader]+' 分到 '+percent(mix[leader])+'，它带回多少？','沿着 '+ids[leader]+' 这一行看。把内容乘上对应的份额，再把四行相加。',spatial.weighted(run,dim),
      '第 '+(dim+1)+' 个数合计约为 '+fmt(run.ctx[3][dim])+'。换一列，四个位置的份额保持不变。',
      '所有分量使用同一行注意力权重，逐项混合 V。计算使用完整精度，画面中的近似数相加可能有舍入差。',{
      step:7.1,choice:choose('component','追踪内容 V 的哪一列','第 1 列','第 2 列','第 3 列'),
      trace:[['来自','份额','V','加权后'],...ids.map((s,j)=>[s,percent(mix[j]),vector(run.v[j]),vector(run.v[j].map(v=>v*mix[j]))])],
      note:note('把份额乘在内容上','匹配分决定取多少，V 决定拿到什么。这个数有正有负，所以不同位置的贡献也会相互抵消。','追踪 '+ids[leader]+' 的第 '+(dim+1)+' 个数',
        [['取出',fmt(run.v[leader][dim])],['乘 '+percent(mix[leader]),fmt(mix[leader]*run.v[leader][dim])],['四行相加',fmt(run.ctx[3][dim])]],
        '这样重复三次，得到 ['+vector(run.ctx[3])+']。注意力最大的字母，未必在每一列里都贡献最多。')}),
     f('把向量接起来','四份内容怎样合成一份？','每支彩色箭头都已乘上自己的份额。把后一支的起点移到前一支的终点，深蓝箭头从头连到尾。',spatial.sumView(run),
      '最后得到 ['+vector(run.ctx[3])+']。换个角度看，有些方向相互加强，有些相互抵消。','向量相加时只平移箭头，方向和长度不变。四格全开时交换了中间两项，方便看清路径。加法顺序不影响结果。注意力矩阵为 4 × 4，值矩阵为 4 × 3，相乘后每个位置得到三个数。',{
      step:7,trace:[['字母','份额','加权向量'],...ids.map((s,t)=>[s,percent(mix[t]),vector(run.v[t].map(v=>v*mix[t]))])],
      note:note('沿三个方向分别相加','箭头在三维空间里有三个分量。四份加权内容的第一项相加，得到混合结果的第一项，另两项也一样。','当前窗口为 '+width+' 格',
        run.ctx[3].map((value,t)=>['第 '+(t+1)+' 项',fmt(value)]),
        '点积决定份额，值决定每支箭头的方向。下一步单独换其中一项，看看影响会传到哪里。')}),
     f('只改一个条件','换掉 e₂ 的键，和拿走它的值，有什么不同？','单独用全部四格做对照。左边保持原样，右边每次只改 e₂ 的一行数据。',spatial.contrast(experiment),
      ['先换键，看份额怎样变化。再把值清零，看份额有没有跟着变。','键变了，重新分配份额，e₂ 的值仍然是原来的值。','e₂ 仍得到 '+percent(base.attn[3][1])+'，但它带回的三个数全为 0。'][probe],
      '固定查询 Q₄。换键时把 K₂ 替换为 K₄，其他行不动。清零值时只把 V₂ 置零，保留原来的 K₂。两次实验独立地从同一份四格输入出发，不更新模型参数。',{
      choice:choose('probe','独立对照','原样','只换 K','只清空 V'),step:probe===1?4:7,
      trace:[['位置','原份额','现在','V 第一项','贡献'],...ids.map((s,t)=>[s,percent(base.attn[3][t]),percent(experiment.attn[3][t]),fmt(experiment.v[t][0]),fmt(experiment.v[t][0]*experiment.attn[3][t])])],
      note:note('把匹配和取值分开','查询与键决定了各自的份额。份额分好之后，才用它们混合每个位置的值。试试只换一行键，或只清空一行值。',['原始输入','把 K₂ 换成 K₄','把 V₂ 变为零向量'][probe],
        [['e₂ 的份额',percent(experiment.attn[3][1])],['e₂ 第一项贡献',fmt(experiment.v[1][0]*experiment.attn[3][1])],['合计第一项',fmt(experiment.ctx[3][0])]],
        '负的贡献消失，第一项反而会变大。对照到此结束。下一步回到你选的 '+width+' 格窗口，使用原来的键和值。')}),
     f('接回原来的 l','读完其他字母，原来的 l 还在吗？','恢复 '+width+' 格窗口。上路保留原输入，下路用输出表重新组合三个数。跟着第 '+(dim+1)+' 个数看。',spatial.residual(run,dim),
      '同一位置的两路结果逐项相加。现在有了上下文，原输入也还在。',
      '下路使用全部三个混合结果与 Wₒ 的第 '+(dim+1)+' 列做点积。三个分量都有机会影响每一个输出。',{
      step:8,trace:[['输入项','混合结果','Wₒ 这一列','乘积'],...run.ctx[3].map((v,k)=>[k+1,fmt(v),fmt(w.wo[k][dim]),fmt(v*w.wo[k][dim])])],note:note('给原输入留一条路','把混合的三个数一起送入输出矩阵 Wₒ。结果和原输入一样宽，正好可以直接相加。','新表示的第 '+(dim+1)+' 个数',
      [['原输入',fmt(run.x[3][dim])],['投影后',fmt(run.projected[3][dim])],['相加',fmt(run.h[3][dim])]],
      '这条直达的路叫残差连接。下一步只在这个位置加工，暂时不用再读别的字母。')}),
     f('打开前馈层','三个数先变成六个，为什么又变回三个？','中间灰色的负数都归零。其余的数重新组合，压回三个，才能和左边相加。',spatial.feed(run,row),
      '这就走完了一层 Transformer。下一步，归一化后给六个字母各打一个分。',
      '先归一化，乘第一张前馈矩阵加偏置。ReLU 把负数归零。第二张矩阵和偏置把结果压回原来的宽度。最后按列加回原表示。',{
      step:9.3,choice:{...choose('row','跟踪相加的位置','第 1 列','第 2 列','第 3 列'),initial:component},
      trace:[['阶段','结果'],['展开',vector(run.up[3])],['ReLU',vector(run.active[3])],['压回',vector(run.down[3])],['加回',vector(run.block[3])]],
      note:note('第二次保留原信息','左右两边每一行相加。中间六个数由三个输入共同计算，每个压回的数都能用到保留下来的信号。','看第 '+(row+1)+' 个数的变化',
        [['加工前',fmt(run.h[3][row])],['加工量',fmt(run.down[3][row])],['加回',fmt(run.block[3][row])]],'输出重新变成三个数。可以再接一层，也可以乘输出表，得到六个候选字母的分数。') }),
     f('揭开第一次预测','我在等 o，它却猜了 '+pick,'只看最近 '+width+' 格。橙色是模型首选，绿色是原文。对比两个字母的概率。',spatial.overview(run.probs[3]),
      '同一套参数，看 4 格时首选 s。现在 '+pick+' 得 '+percent(run.probs[3][nextId])+'，o 得 '+percent(run.probs[3][3])+'。',
      '将块输出做 RMSNorm，和输出表的每一列做点积，得到六个分数。softmax 把分数转为概率。本次四题平均损失为 '+fmt(lossOf(run))+'。',{
        step:10.2,trace:[['字母','打分','概率'],...vocab.map((s,j)=>[s,fmt(run.logits[3][j]),percent(run.probs[3][j])])],
        note:note('选得最多和答对是两件事','最后的位置向六个候选分别打分。损失只看模型给原文 o 留了多大机会。','当前窗口为 '+width+' 格',
          [['首选 '+pick,percent(run.probs[3][nextId])],['目标 o',percent(run.probs[3][3])],['末题损失',fmt(-Math.log(run.probs[3][3]))]],
          '交叉熵取正确答案概率的负对数。窗口只用来做对照。接下来恢复全部四格，沿原训练样本反推。')})],
    [f('倒着找原因','把 o 的分数抬高一点，会怎样？','恢复全部四格。暂时只改最后一题中 o 的分数，看看四题的平均损失。',backward(shift,check),
      '当前梯度为 '+fmt(check.grad,4)+'。它小于零，说明再把 o 的分数抬高一点，平均损失会下降。',
      '最后一题的损失是 −ln P(o)。对它的目标分数求导得 P(o) − 1。四题平均后再除以 4。方向和大小都随当前分数变化。',{
      note:note('从损失反推该改哪里','分数动一点，损失往哪边走、变多快，可以用梯度描述。其余三题没有变，所以末题只占总变化的四分之一。','只动末题的 o',
        [['末题损失',fmt(-Math.log(check.p))],['末题的梯度',fmt(check.p-1,4)],['平均后的梯度',fmt(check.grad,4)]],
        '对 o 的分数，梯度是 (P(o) − 1) ÷ 4。越接近答对，梯度越接近零。继续沿各条路径反向传递，就能算出每个参数的梯度。'),
      choice:choose('shift','暂时调整 o 的得分','原分数','提高 0.5','降低 0.5'),step:1.1}),
     f('回到那两个 l','两个 l 都用过同一行，听哪一个？','回到原分数。沿两条路找回同一个旋钮，两个位置的影响要加起来。',merge(),
      '结果是正的。只看这个参数，把它往小调一点，损失就有望降低。','第一个参数收到 '+fmt(b.dx[2][0],5)+' 和 '+fmt(b.dx[3][0],5)+'，合计 '+fmt(b.grads.tok[2][0],5)+'。可以把原参数各加减一个微小量，比较两次预测来核实。',{note:notes.merge,step:5})],
    [f('改一次参数','梯度掉头，旋钮会立刻跟着掉头吗？','只追踪 l 的第一个参数。对比第一次和第四次，留意梯度与平滑方向的符号。',adam(change,update),
      change===2?'第四次梯度已变成负数，但历史平均还为正，所以这一步仍向左走。':'第一步没有历史，更新幅度约等于学习率。跳到第四次，看看方向会不会变。',
      'Adam 按 0.9 和 0.999 分别累积梯度与梯度平方，再除以 1 − βᵗ 做偏差校正。方向取校正均值，尺度取校正二阶矩的平方根。位移 = −'+rate+' × 方向 ÷ (尺度 + 10⁻⁸)。',{
      note:note('记住过去的梯度','方向来自近期梯度的加权平均。尺度来自梯度平方的加权平均再开方。两者都做了初期偏差校正。','第 '+update.step+' 步的实际计算',
        [['方向 ÷ 尺度',fmt(update.m/update.rms,4)],['乘 −'+rate,fmt(update.end-update.start,4)],['参数',fmt(update.start,4)+' → '+fmt(update.end,4)]],
        '用过去的平均值可以缓和来回摆动，也可能让更新晚几步才转向。下一页回到第一次更新，核对四道题。'),
      choice:choose('change','同一参数的更新','第 1 次','更新前','第 4 次'),step:1.2}),
     f('重做原题','改了一次，o 的概率反而降了','左边看四题的平均损失，越低越好。右边单看最后一题，越高越好。',average(),
      '四题共用参数。整体进步了，最后一题却从 14.3% 掉到了 13.3%。','四题平均损失从 '+fmt(first.loss)+' 降到 '+fmt(round(1).loss)+'。只看正确的 o，概率从 '+percent(first.f.probs[3][3])+' 降到 '+percent(round(1).f.probs[3][3])+'。',{note:notes.average,step:2})],
    [f('挑选练习次数','练过几次后，敢只给它一个 h 吗？','蓝线是平均损失，绿线是猜 o 的概率。选一个时刻，让当时的模型接着写。',timeline(count),
      '第 '+count+' 次，给它 hell 时，猜 o 的概率是 '+percent(snapshot.f.probs[3][3])+'。现在收起正确答案。','每个时刻都保留当时的权重和 Adam 状态。下面四次只做前向计算，每次把概率最高的字母写回输入，不再更新参数。',{note:checkpoint(count,snapshot),step:3,preset:count,choice:choose('training','用哪一次的模型','20 次','5 次','1 次')}),
     ...answers.map((answer,i)=>{
       const {prefix,probs,best,next}=answer
       return f(i?'再写一个字母':'只给它 h','读到 '+prefix+'，它接了 '+next,
       '第 '+count+' 次练习后的模型。蓝色是已有的输入，绿色是它刚选中的字母。',predict(prefix,probs,next),
       i===3?(word==='hello'?'它自己写完了 hello。要让它看懂一张雨天照片，输入还得换个办法。':'它写出了 '+word+'。最早的偏差也会留在输入里。回到选择次数那一步，试试 20 次。'):
       '接下来只把 '+prefix+next+' 交给它。前面选错了，这里也不会偷偷改回来。',
       '此时 P('+next+' | '+prefix+') = '+percent(probs[best])+'。每个字母都要重新计算。这里采用贪心生成，只检查记忆单个训练样本的效果。',{note:generation(answer,i),step:count===20?5+i/10:3,preset:count===20?undefined:count})
     })]
  ]
}
