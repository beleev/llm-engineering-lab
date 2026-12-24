import { frame as f, choose, note } from './frames.js'
import { first,round,percent,fmt,maxIndex } from '../basic/figures.js'
import { greedySteps } from '../basic/training.js'
import { vocab,softmax,blockForward,readout,lossOf,rate } from '../basic/model.js'
import { notes, checkpoint, generation } from '../basic/notes.js'
import { ink,gray,blue,sea,amber,violet,white,ceramic,glass,part,tap,
  key,deck,robot,dial,cable,shadow,slab,box,dot,path,ln,label,times,many,caption } from './art.js'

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
const letter=(x,y,i,c=colors[i])=>part('input'+i,key(x,y,ids[i],60,43,c,white,25))

function cover() {
  // 打开芯片盖，露出四个输入、注意力和前馈层。
  return deck()+robot(106,146,.85)+
    times(4,i=>cable(244,52+i*47,280,101+i*29,colors[i],3,false)+letter(209,52+i*47,i))+
    part('layer',slab(288,43,220,166,glass,20,10)+label(398,67,'Transformer',white,196,22)+
      times(4,i=>times(i+1,j=>ln(311,101+j*29,392,101+i*29,'#b4d6ffb0',1+base.attn[i][j]*4)))+
      times(4,i=>times(6,j=>ln(392,101+i*29,440,101+j*17,'#b3f9ef77',1.5)+ln(440,101+j*17,486,101+i*29,'#b3f9ef77',1.5)))+
      times(4,i=>dot(311,101+i*29,6,colors[i],white,1)+dot(392,101+i*29,5,'#9df1df')+dot(486,101+i*29,5,'#ffce83'))+
      times(6,i=>dot(440,101+i*17,4,white)))+
    cable(515,143,551,143)+key(587,143,'?',63,70,blue,white,39)+label(584,74,'下一个',ink,130,20)
}
function tasks() {
  return slab(26,13,398,261,ceramic,24)+label(225,41,'每次多看一个字母',ink,360,21)+
    times(4,i=>{
      const y=85+i*52
      return label(71,y,'题 '+(i+1),gray,63,19)+times(4,j=>{
        const x=154+j*70
        return i===3?letter(x,y,j):j<=i?key(x,y,'hell'[j],56,37,colors[j],white,24):box(x-28,y-18,56,37,'#d9e4f1',10)
      })+cable(424,y,503,y,i===3?sea:blue,3)+key(554,y,'ello'[i],78,40,i===3?sea:ceramic,i===3?white:ink,25)
    })+label(554,41,'标准答案',sea,167,21)
}
function position() {
  return deck()+label(122,29,'共用字母 l',violet,200,22)+
    part('knob',dial(121,138,57,0,violet)+label(121,217,fmt(w.tok[2][0]),ink,148,21))+
    label(353,29,'加上位置',gray,199,22)+label(548,29,'输入的第一个数',ink,207,21)+
    many([2,3],(i,j)=>{
      const y=89+j*97
      return cable(181,124+j*29,216,y,colors[i])+letter(252,y,i)+
        key(362,y,(w.pos[i][0]>0?'+':'')+fmt(w.pos[i][0]),118,46)+cable(426,y,468,y,colors[i])+
        part('pos'+i,key(550,y,fmt(base.x[i][0]),148,56,colors[i],white,26))
    })
}
function projections(i) {
  // 直接以这一行乘三个真实的权重矩阵，色块深浅表示参数大小。
  return part('layer',slab(9,8,640,266,ceramic,26))+
    label(81,46,'同一输入',ink,123,21)+tap(([2,1,3,0][i]+1)%4,letter(81,140,i))+label(81,221,'已归一化',gray,120,19)+
    many(['q','k','v'],(m,j)=>{
      const y=56+83*j,c=[blue,violet,sea][j]
      return cable(118,127+j*13,193,y,c,3)+
        part(m,slab(201,y-32,73,64,c,10,4)+many(w['w'+m],(row,r)=>many(row,(v,k)=>
          box(210+19*k,y-25+17*r,16,14,'rgba(255,255,255,'+(.17+Math.abs(v)*1.3)+')',3))))+
        (j===0?box(207,y-28,22,54,'none',4,'#fff098',2)+box(432,y-26,61,52,'none',9,blue,2):'')+
        label(359,y,['查询 Q','标记 K','内容 V'][j],c,137,22)+
        many(base[m][i],(v,k)=>box(434+k*66,y-24,57,48,'#dae5f3',7)+
          box(434+k*66,y-24,57,48,c+'12',7)+label(463+k*66,y,fmt(v,2),ink,55,19))
    })
}
function attend(run) {
  const weights=run.attn[3]
  return label(79,43,'查询 Q',blue,133,22)+part('q',key(79,145,'l₄',96,99,blue,white,36))+
    label(254,22,'标记 K',violet,89,20)+label(354,22,'匹配分',gray,100,19)+label(534,22,'分到的份额',sea,182,21)+
    many(ids,(_,i)=>{
      const y=69+i*58, p=weights[i], c=p?colors[i]:gray
      return (p?cable(134,115+20*i,216,y,c,2+p*8):ln(172,y,210,y,'#abbac8',3,'4 5'))+
        letter(254,y,i,c)+label(354,y,p?fmt(run.scores[3][i]):'挡住',c,111,21)+
        box(420,y-9,116,18,'#d5e1f3',9)+
        (p?part('weight'+i,box(420,y-9,p*116,18,c,6),true):'')+
        label(594,y,percent(p),c,106,23)
    })
}
function pool(run,dim) {
  const weights=run.attn[3]
  return label(134,22,'份额',ink,112,20)+label(274,22,'V 的第 '+(dim+1)+' 个数',sea,178,20)+
    label(409,22,'贡献',ink,106,20)+label(586,45,'四项相加',sea,135,20)+
    many(ids,(_,i)=>{
      const y=69+i*58, p=weights[i], c=p?colors[i]:gray,v=run.v[i][dim]
      return letter(42,y,i,c)+label(134,y,percent(p),c,97,22)+
        label(194,y,'×',gray,29)+key(269,y,fmt(v),104,40)+label(342,y,'≈',gray,29)+
        label(409,y,fmt(v*p),c,100,21)+(p?cable(465,y,519,101+i*30,c,2+p*7):'')
    })+part('ctx',key(587,146,fmt(run.ctx[3][dim]),120,130,sea,white,25))
}
function residual(run,dim) {
  // 上路保留 x 的一项。下路计算 ctx 与输出矩阵一整列的点积。
  return label(143,26,'原输入的第 '+(dim+1)+' 项',amber,265,20)+
    letter(57,74,3)+key(169,74,fmt(run.x[3][dim]),130,47,amber,white,23)+
    cable(241,74,449,120,amber)+
    label(75,128,'混合结果',sea,135,19)+label(232,128,'Wₒ 第 '+(dim+1)+' 列',ink,139,19)+
    part('ctx',slab(14,146,120,128,ceramic,13)+
      many(run.ctx[3],(v,i)=>label(74,169+i*40,fmt(v),sea,106,21)))+
    many(w.wo,(row,i)=>label(150,169+i*40,'×',gray,28,20)+
      label(228,169+i*40,fmt(row[dim]),ink,108,21))+
    label(357,158,'乘积相加',sea,135,19)+cable(280,209,297,209,sea,2)+
    key(364,209,fmt(run.projected[3][dim]),116,47,sea,white,22)+
    cable(428,209,452,156,sea,3)+dot(477,138,25,ink)+label(477,138,'+',white,38,29)+
    cable(508,138,530,138,blue,3)+part('residual',key(594,138,fmt(run.h[3][dim]),111,58,blue,white,23))+
    label(593,79,'新表示',blue,127,21)
}
function feed(run,dim) {
  const mid=run.up[3]
  return label(77,22,'归一化前',blue,145,21)+label(306,22,'扩成 6 个数',violet,190,21)+
    label(554,22,'压回 3 个数',sea,187,21)+
    times(3,i=>times(6,j=>ln(133,80+i*60,230,57+j*34,'#a3b9dd',1.4)+
      (mid[j]>0?ln(383,57+j*34,501,80+i*60,'#83cfc4',2):'')))+
    many(mid,(v,i)=>part('unit'+i,key(307,57+i*34,v>0?fmt(v,2):fmt(v,2)+' → 0',142,29,
      v>0?violet:'#dfe6f1',v>0?white:gray,18)))+
    times(3,i=>tap(i,part(i===dim?'residual':'row'+i,key(77,80+i*60,fmt(run.h[3][i]),110,46,i===dim?blue:ceramic,i===dim?white:gray,22))+
      key(559,80+i*60,fmt(run.down[3][i]),114,46,i===dim?sea:ceramic,i===dim?white:gray,22)))+
    caption('第 '+(dim+1)+' 格再相加　'+fmt(run.h[3][dim])+' + ('+fmt(run.down[3][dim])+') ≈ '+fmt(run.block[3][dim]))
}
function predict(prefix,probs,next,test=false) {
  const best=maxIndex(probs),scale=103/Math.max(...probs)
  return deck()+robot(81,157,.65,test)+
    many([...(prefix+next)],(s,i)=>part('input'+i,key(217+i*72,37,s,61,54,i===prefix.length?test?amber:sea:blue,white,29)))+
    many(probs,(p,i)=>{
      const x=177+i*81,h=p*scale*.84, c=i===best?(test?amber:sea):test&&i===3?sea:gray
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
      return letter(580,y,i)+cable(546,y,486,y,colors[i])+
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

export default function basic({training=0,source=0,component=0,row=component,span=0,shift=0,change=0}={}) {
  const count=[20,5,1][training], snapshot=round(count)
  const answers=greedySteps(snapshot.w)
  const i=[3,1,0,2][source]
  const dim=component, width=4-span
  const run=windowRun(width), mix=run.attn[3], leader=maxIndex(mix)
  const nextId=maxIndex(run.probs[3]), pick=vocab[nextId]
  const check=probeScore([0,.5,-.5][shift])
  const update=adamStep(change===2?4:1)
  const word='h'+answers.map(r=>r.next).join('')
  return [
    [f('藏起 o','只给一个 h，它能自己写完 hello 吗？','先给这台小模型四个字母。看它能不能接出最后的 o。',cover(),
      '模型只认识六个字母。用这一个单词，就能出四道练习题。','这是一层、单头的 Transformer，浏览器里有 138 个可训练参数。训练只用 hello，最后只检验能否记住这个词。',{note:notes.alphabet}),
     f('拆成四道题','同一个单词，怎么出四道题？','左边是它能看到的字母，右边是它应该猜中的答案。',tasks(),
      '前面三个答案是 e、l、l。跟住最后一行，看它怎样猜 o。','每个字母对应一个编号。输入为 h e l l，标签为 e l l o，两者错开一格。遮住未来的位置，四道题就可以一起算。',{note:notes.labels,step:2})],
    [f('区分两个 l','两个 l 长得一样，怎么分清先后？','两个 l 共用一个旋钮，各自加上位置。先看三个数里的第一个。',position(),
      '字母表告诉模型「我是谁」，位置表补上「我在哪」。','查到的 l 都是 ['+vector(w.tok[2])+']。加上各自的位置后，第 3 格变为 ['+vector(run.x[2])+']，第 4 格变为 ['+vector(run.x[3])+']。',{note:notes.position,step:1.1})],
    [f('拆开注意力层','同一个字母，为什么要拆出三份信息？','点选一个字母。三张表分别决定它想找什么、如何被找到、能提供什么。',projections(i),
      ids[i]+' 的三份结果各有三个数。下一步拿最后一个 l 的查询去找匹配的标记。',
      '先做 RMSNorm，再把同一行分别乘以三张 3 × 3 矩阵。这里按行向量计算。每个输出都是输入与矩阵一列的点积。',{
      choice:choose('source','查看哪一个字母','l₄','e₂','h₁','l₃'),step:3,
      trace:[['投影','输入','第一列','第一项'],...['q','k','v'].map(m=>[m.toUpperCase(),vector(run.first.out[i]),vector(w['w'+m].map(row=>row[0])),fmt(run[m][i][0])])],
      note:note('三张表各有分工','查询 Q 要找和自己有关的内容。标记 K 让别人来匹配。内容 V 则是匹配后可以拿走的信息。',ids[i]+' 的查询是怎么算的',
        [['归一化输入',vector(run.first.out[i])],['Q 表第一列',vector(w.wq.map(row=>row[0]))],['逐项相乘再加',fmt(run.q[i][0])]],
        '把输入与黄框里的第一列逐项相乘再相加，就得到蓝框里的数。换成另外两列，凑齐整个 Q。K 和 V 也这样算。')}),
     f('让最后的 l 提问','少看几个字母，谁的份额会变大？','最后一个 l 只能看最近 '+width+' 格。换个范围，比较相同标记的匹配分和份额。',attend(run),
      ids[leader]+' 拿到 '+percent(mix[leader])+'。'+(span?'被挡住的位置不参与分配，剩下的位置重新分完 100%。':'试试挡住 h。e 的匹配分没变，份额却会变。'),
      '先把 Q₄ 与每个 K 点积，除以 √3。窗口外的分数设为 −∞，取指数后就是 0。对可见项做 softmax，分母只对它们的指数求和。',{
        choice:choose('span','窗口包含当前位置','全部 4 格','最近 3 格','最近 2 格'),step:6,
        trace:[['位置','键 K','原始分','遮罩后','份额'],...ids.map((s,j)=>[s,vector(run.k[j]),fmt(run.scores[3][j]),fmt(run.masked[3][j]),percent(mix[j])])],
        note:note('同一个分数，份额会变','只改变能看的范围，查询 Q 和标记 K 都不变。先把可见位置的分数取指数，再除以这一组的总和。','用 '+ids[leader]+' 算一次 softmax',
          [['匹配分',fmt(run.scores[3][leader])],['取指数',fmt(Math.exp(run.scores[3][leader]))],['可见项的总和',fmt(run.masked[3].reduce((z,s)=>z+Math.exp(s),0))],['分到的份额',percent(mix[leader])]],
          '分母变小，留下的每一项都会分到更多。接下来用这组新份额重算，一直看到最后的预测。')}),
     f('按份额取回内容',ids[leader]+' 分到 '+percent(mix[leader])+'，它带回多少？','沿着 '+ids[leader]+' 这一行看。把内容乘上对应的份额，再把四行相加。',pool(run,dim),
      '第 '+(dim+1)+' 个数合计约为 '+fmt(run.ctx[3][dim])+'。换一列，四个位置的份额保持不变。',
      '所有分量使用同一行注意力权重，逐项混合 V。计算使用完整精度，画面中的近似数相加可能有舍入差。',{
      step:7.1,choice:choose('component','追踪内容 V 的哪一列','第 1 列','第 2 列','第 3 列'),
      trace:[['来自','份额','V','加权后'],...ids.map((s,j)=>[s,percent(mix[j]),vector(run.v[j]),vector(run.v[j].map(v=>v*mix[j]))])],
      note:note('把份额乘在内容上','匹配分决定取多少，V 决定拿到什么。这个数有正有负，所以不同位置的贡献也会相互抵消。','追踪 '+ids[leader]+' 的第 '+(dim+1)+' 个数',
        [['取出',fmt(run.v[leader][dim])],['乘 '+percent(mix[leader]),fmt(mix[leader]*run.v[leader][dim])],['四行相加',fmt(run.ctx[3][dim])]],
        '这样重复三次，得到 ['+vector(run.ctx[3])+']。注意力最大的字母，未必在每一列里都贡献最多。')}),
     f('接回原来的 l','读完其他字母，原来的 l 还在吗？','上路保留原输入，下路用整张输出表重新组合三个数。看第 '+(dim+1)+' 个数如何汇合。',residual(run,dim),
      '同一位置的两路结果逐项相加。现在有了上下文，原输入也还在。',
      '下路使用全部三个混合结果与 Wₒ 的第 '+(dim+1)+' 列做点积。三个分量都有机会影响每一个输出。',{
      step:8,trace:[['输入项','混合结果','Wₒ 这一列','乘积'],...run.ctx[3].map((v,k)=>[k+1,fmt(v),fmt(w.wo[k][dim]),fmt(v*w.wo[k][dim])])],note:note('给原输入留一条路','把混合的三个数一起送入输出矩阵 Wₒ。结果和原输入一样宽，正好可以直接相加。','新表示的第 '+(dim+1)+' 个数',
      [['原输入',fmt(run.x[3][dim])],['投影后',fmt(run.projected[3][dim])],['相加',fmt(run.h[3][dim])]],
      '这条直达的路叫残差连接。下一步只在这个位置加工，暂时不用再读别的字母。')}),
     f('打开前馈层','三个数先变成六个，为什么又变回三个？','中间灰色的负数都归零。其余的数重新组合，压回三个，才能和左边相加。',feed(run,row),
      '这就走完了一层 Transformer。下一步，归一化后给六个字母各打一个分。',
      '先归一化，乘第一张前馈矩阵加偏置。ReLU 把负数归零。第二张矩阵和偏置把结果压回原来的宽度。最后按列加回原表示。',{
      step:9.3,choice:{...choose('row','跟踪相加的位置','第 1 列','第 2 列','第 3 列'),initial:component},
      trace:[['阶段','结果'],['展开',vector(run.up[3])],['ReLU',vector(run.active[3])],['压回',vector(run.down[3])],['加回',vector(run.block[3])]],
      note:note('第二次保留原信息','左右两边每一行相加。中间六个数由三个输入共同计算，每个压回的数都能用到保留下来的信号。','看第 '+(row+1)+' 个数的变化',
        [['加工前',fmt(run.h[3][row])],['加工量',fmt(run.down[3][row])],['加回',fmt(run.block[3][row])]],'输出重新变成三个数。可以再接一层，也可以乘输出表，得到六个候选字母的分数。') }),
     f('揭开第一次预测','我在等 o，它却猜了 '+pick,'只看最近 '+width+' 格。橙色是模型首选，绿色是原文。对比两个字母的概率。',predict('hell',run.probs[3],pick,true),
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
