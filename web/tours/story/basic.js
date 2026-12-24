import { frame as f, choose, note } from './frames.js'
import { first,round,percent,fmt,maxIndex } from '../basic/figures.js'
import { greedySteps } from '../basic/training.js'
import { vocab,softmax } from '../basic/model.js'
import { notes, checkpoint, generation } from '../basic/notes.js'
import { ink,gray,blue,sea,amber,violet,white,pink,ceramic,glass,part,tap,
  key,deck,robot,dial,cable,shadow,slab,box,dot,path,ln,label,times,many,caption } from './art.js'

const {w,f:run,b}=first
const vector=a=>a.map(x=>fmt(x)).join('，')
const ids=['h₁','e₂','l₃','l₄'], colors=[blue,sea,violet,amber]
const mix=run.attn[3]
const letter=(x,y,i,c=colors[i])=>part('input'+i,key(x,y,ids[i],60,43,c,white,25))

function cover() {
  // 打开芯片盖，露出四个输入、注意力和前馈层。
  return deck()+robot(106,146,.85)+
    times(4,i=>cable(241,52+i*47,299,92+i*31,colors[i],3,false)+letter(209,52+i*47,i))+
    part('layer',slab(288,43,220,166,glass,20,10)+label(398,67,'Transformer',white,196,22)+
      times(4,i=>times(4,j=>ln(311,101+i*29,392,101+j*29,'#a5ceff88',1+run.attn[i][j]*4)))+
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
      return cable(178,138,218,y,colors[i])+letter(252,y,i)+
        key(362,y,(w.pos[i][0]>0?'+':'')+fmt(w.pos[i][0]),118,46)+cable(426,y,468,y,colors[i])+
        part('pos'+i,key(550,y,fmt(run.x[i][0]),148,56,colors[i],white,26))
    })
}
function projections(i) {
  // 直接以这一行乘三个真实的权重矩阵，色块深浅表示参数大小。
  return part('layer',slab(9,8,640,266,ceramic,26))+
    label(81,46,'同一输入',ink,123,21)+letter(81,140,i)+label(81,221,'已归一化',gray,120,19)+
    many(['q','k','v'],(m,j)=>{
      const y=56+83*j,c=[blue,violet,sea][j]
      return cable(118,140,193,y,c,3)+
        part(m,slab(201,y-32,73,64,c,10,4)+many(w['w'+m],(row,r)=>many(row,(v,k)=>
          box(210+19*k,y-25+17*r,16,14,'rgba(255,255,255,'+(.17+Math.abs(v)*1.3)+')',3))))+
        label(359,y,['查询 Q','标记 K','内容 V'][j],c,137,22)+
        many(run[m][i],(v,k)=>box(434+k*66,y-24,57,48,'#dae5f3',7)+
          box(434+k*66,y-24,57,48,c+'12',7)+label(463+k*66,y,fmt(v,2),ink,55,19))
    })
}
function attend() {
  return label(91,38,'查询 Q',blue,140,22)+part('q',key(91,145,'l₄',96,86,blue,white,36))+
    label(273,22,'标记 K',violet,89,20)+label(371,22,'匹配分',gray,98,19)+label(552,22,'分到的份额',sea,176,21)+
    many(ids,(s,i)=>{
      const y=69+i*58,c=colors[i]
      return cable(146,145,237,y,c,3+mix[i]*12)+letter(274,y,i)+
        label(365,y,fmt(run.scores[3][i]),ink,110,22)+
        part('weight'+i,box(428,y-9,102,19,'#d5e1f3',9)+box(428,y-9,mix[i]*260,19,c,9)+
          label(591,y,percent(mix[i]),c,105,24))
    })
}
function pool(dim) {
  return label(143,22,'份额',ink,112,20)+label(292,22,'V 的第 '+(dim+1)+' 个数',sea,182,20)+
    label(427,22,'贡献',ink,110,20)+label(578,54,'相加',sea,129,21)+
    many(ids,(_,i)=>{
      const y=69+i*58,c=colors[i],v=run.v[i][dim]
      return letter(43,y,i)+part('weight'+i,label(141,y,percent(mix[i]),c,97,22))+
        label(210,y,'×',gray,33)+key(286,y,fmt(v),100,40)+label(360,y,'≈',gray,30)+
        label(426,y,fmt(v*mix[i]),c,95,21)+cable(475,y,526,145,c,2+mix[i]*11)
    })+part('ctx',key(588,145,fmt(run.ctx[3][dim]),114,67,sea,white,24))
}
function residual(dim) {
  return deck()+letter(52,74,3)+label(180,25,'保留原输入',amber,180,21)+
    key(180,74,fmt(run.x[3][dim]),138,48,amber,white,24)+cable(258,74,430,131,amber)+
    label(85,149,'混合结果',sea,140,20)+part('ctx',key(86,198,fmt(run.ctx[3][dim]),120,45,sea,white))+
    cable(148,198,185,198,sea)+key(217,198,'Wₒ',57,43,glass,white)+
    label(329,149,'投影后',sea,130,20)+key(330,198,fmt(run.projected[3][dim]),130,45)+
    cable(398,198,430,131,sea)+dot(458,131,24,ink)+label(458,131,'+',white,39,29)+
    cable(485,131,515,131)+part('residual',key(581,131,fmt(run.h[3][dim]),122,54,blue,white,24))+
    label(582,74,'新表示',blue,135,21)
}
function feed(dim) {
  const mid=run.up[3]
  return label(77,22,'归一化前',blue,145,21)+label(306,22,'扩成 6 个数',violet,190,21)+
    label(554,22,'压回 3 个数',sea,187,21)+
    times(3,i=>times(6,j=>ln(131,80+i*60,253,57+j*34,'#a3b9dd',1.4)+
      (mid[j]>0?ln(365,57+j*34,505,80+i*60,'#83cfc4',2):'')))+
    many(mid,(v,i)=>part('unit'+i,key(307,57+i*34,fmt(v,2),98,29,v>0?violet:'#dfe6f1',v>0?white:gray,18))+
      (v<0?ln(278,57+i*34,335,57+i*34,pink,2):''))+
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
function backward(shift) {
  const change=[0,.5,-.5][shift]
  const p=softmax(run.logits[3].map((v,i)=>i===3?v+change:v))[3]
  return deck()+label(112,34,'o 的分数',blue,191,22)+label(333,34,'选 o 的概率',sea,190,22)+
    label(544,34,'末题损失',amber,179,22)+
    tap((shift+1)%3,dial(112,125,56,change*148)+label(112,211,fmt(run.logits[3][3]+change),ink,144,24))+
    cable(177,122,246,122)+key(332,122,percent(p),155,74,sea,white,28)+cable(415,122,460,122,sea)+
    key(545,122,fmt(-Math.log(p)),149,74,amber,white,28)+
    cable(544,192,198,192,amber)+label(375,221,'原处的梯度　'+fmt(b.ds[3][3]),amber,333,20)
}
function merge() {
  return deck()+part('knob',dial(121,138,57,0,violet))+
    label(122,34,'共用一个参数',violet,216,21)+label(122,222,fmt(b.grads.tok[2][0],4),ink,137,23)+
    many([2,3],(i,j)=>{
      const y=80+j*104
      return letter(580,y,i)+cable(546,y,461,y,colors[i])+
        key(389,y,fmt(b.dx[i][0],4),132,50,colors[i],white)+cable(313,y,185,138,colors[i],4)
    })
}
function adam(change) {
  const updated=round(1),g=b.grads.tok[2][0]
  return deck()+tap(1-change,part('knob',dial(121,138,57,change?0:-71,violet)))+
    label(121,43,'l 的第一个参数',violet,229,20)+label(121,218,fmt((change?w:updated.w).tok[2][0],4),ink,174,24)+
    tap(1-change,slab(234,27,377,186,ceramic,22)+label(423,59,'Adam　·　第一次更新',ink,337,22)+
      label(325,105,'方向',gray,122,21)+label(508,105,fmt(g,4),violet,148,22)+
      label(325,147,'幅度',gray,122,21)+label(508,147,'√'+fmt(g*g,4),violet,159,22)+
      ln(259,169,587,169,'#c2d3ef')+label(423,191,change?'参数还没改变':'向左移动约 0.04',sea,325,21))+
    cable(228,140,183,140,violet,4,!change)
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

export default function basic({training=0,source=0,component=0,row=0,shift=0,change=0}={}) {
  const count=[20,5,1][training], snapshot=round(count)
  const answers=greedySteps(snapshot.w)
  const i=[3,1,0,2][source]
  const dim=component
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
        '把输入与第一列逐项相乘再相加，就得到 Q 的第一个数。换成另外两列，凑齐三个数。K 和 V 也这样算。')}),
     f('让最后的 l 提问','最后一个 l，从谁那里读得最多？','把问题和每个位置的标记逐一比较。越匹配，分到的份额越大。',attend(),
      '这次 e 占 '+percent(run.attn[3][1])+'。它分到的份额最大，但还不能直接决定下一个字母。','同一份归一化输入分别乘三张权重表，得到查询 Q、键 K 和内容 V。最后一个 l 的 Q 是 ['+vector(run.q[3])+']。\n它和各位置的 K 做点积，除以 √3，再用 softmax 分配份额。沿这四份权重混合各自的 V，得到 ['+vector(run.ctx[3])+']。',{note:notes.attention,step:6,
        trace:[['位置','键 K','读回份额'],...['h₁','e₂','l₃','l₄'].map((c,i)=>[c,vector(run.k[i]),percent(run.attn[3][i])])] }),
     f('按份额取回内容','e 分到 '+percent(mix[1])+'，它带回多少？','沿绿色这一行看。把 e 的内容乘上它的份额，再把四行相加。',pool(dim),
      '第 '+(dim+1)+' 个数合计约为 '+fmt(run.ctx[3][dim])+'。换一列，四个位置的份额保持不变。',
      '所有分量使用同一行注意力权重，逐项混合 V。计算使用完整精度，画面中的近似数相加可能有舍入差。',{
      step:7.1,choice:choose('component','追踪内容 V 的哪一列','第 1 列','第 2 列','第 3 列'),
      trace:[['来自','份额','V','加权后'],...ids.map((s,j)=>[s,percent(mix[j]),vector(run.v[j]),vector(run.v[j].map(v=>v*mix[j]))])],
      note:note('把份额乘在内容上','匹配分决定取多少，V 决定拿到什么。这个数有正有负，所以不同位置的贡献也会相互抵消。','追踪 e 的第 '+(dim+1)+' 个数',
        [['取出',fmt(run.v[1][dim])],['乘 '+percent(mix[1]),fmt(mix[1]*run.v[1][dim])],['四行相加',fmt(run.ctx[3][dim])]],
        '这样重复三次，得到 ['+vector(run.ctx[3])+']。注意力最大的字母，未必在每一列里都贡献最多。')}),
     f('接回原来的 l','读完其他字母，原来的 l 还在吗？','上路保留原输入，下路用整张输出表重新组合三个数。看第 '+(dim+1)+' 个数如何汇合。',residual(dim),
      '同一位置的两路结果逐项相加。现在有了上下文，原输入也还在。',
      '下路使用全部三个混合结果与 Wₒ 的第 '+(dim+1)+' 列做点积。不是对单个分量独立缩放。',{
      step:8,note:note('给原输入留一条路','把混合的三个数一起送入输出矩阵 Wₒ。结果和原输入一样宽，正好可以直接相加。','新表示的第 '+(dim+1)+' 个数',
      [['原输入',fmt(run.x[3][dim])],['投影后',fmt(run.projected[3][dim])],['相加',fmt(run.h[3][dim])]],
      '这条直达的路叫残差连接。下一步只在这个位置加工，暂时不用再读别的字母。')}),
     f('打开前馈层','三个数先变成六个，为什么又变回三个？','中间划掉的负数都变成 0。剩下的数重新组合，压回三个，就能再次相加。',feed(row),
      '这就走完了一层 Transformer。下一步，归一化后给六个字母各打一个分。',
      '先归一化，乘第一张前馈矩阵加偏置。ReLU 把负数归零。第二张矩阵和偏置把结果压回原来的宽度。最后按列加回原表示。',{
      step:9.3,choice:choose('row','跟踪相加的位置','第 1 列','第 2 列','第 3 列'),
      trace:[['阶段','结果'],['展开',vector(run.up[3])],['ReLU',vector(run.active[3])],['压回',vector(run.down[3])],['加回',vector(run.block[3])]],
      note:note('第二次保留原信息','左右两边每一行相加。中间六个数由三个输入共同计算，每个压回的数都能用到保留下来的信号。','看第 '+(row+1)+' 个数的变化',
        [['加工前',fmt(run.h[3][row])],['加工量',fmt(run.down[3][row])],['加回',fmt(run.block[3][row])]],'输出重新变成三个数。可以再接一层，也可以乘输出表，得到六个候选字母的分数。') }),
     f('揭开第一次预测','我在等 o，它却猜了 s', '柱子越高，模型越想写这个字母。绿色是正确答案，橙色是它的首选。',predict('hell',run.probs[3],'s',true),
      's 得了 '+percent(run.probs[3][5])+'，o 只有 '+percent(run.probs[3][3])+'。得找出哪些参数影响了这次选择。','把六个分数变成总和为 1 的概率。末题损失等于 −ln P(o)，当前为 '+fmt(-Math.log(run.probs[3][3]))+'。四题平均损失为 '+fmt(first.loss)+'。',{note:notes.loss,step:10.2})],
    [f('倒着找原因','把 o 的分数抬高一点，会怎样？','拨动左边的旋钮，暂时只改 o 的分数。观察右边的损失，再从右往左找原因。',backward(shift),
      '微调一个数，损失会往哪边变、变多快？这个变化率就是梯度。','四题取平均。末题对 o 分数的梯度为 (P(o) − 1) / 4 = '+fmt(b.ds[3][3])+'，对 s 是 P(s) / 4 = '+fmt(b.ds[3][5])+'。反向传播沿每条路径用链式法则继续回传。',{note:notes.backward,choice:choose('shift','暂时调整 o 的得分','原分数','提高 0.5','降低 0.5'),step:1.1}),
     f('回到那两个 l','两个 l 都用过同一行，听哪一个？','回到原分数。沿两条路找回同一个旋钮，两个位置的影响要加起来。',merge(),
      '结果是正的。只看这个参数，把它往小调一点，损失就有望降低。','第一个参数收到 '+fmt(b.dx[2][0],5)+' 和 '+fmt(b.dx[3][0],5)+'，合计 '+fmt(b.grads.tok[2][0],5)+'。可以把原参数各加减一个微小量，比较两次预测来核实。',{note:notes.merge,step:5})],
    [f('改一次参数','知道方向了，该走多远？','只追踪 l 的第一个参数。切换更新前后，观察左边的旋钮。',adam(change),
      '模型会对每个参数都做一次更新，再同时重做那四道题。','Adam 记住梯度和梯度平方的移动平均。第一步校正后分别等于 g 和 g²，所以位移是 −0.04 × g / (|g| + 10⁻⁸)。多走几步，过去的梯度就会影响今天的步长。',{note:notes.adam,choice:choose('change','对比旋钮位置','更新后','更新前'),step:1.2}),
     f('重做原题','改了一次，o 的概率反而降了','左边看四题的平均损失，越低越好。右边单看最后一题，越高越好。',average(),
      '四题共用参数。整体进步了，最后一题却从 14.3% 掉到了 13.3%。','四题平均损失从 '+fmt(first.loss)+' 降到 '+fmt(round(1).loss)+'。只看正确的 o，概率从 '+percent(run.probs[3][3])+' 降到 '+percent(round(1).f.probs[3][3])+'。',{note:notes.average,step:2})],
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
