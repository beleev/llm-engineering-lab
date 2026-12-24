import { frame as f, choose } from './frames.js'
import { first,round,percent,fmt } from '../basic/figures.js'
import { greedySteps } from '../basic/training.js'
import { diagrams } from '../basic/diagrams.js'
import { notes, checkpoint, generation } from '../basic/notes.js'
import { cover,tasks,voteBars,updateOne,oneStep,timeline,writing } from '../basic/pictures.js'
import { S,P,U,B,M,C,W,tag,label,title,foot,many,wire,arrow } from './art.js'

const {w,f:run,b}=first
const vector=a=>a.map(x=>fmt(x)).join('，')
function attend() {
  return title('最后一个 l 发出查询 Q')+tag(83,146,149,'l₄ 问',W,U,62,27)+
    many(['h₁','e₂','l₃','l₄'],(s,i)=>{
      const y=67+i*53,weight=run.attn[3][i],color=i===1?S:U
      return wire(158,146,244,y,i===1?S:C,weight*26)+
        tag(297,y,108,'K · '+s,color,i===1?P:B,43)+label(405,y,percent(weight),color,96,22)+
        wire(455,y,539,146,i===1?S:C,weight*26)
    })+tag(593,146,108,'合并 V',W,S,62,23)+foot('线越粗，从这个位置读回的内容越多')
}
function flow() {
  return title('读回的内容怎样影响预测？')+
    many(['读前文','加回原文','逐格加工','给字母打分'],(s,i)=>{
      const x=86+i*163
      return (i?arrow(x-96,126,x-68,126,C,3,7):'')+
        tag(x,126,121,s,i===3?S:U,i===3?P:B,66)+label(x,198,['4 份混合','保留自己','3 → 6 → 3','6 个分数'][i],M,154,22)
    })+foot('取最后一个位置的分数，比较六个字母')
}

export default function basic({training=0}={}) {
  const count=[20,5,1][training], snapshot=round(count)
  const answers=greedySteps(snapshot.w)
  const word='h'+answers.map(r=>r.next).join('')
  return [
    [f('藏起 o','只给一个 h，它能自己写完 hello 吗？','先让它做一道容易的题。给它 hell，看看能不能接出 o。',cover(),
      '模型只认识六个字母。用这一个单词，就能出四道练习题。','这是一层、单头的 Transformer，浏览器里有 138 个可训练参数。训练只用 hello，最后只检验能否记住这个词。',{note:notes.alphabet,night:true}),
     f('拆成四道题','同一个单词，怎么出四道题？','每行只看蓝色的字母。先猜下一个，再揭开右边的答案。',tasks(),
      '前面三个答案是 e、l、l。跟住最后一行，看它怎样猜 o。','每个字母对应一个编号。输入为 h e l l，标签为 e l l o，两者错开一格。遮住未来的位置，四道题就可以一起算。',{note:notes.labels,step:2})],
    [f('区分两个 l','两个 l 长得一样，怎么分清先后？','左边两组蓝条一模一样。各加一份位置信息，右边的绿条就不同了。',diagrams.position.draw(),
      '字母表告诉模型「我是谁」，位置表补上「我在哪」。','查到的 l 都是 ['+vector(w.tok[2])+']。加上各自的位置后，第 3 格变为 ['+vector(run.x[2])+']，第 4 格变为 ['+vector(run.x[3])+']。',{note:notes.position,step:1.1})],
    [f('让最后的 l 提问','最后一个 l，从谁那里读得最多？','把问题和每个位置的标记逐一比较。越匹配，分到的份额越大。',attend(),
      '这次 e 占 '+percent(run.attn[3][1])+'。它贡献最多，但还不能直接决定下一个字母。','同一份归一化输入分别乘三张权重表，得到查询 Q、键 K 和内容 V。最后一个 l 的 Q 是 ['+vector(run.q[3])+']。\n它和各位置的 K 做点积，除以 √3，再用 softmax 分配份额。沿这四份权重混合各自的 V，得到 ['+vector(run.ctx[3])+']。',{note:notes.attention,step:3,
        trace:[['位置','键 K','读回份额'],...['h₁','e₂','l₃','l₄'].map((c,i)=>[c,vector(run.k[i]),percent(run.attn[3][i])])] }),
     f('加工读回的内容','读到了 e，接着怎样选字母？','先把读回的内容加回原来的 l，再让每个位置单独加工，最后把结果投给六个候选。',flow(),
      '从读前文到逐格加工，合起来就是这里的一层 Transformer。','注意力输出先乘 Wo 并走残差连接。前馈网络将每行从 3 维扩到 6 维，经过 ReLU 后压回 3 维，再与原输入相加。最后归一化，乘输出表得到六个分数。',{note:notes.residual,step:7}),
     f('揭开第一次预测','我在等 o，它却猜了 s', '柱子越高，模型越想写这个字母。绿色是正确答案，橙色是它的首选。',voteBars(run.probs[3],'读到 hell 的六种选择'),
      's 得了 '+percent(run.probs[3][5])+'，o 只有 '+percent(run.probs[3][3])+'。得找出哪些参数影响了这次选择。','把六个分数变成总和为 1 的概率。末题损失等于 −ln P(o)，当前为 '+fmt(-Math.log(run.probs[3][3]))+'。四题平均损失为 '+fmt(first.loss)+'。',{note:notes.loss,step:10.2})],
    [f('倒着找原因','把 o 的分数抬高一点，会怎样？','看上排怎么算出错误的大小，再沿下面的箭头把影响传回去。',diagrams.backward.draw(),
      '微调一个数，损失会往哪边变、变多快？这个变化率就是梯度。','四题取平均。末题对 o 分数的梯度为 (P(o) − 1) / 4 = '+fmt(b.ds[3][3])+'，对 s 是 P(s) / 4 = '+fmt(b.ds[3][5])+'。反向传播沿每条路径用链式法则继续回传。',{note:notes.backward,step:1.1}),
     f('回到那两个 l','两个 l 都用过同一行，听哪一个？','沿着两条路回到字母表。两处对同一个参数的影响要加起来。',diagrams.merge.draw(),
      '结果是正的。只看这个参数，把它往小调一点，损失就有望降低。','第一个参数收到 '+fmt(b.dx[2][0],5)+' 和 '+fmt(b.dx[3][0],5)+'，合计 '+fmt(b.grads.tok[2][0],5)+'。可以把原参数各加减一个微小量，比较两次预测来核实。',{note:notes.merge,step:5})],
    [f('改一次参数','知道方向了，该走多远？','只追踪 l 的第一个参数。第一次更新，它向左挪了约 0.04。',updateOne(),
      '模型会对每个参数都做一次更新，再同时重做那四道题。','Adam 记住梯度和梯度平方的移动平均。第一步校正后分别等于 g 和 g²，所以位移是 −0.04 × g / (|g| + 10⁻⁸)。多走几步，过去的梯度就会影响今天的步长。',{note:notes.adam,step:1.2}),
     f('重做原题','改了一次，o 的概率反而降了','左边看四题的平均损失，越低越好。右边单看最后一题，越高越好。',oneStep(),
      '四题共用参数。整体进步了，最后一题却从 14.3% 掉到了 13.3%。','四题平均损失从 '+fmt(first.loss)+' 降到 '+fmt(round(1).loss)+'。只看正确的 o，概率从 '+percent(run.probs[3][3])+' 降到 '+percent(round(1).f.probs[3][3])+'。',{note:notes.average,step:2})],
    [f('挑选练习次数','练过几次后，敢只给它一个 h 吗？','蓝线是平均损失，绿线是猜 o 的概率。选一个时刻，让当时的模型接着写。',timeline(count),
      '第 '+count+' 次，给它 hell 时，猜 o 的概率是 '+percent(snapshot.f.probs[3][3])+'。现在收起正确答案。','每个时刻都保留当时的权重和 Adam 状态。下面四次只做前向计算，每次把概率最高的字母写回输入，不再更新参数。',{note:checkpoint(count,snapshot),step:3,preset:count,choice:choose('training','用哪一次的模型','20 次','5 次','1 次')}),
     ...answers.map((answer,i)=>{
       const {prefix,probs,best,next}=answer
       return f(i?'再写一个字母':'只给它 h','读到 '+prefix+'，它接了 '+next,
       '第 '+count+' 次练习后的模型。蓝色是已有的输入，绿色是它刚选中的字母。',writing(prefix,probs,next),
       i===3?(word==='hello'?'它自己写完了 hello。要让它看懂一张雨天照片，输入还得换个办法。':'它写出了 '+word+'。最早的偏差也会留在输入里。回到选择次数那一步，试试 20 次。'):
       '接下来只把 '+prefix+next+' 交给它。前面选错了，这里也不会偷偷改回来。',
       '此时 P('+next+' | '+prefix+') = '+percent(probs[best])+'。每个字母都要重新计算。这里采用贪心生成，只检查记忆单个训练样本的效果。',{note:generation(answer,i),step:count===20?5+i/10:3,preset:count===20?undefined:count})
     })]
  ]
}
