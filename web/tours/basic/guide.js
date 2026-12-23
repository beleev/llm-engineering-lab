import { first,round,percent,maxIndex } from './figures.js'
import { vocab,targets } from './model.js'
import { diagrams } from './diagrams.js'
import * as fig from './pictures.js'
import { projections,compactProjections,maskMap,multiplications,multiplication,matrixArithmetic } from './matrices.js'
import { grid,math } from './equations.js'
import { greedySteps,mathFor } from './training.js'
export { greedySteps } from './training.js'

// 四个入口共享同一个顺序。不连续的小数只作为稳定链接，界面显示本章内的序号。
const {w,f}=first
const target=targets[3],initial=f.probs[3],trained=round(20)
const labelAt=t=>vocab[maxIndex(round(t).f.probs[3])]
const generation=greedySteps(trained.w)
const guide={overview:[],data:[],forward:[],backward:[],optim:[]}
function add(scene,id,node,body,lab=Math.floor(id),calculation){
  const visual=typeof body==='string'?diagrams[body]:body
  const calc=calculation??visual.calc??mathFor[scene+'/'+id]
  guide[scene].push({...visual,id,lab,node,calc})
}
const forward=(...args)=>add('forward',...args)
const backward=(...args)=>add('backward',...args)
const optim=(...args)=>add('optim',...args)
function diagram(action,title,hint,draw,result,other={}) {
  return {action,title,hint,draw,result,...other}
}
function product(key,action,title,hint,result) {
  const matrix=multiplications[key]
  return diagram(action,title,hint,(_t,cell)=>multiplication(matrix,cell),result,
    {matrix,calc:(_,cell)=>matrixArithmetic(matrix,cell)})
}

add('overview',1,'start',diagram('从一次猜测开始','读到 hell，模型会接什么？',
  '把 hello 的最后一个字母藏起来。先让模型猜一次，再教它自己写完这个词。',
  fig.cover,'只用 <strong>6 个字母</strong> 和 <strong>一层 Transformer</strong>，走完从读入到生成的全过程。'))
add('data',1,'input',diagram('给字母编号','两个 l，要占几个编号？',
  '每个字母在字典里只有一个编号。训练时按字母查编号，生成时沿相反的方向查回来。',
  fig.alphabet,'两个 <strong>l</strong> 都用编号 2。以后只要改了这一行参数，两处都会受影响。'))
add('data',1.1,'input','tokens',4)
add('data',2,'input','batch')
add('data',3,'input',diagram('四道预测题','最后一道题能看到什么？',
  '从上往下多读一个字母。圆点表示这一题不能偷看的后文，右边的绿色格是正确答案。',
  fig.tasks,'四题能一起算。现在盯住第 4 格的 <strong>l</strong>，看它怎样利用 h、e、l、l 来预测 o。'))

forward(1,'embed',diagram('取出字符向量','Transformer 读到的 l 长什么样？',
  '模型内部有一张可训练的表。拿编号 2 查到三个数，两个 l 取出的完全相同。',
  fig.lookup,'这一行数叫<strong>字符向量</strong>。如果只查这一张表，模型还分不清两个 l 的先后。'))
forward(1.1,'embed','position')
forward(1.2,'embed','shape')
forward(1.3,'norm','block')
forward(2,'norm',diagram('计算尺度','三个数差得远，怎样找共同尺度？',
  '蓝条是正数，橙条是负数。各自平方后都朝右，每一条都计入这一行的尺度。',
  fig.measure,'三个平方取平均，加一个防止除零的小量再开方。每个位置都单独找自己的除数。'))
forward(2.1,'norm','norm')
forward(3,'attention',diagram('三张矩阵','为什么同一份输入要分出 Q、K、V？',
  '每行对应一个字母。归一化后的 X 分别乘三张不同的权重表，三个结果都保留四个位置。',
  projections,'<strong>Q 问要找什么，K 用于匹配，V 提供内容。</strong> 三张权重表在训练中学习，每张都是 3 行 3 列。',
  {compact:compactProjections,calc:()=>math('共用输入 X（归一化后）')+inputTable(f.first.out)+['q','k','v'].map(key=>math(matrixName(key))+
    grid(w['w'+key].map((row,i)=>['W'+key+' 第 '+(i+1)+' 行',row]))+math('计算得到 '+key.toUpperCase())+inputTable(f[key])).join('')}))
function inputTable(matrix){return grid(matrix.map((line,i)=>[['h₁','e₂','l₃','l₄'][i],line,i===3?'out':'']))}
function matrixName(k){return k.toUpperCase()+' = X × W'+k+'　（4 × 3 乘 3 × 3）'}
forward(3.1,'attention',product('q','查询 Q','最后一个 l 怎么算出自己的查询？',
  '看框出的输入行和权重列。三个数一一配对，相乘后相加，得到结果矩阵里框出的那一格。',
  '结果矩阵的每一格都能选。换一列，仍在算同一个字母。换一行，就换了字母。'))
forward(3.2,'attention',product('k','标记 K','前文拿什么来匹配？',
  '这次跟着第 2 行的 e。它用自己的输入乘 Wk，得到一行能和查询比较的标记。',
  '每个位置都生成自己的 <strong>K</strong>。框里是 e 的第一项。深浅表示同一张表内的大小，正负看符号。'))
forward(3.3,'attention',product('v','内容 V','匹配上 e，能从它读到什么？',
  '仍用 e 的同一行输入，换成 Wv。行数没有变，输出的数已经不同了。',
  '<strong>V 是实际要混合的内容。</strong> 记住 e 的第一项是负的，等会儿看它怎么影响结果。'))
forward(3.4,'attention','match')
forward(4,'attention',product('scores','比较 Q 和 K','最后一个 l 和 e 有多匹配？',
  '把 K 横过来，一列就代表一个位置。用 Q 的第 4 行和 e 那列相乘、求和，再除以 √3。',
  '<strong>Q × Kᵀ</strong> 让四个位置两两比较。结果变成四行四列，行是从哪里看，列是看谁。'))
forward(4.1,'attention',diagram('分数转成正数','分数全是负的，怎么分配份额？',
  '最后一行能读所有位置。把这四个分数分别取指数，负数都变成了正数，大小次序保留。',
  fig.scores,'<strong>e 的分数最接近零</strong>，取指数后也最大。接下来还要确保前面的题看不到答案。'))
forward(5,'attention',diagram('因果遮罩','四题一起算，怎样挡住后文？',
  '换到前面三行，取指数前还要先遮掉后文。右上方的分数改成负无穷，取指数后就是零。',
  maskMap,'第 3 行不能读第 4 列。<strong>最后一行四格都能读</strong>，下面来试试撤掉遮挡会怎样。'))
forward(5.1,'attention','mask')
forward(6,'attention','attention')
forward(7,'attention',product('pool','按比例合并','四份内容怎样合成一份？',
  '框住的这行是最后一个 l 的四份权重。用它乘 V 的第一列，沿四个位置分别取一份，再相加。',
  `e 的份额为 <strong>${percent(f.attn[3][1])}</strong>。换 V 的下一列，仍用同一组权重，直到算完三个数。`))
forward(7.1,'attention','value')
forward(7.2,'attention',product('project','注意力输出','读完前文，怎样把信息送回主干？',
  '每行已经合入了前文。再用一张输出权重表 Wo，重新组合这一行里的三个数。',
  '这就是<strong>自注意力分支的输出</strong>。再取回最开始保留的输入。'))
forward(8,'skip',diagram('第一次相加','原来那个 l 还在吗？',
  '上面那条路保留输入，下面那条路送来注意力的结果。在加号处把对应的三项加起来。',
  ()=>fig.residual(1),'这条直达加号的路叫<strong>残差连接</strong>。把得到的新表示 h 再留一份。'))
forward(8.1,'ffn',diagram('各自归一化','读完前文，接下来怎样加工？',
  '对每行的新表示重复刚才的 RMSNorm。注意看每行的除数都不同。',
  ()=>fig.normAgain(false),'下面进入<strong>前馈网络</strong>。同一张表用四次，每个位置独立计算。'))
forward(9,'ffn',product('up','扩成六个数','三个数怎样变成六个？',
  '结果共有六列，每一列对应一种组合方式。这里每列还会加上一个初始值为零的偏置。',
  '这些是<strong>内部的中间值</strong>。它们还没有对应到六个候选字母。'))
forward(9.1,'ffn','ffn')
forward(9.2,'ffn',product('down','压回三个数','怎样回到原来的宽度？',
  '把开关后的六个数配上新权重，每一列合成一个结果。被关掉的项乘任何权重都为零。',
  '压回三个数以后，就能和保留的 h 一项一项相加。'))
forward(9.3,'second',diagram('第二次相加','一层 Transformer 到这里就算完了',
  '加回进入前馈网络之前的 h。上方保留刚才的内容，下方带来加工后的变化。',
  ()=>fig.residual(2),'<strong>自注意力读前文，前馈网络单独加工。</strong> 两次相加后，输入输出同形，还可以直接叠下一层。'))
forward(10,'head',diagram('最后一次归一化','每个位置，准备给字母打分',
  '本例只用一层。把块输出再做一次 RMSNorm，四份表示一起送进输出层。',
  ()=>fig.normAgain(true),'下一张表有六列。<strong>这一次每列对应一个具体的字母。</strong>'))
forward(10.1,'head',product('head','给字母打分','正确答案 o 得了几分？',
  '取最后一个位置的三个数，和输出表里 o 那一列相乘、求和。其余五个候选同样计算。',
  '这些原始分叫 <strong>logits</strong>。分数最高的那个字母，会获得最大的预测概率。'))
forward(10.2,'head',diagram('预测揭晓','读到 hell，模型第一次猜错了',
  '又一次用 softmax 换成百分比。上次分给四个位置，这次分给六个候选字母。',
  ()=>fig.voteBars(initial,'最后一题的六个候选'),
  `模型首选 <b>${labelAt(0)}（${percent(Math.max(...initial))}）</b>，正确的 <strong>o 只有 ${percent(initial[target])}</strong>。接下来找出怎样改变它。`))
forward(11,'second','reach')
forward(12,'cache','cache')

backward(1,'loss','loss')
backward(1.1,'loss','gradient')
backward(2,'head','signals')
backward(2.1,'head','backward')
backward(2.2,'second',diagram('两条路都要走','倒着遇到加号，沿哪条路走？',
  '前向的第二个加号一边接着 h，一边接着前馈输出。倒着走时，两条路都要追，回到 h 再汇合。',
  ()=>fig.shareDiagram('ffn'),'只看第 4 个位置的第一项。两路影响<strong>在共同的输入处相加</strong>，得到 h 的梯度。'))
backward(3,'attention',diagram('取回权重','刚才存下的四个比例派上用场了',
  '求匹配分的梯度，需要用到当时的注意力权重。改一个分数，四个比例都会重新分配。',
  fig.fromCache,'每一项先减去回传量的加权平均，再乘自己的权重。<strong>被遮住的位置权重为零，梯度也为零。</strong>'))
backward(3.1,'attention',diagram('三路汇合','Q、K、V 的影响最后归到哪里？',
  '三张表都用过同一份归一化输入。沿三张表往回算，三份影响可能互相加强，也可能抵消。',
  ()=>fig.shareDiagram('qkv'),'仍看最后一行的第一项。<strong>三路加完</strong>，才能继续穿过最初的归一化。'))
backward(4,'skip',diagram('第一处加号','回到最初的输入 x',
  '注意力的梯度穿过归一化。因为三个数共用一个除数，每一项都要算进这个除数造成的影响。',
  ()=>fig.shareDiagram('attention'),'加上直达的那一份，得到第 4 个位置对 x 的影响。<strong>另一个 l 也用过同一行参数。</strong>'))
backward(5,'embed','merge')
backward(6,'grad','check')

optim(1,'update',diagram('更新一个参数','有了梯度，参数往哪边走？',
  '回到 l 的第一个参数。这里梯度为正，减小一点能让损失下降。看 Adam 第一次把它移到哪里。',
  fig.updateOne,'第一步移动了约一个学习率。<strong>其他参数的梯度大小差很多</strong>，它们应该怎么走？'))
optim(1.1,'update','sgd',2)
optim(1.2,'update','adam')
optim(1.3,'update','moments')
optim(1.4,'update','adam-scale',2)
optim(2,'update',diagram('重新预测','更新了一次，最后一题变好了吗？',
  '把同一条 hell 交给更新后的模型。左图看四道题的平均损失，右图只看猜 o 的概率。',
  fig.oneStep,'<strong>平均损失降了，o 的概率却也降了。</strong> 四题共用参数，一步很难同时照顾好每道题。'))
optim(2.1,'update','clip',3)
optim(2.2,'update','schedule',3)
optim(3,'update',diagram('二十次练习','再练几次，它什么时候开始选 o？',
  '拖动时间轴，看蓝色的平均损失和绿色的 o 概率。每个点都重新经历了前向、反向和 Adam 更新。',
  fig.timeline,t=>`练习了 ${t} 次，o 的概率是 <strong>${percent(round(t).f.probs[3][target])}</strong>，首选是 <strong>${labelAt(t)}</strong>。下面固定用第 20 次的模型。`,
  {slider:[0,20,20,'训练前','第 20 次','选择模型训练轮次'],
   calc:t=>{
     const ticks=Array.from(new Set([0,1,t,20]))
     return grid([['训练轮次',ticks.map(String),'names'],['平均损失',ticks.map(i=>round(i).loss)],
       ['猜 o 的概率',ticks.map(i=>round(i).f.probs[3][target]),'out',percent]],ticks.indexOf(t))
   }}))
optim(4,'write','sample')
for(const [i,{prefix,probs,best,next}] of generation.entries()){
  optim(5+i/10,'write',diagram('生成第 '+(i+1)+' 个字母',`读到 ${prefix}，这次接 ${next}`,
    i===0?'收起训练时的正确答案，现在只给 h。每次取概率最高的字母，写回输入。':'多了一个字母，就用新的前文再计算一次。只读最后一个位置的候选概率。',
    ()=>fig.writing(prefix,probs,next),
    i===3?'只给一个 h，模型自己写出了 <strong>hello</strong>。四个新字母用了四次前向计算。':
    `选择 <strong>${next}</strong>。下一次模型能看见的输入变成了 <strong>${prefix+next}</strong>。`,
    {calc:()=>grid([['候选',vocab,'names'],['概率',probs,'out',percent]],best)}))
}
optim(5.4,'write',diagram('回到第一道问题','从猜错到写对，模型学到了什么？',
  '拖回训练前，再慢慢移到第 20 次。输入一直是 hell，变的是模型里面的参数。',
  fig.finale,t=>t===20?'它记住了 <strong>hello</strong>。要知道它能否写好别的词，还得让它做没练过的题。':
    `现在它首选 <strong>${labelAt(t)}</strong>。移动时间轴，看看其他轮次它会选什么。`,
  {slider:[0,20,20,'训练前','训练后','回看每一轮的预测']}))

export {guide}
export function progressMap(node,scene){
  let parts=scene==='data'?[['input','准备数据'],['attention','算预测'],['loss','找影响'],['write','更新与生成']]:
    scene==='optim'?[['grad','梯度'],['update','更新参数'],['write','逐字生成']]:
      [['embed','输入'],['attention','自注意力'],['ffn','前馈'],['head','预测']]
  if(scene==='backward') parts=[['loss','损失'],['head','输出层'],['attention','Transformer 块'],['embed','输入']]
  const group=scene==='backward'?{grad:'embed',second:'attention',skip:'attention'}:
    {norm:'attention',skip:'attention',second:'ffn',cache:'head'}
  return parts.map(([id,name])=>`<span ${(group[node]??node)===id?'aria-current="step"':''}>${name}</span>`).join('<i>→</i>')
}
