import { trial, updateComparison } from './experiments.js'
import { vocab, rate, targets, distribution, sample } from './model.js'
import { lesson, variants, input, first, round, fmt, percent, maxIndex, choose, button, letters, formula, vector, stack, bars } from './figures.js'

const lastProb = state => state.f.probs.at(-1)[targets.at(-1)]
const candidates = k => choose('k',k,[[1,'只取第 1'],[3,'前 3 个'],[6,'全部']], '候选')

function curve(n,mode) {
  const x=i=>16+17*i
  const y=i=>140-68*trial(mode)[i].loss
  const base=Array.from({length:n+1},(_,i)=>x(i)+','+(140-68*round(i).loss)).join(' ')
  const path=Array.from({length:n+1},(_,i)=>`${x(i)},${y(i)}`).join(' ')
  return `<svg viewBox="0 0 376 174" role="img" aria-label="到第 ${n} 次练习的平均损失">
    <path d="M16 140H356 M16 72H356 M16 4H356" stroke="#bacde0" stroke-dasharray="4 4"/>
    <polygon points="16,140 ${path} ${x(n)},140" fill="#4178ef" opacity=".09"/>
    <polyline points="${base}" fill="none" stroke="#d28527" stroke-dasharray="5 4" stroke-width="3"/>
    <polyline points="${path}" fill="none" stroke="#315fd4" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="${x(n)}" cy="${y(n)}" r="6" fill="#315fd4"/>
    ${[0,5,10,15,20].map(t=>`<text x="${x(t)}" y="161" text-anchor="middle">${t}</text>`).join('')}
    </svg>`
}

export function generate(state,draw) {
  const {word='h',k=1}=state
  return word + sample(distribution(round(20).w,word,1,k),draw)
}

export const optim = [
  variants(
    ['跟踪一个参数',lesson('梯度算完了，参数往哪边改？','跟踪字母 l 的第一个数。切换训练轮次，观察它的改变量。','adam',
    'Adam 维护梯度和梯度平方的滑动平均，分别记作 m 和 v，衰减系数为 0.9 和 0.999。分别除以各自的校正因子 1−βᵗ，得到 m̂ 和 v̂。新参数等于旧参数减去学习率乘以校正后的 m̂ / (√v̂ + 10⁻⁸)。本例学习率固定为 0.04，不做裁剪或权重衰减。',({t=1})=>{
      const before=round(t-1), after=round(t)
      const g=before.b.grads.tok[2][0], old=before.w.tok[2][0], value=after.w.tok[2][0]
      const m=after.m.tok[2][0]/(1-.9**t), size=Math.sqrt(after.v.tok[2][0]/(1-.999**t))
      return [choose('t',t,[[1,'第 1 次'],[2,'第 2 次'],[6,'第 6 次']])+
        `<div class="audit"><div><span>本次梯度</span><b>${fmt(g,4)}</b></div>
        <div><span>累积方向 m̂</span><b>${fmt(m,4)}</b></div>
        <div><span>累积大小 √v̂</span><b>${fmt(size,4)}</b></div>
        <div class="ok"><span>应减去的量</span><b>${fmt(old-value,4)}</b></div></div>`+
        formula(`${fmt(old,4)} − ${rate} × (${fmt(m,4)} ÷ ${fmt(size,4)}) ≈ <em>${fmt(value,4)}</em>`),
        t===6?'本次梯度已经变负，但累积方向仍为正。以前的梯度还在影响这次更新。':'把梯度的方向和大小分开积累，再决定走多远。这种更新方法叫 Adam。']
    })],
    ['对比两种更新',lesson('相差几百倍的梯度，各走多远？','固定学习率 0.04。用完全一样的两个梯度，换一次更新方法。','adam',
      '取字符 l 的第一个参数和输出表中第一行的 h 列。SGD 直接减去学习率乘以梯度。Adam 第一步经过偏置修正后，一阶矩等于梯度，二阶矩等于梯度平方。非零梯度除以自己的绝对值加稳定项后接近 ±1，之后会受历史梯度影响。',({method=0})=>{
        const pair=updateComparison()
        const magnitude=pair.map(x=>Math.abs(method?x.adam:x.sgd))
        const ratio=magnitude[0]/magnitude[1]
        return [choose('method',method,[[0,'SGD'],[1,'Adam 第一步']])+
          `<div class="strides">${pair.map((x,j)=>
            `<div><span>${j?'输出表':'字符表'}</span><span>梯度 ${fmt(x.g,5)}</span>
              <i><u style="width:${100*magnitude[j]/rate}%"></u></i><strong>改动 ${fmt(magnitude[j],5)}</strong></div>`
          ).join('')}</div>`,
          `两者的步长比约为 <b>${fmt(ratio,1)} ∶ 1</b>。${method?'各自除以梯度尺度后，第一步都接近学习率。':'统一乘学习率，小梯度的参数几乎没动。'}`]
      })],
  ),
  lesson('更新一次，每题都会变好吗？','用同一组题再预测一次。点「更新后」，对比最后一列和平均损失。','loop',
    '一次更新会同时修改模型里许多共享参数，目标是减小四个位置的平均损失。即使平均损失下降，某一道题的概率也可能下降。这里每列都显示正确字母的概率。',({updated=0})=>{
      const state=round(updated)
      const answers=s=>targets.map((y,i)=>s.f.probs[i][y])
      return [choose('updated',updated,[[0,'更新前'],[1,'更新后']])+stack(
        vector('正确答案',Array.from('ello'),3,'plain',v=>v),vector('原概率',answers(first),3,'',percent),
        vector('当前概率',answers(state),3,'green',percent),
        formula(`平均损失　${fmt(first.loss)} → <b>${fmt(state.loss)}</b>`)),
      updated?`整体变好，但最后一题从 ${percent(lastProb(first))} 降到了 ${percent(lastProb(state))}。`:'第一次更新前，最后一题的正确答案是 o。']
    }),
  lesson('同样练 20 次，开关越多越好吗？','固定初始参数与训练数据，每次只改一个条件。橙色虚线是默认的 Adam。','schedule',
    '默认学习率为 0.04。裁剪在全局梯度范数超过 1 时等比缩小所有梯度。AdamW 对二维表解耦衰减，系数 0.1。余弦方案用前两步预热，随后降到 0.004。这里只比较一个词上的训练损失。课程 README 的 2000 步实验同时改了多项设置，报告的是验证损失，不能用来单独归因。',({n=20,mode=0})=>{
      const state=trial(mode)[n]
      const what=[
        '选一个开关，观察训练曲线会从哪一步开始分开。',
        '裁剪只限制总梯度的大小。超过阈值时，各个分量按同一比例缩小。',
        'AdamW 额外把二维权重往零拉，偏置和归一化增益保持原规则。',
        '学习率先升后降。短训练里，越到后面参数改动越小。'
      ][mode]
      return [choose('mode',mode,[[0,'默认'],[1,'裁剪'],[2,'AdamW'],[3,'余弦']])+
        `<div class="chart">${curve(n,mode)}<div><span>默认损失</span><strong>${fmt(round(n).loss)}</strong>
        <span>本次损失</span><b>${fmt(state.loss)}</b><span>学习率</span><em>${n?fmt(state.lr,4):'—'}</em></div></div>`+
        choose('n',n,[0,1,5,10,20],'练习次数'),what]
    }),
  lesson('每次都选概率最高的字母吗？','用练了 20 次的模型续写 hell。改一改温度和候选数量。','sample',
    '把最后一行的原始分数除以温度，再只保留最高的 k 项（Top-k），重新算概率。温度低会拉大差异，温度高会缩小差异。只留一个候选就是贪心选择。这里的分数没有并列第一。',({temp=1,k=6})=>{
      const p=distribution(round(20).w,input,temp,k)
      return [choose('temp',temp,[[.5,'0.5'],[1,'1'],[2,'2']],'温度')+bars(p)+candidates(k),
        k===1?'只剩 o 一个候选。温度怎么变，都只能选它。':`在 ${k} 个候选里，<b>o</b> 的概率是 <em>${percent(p[3])}</em>，其他字母也有机会被选中。`]
    }),
  lesson('为什么训练能并行，生成要等？','切换到训练，对比同一条 hello 在两种任务里能提前知道哪些字母。','sample',
    '训练时整段输入已知，因果遮罩限制每一行能读的范围，一次前向就能让 4 行同时算出预测。生成时只把最后一行分布拿来选字母，下一行需要等它选完才能计算。每次把最新的前文送回同一模型。这个实验用 20 轮后的权重，温度为 1，最多看最近 4 个字符。',({word='h',k=1,parallel=0})=>{
      const done=word.length===5
      const p=distribution(round(20).w,word,1,k), best=maxIndex(p)
      const switcher=choose('parallel',parallel,[[1,'训练 · 已知全文'],[0,'生成 · 只给 h']])
      if (parallel) {
        const rows=[...input].map((_,i)=>`<div>${letters(input.slice(0,i+1)+'·'.repeat(3-i))}
          <span>→</span><b>${vocab[targets[i]]}</b></div>`).join('')
        return [switcher+`<div class="packed">${rows}</div>`+formula('一次前向，四行同时算'),
          '训练用真实前文。就算第一题猜错，第二题拿到的依然是 he。']
      }
      return [switcher+`<div class="writing">${letters(word+'·'.repeat(5-word.length),word.length-1,'written')}</div>`+
        (done?formula(word==='hello'?'和训练词 hello 完全一致':'训练词是 hello，随机抽取可能写出别的结果'):
          formula(`读到 <b>${word}</b>　首选 <em>${vocab[best]}</em>　${percent(p[best])}`))+
        (done?'':candidates(k))+button(done?'restart':'generate',0,done?'从 h 重新开始':'生成一个字母',undefined,'action'),
      done?'生成四个字母，做了四次前向。切到训练看看同样四题要算几次。':
        `已做 ${word.length-1} 次前向。${word.length===1?'得先选出第 2 个字母，才有下一步的输入。':`刚写下的 ${word.at(-1)} 现在是输入的一部分。`}`]
    }),
]
