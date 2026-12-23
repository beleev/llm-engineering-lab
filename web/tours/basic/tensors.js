import { first, input, fmt, percent } from './figures.js'
import { vocab } from './model.js'

// 在同一条样本的初始前向中切换视角。保留列的语义，避免把 H 和 V 当成同一个 6。
const f=first.f
const names=[...input].map((c,i)=>`${i+1}·${c}`)
const axes={
  D:{name:'每个位置的特征',teaching:3,course:64},
  T:{name:'被查看的位置',teaching:4,course:64},
  H:{name:'前馈层内部的单元',teaching:6,course:128},
  V:{name:'字典候选字母',teaching:6,course:65},
}
export const matrices=[
  ['输入','D',f.x,'一个字母一行。两个 l 用相同的字符向量，加上了不同的位置向量。'],
  ['归一化','D',f.first.out,'每行独立做除法，三个数共用同一个均方根。'],
  ['Q','D',f.q,'每行的问题向量有 3 个数。拿它去和每一行的 K 比较。'],
  ['K','D',f.k,'每一行的 K 都可以和某个位置的 Q 做点积。'],
  ['V','D',f.v,'自注意力中的 V 表示各位置提供的内容。这张表每行有 D 个数。'],
  ['匹配分','T',f.scores,'一个 Q 和四个 K 分别打分。每列从一个特征变成了一个位置。'],
  ['遮挡','T',f.masked,'对角线上方是还没有读到的位置。这些格子的分数改成负无穷。'],
  ['权重','T',f.attn,'每行加起来为 100%。右上角的 0 同时阻断了反向传播中的对应路径。'],
  ['合并','D',f.ctx,'权重的四列和 V 的四行对应。按权重求和后，留下 V 的三列。'],
  ['相加','D',f.h,'输出矩阵把合并结果变回主干能接收的形状，和原输入逐格相加。'],
  ['前馈','H',f.active,'负数被截到 0。这里的六列是六个隐藏单元，每列都没有固定的字母含义。'],
  ['块输出','D',f.block,'前馈层压回三列，再加上直达的输入。下一个块可以直接接收这张表。'],
  ['词表','V',f.logits,'每列对应一种可能的下一个字母。这六个候选和前馈层的六个隐藏单元含义不同。'],
]
export const startMatrix=[0,1,2,5,6,7,8,9,10,12,11,7]
export function tensorTable(index,row) {
  const [,axis,matrix,note]=matrices[index]
  const {name,course,teaching}=axes[axis]
  const labels=axis==='V'?vocab:axis==='T'?names:matrix[0].map((_,j)=>axis+(j+1))
  const values=matrix.map((items,i)=>
    `<tr class="${row===i?'picked':''}"><th scope="row">${names[i]}</th>${items.map(value=>{
      const alpha=Number.isFinite(value)?Math.min(.36,.05+.25*Math.abs(value)):0
      return `<td style="--hue:${value<0?'213 133 36':'50 102 209'};--mix:${alpha}">${index===7?percent(value):fmt(value,2)}</td>`
    }).join('')}</tr>`).join('')
  return `<div class="views">${matrices.map(([name],n)=>
    `<button data-matrix="${n}" aria-pressed="${n===index}">${name}</button>`).join('')}</div>
    <div class="axis"><strong>[B, T, ${axis}] = [1, 4, ${teaching}]</strong>　课程默认 [32, 64, ${course}]</div>
    <p>一段 hell 占一张表。四行对应四个位置，${teaching} 列对应${name}。</p>
    <table><thead><tr><th>位置</th>${labels.map(x=>`<th scope="col">${x}</th>`).join('')}</tr></thead>
    <tbody>${values}</tbody></table><p class="insight">${note}</p>`
}
