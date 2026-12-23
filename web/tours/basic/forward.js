import { stackProbe, recoverAttention } from './experiments.js'
import { forward, normalize, dot, targets, text } from './model.js'
import { lesson, first, input, fmt, percent, vector, stack, positions, choose, button, dimension, formula, bars } from './figures.js'

const {w,f} = first
const headings = [...input].map((c,i)=>`${i+1}·${c}`)
const short = v => fmt(v,2)
const product = (a,b) => a.map((v,i)=>short(v)+' × '+short(b[i])).join(' ＋ ')

function scores(i,j) {
  const grid=`<div class="matrix"><small>读 ↓</small>${headings.map(x=>`<small>${x}</small>`).join('')}
    ${f.scores.map((row,r)=>`<small>${headings[r]}</small>`+row.map((v,c)=>
      button('cell',r*4+c,short(v),r===i && c===j,r===i?'lit':'')).join('')).join('')}</div>`
  return `<div class="twins">${grid}<div class="calculation">${stack(
    vector(`第 ${i+1} 行 Q`,f.q[i]),vector(`第 ${j+1} 列 K`,f.k[j],-1,'gold'),
    vector('逐项相乘',f.q[i].map((v,k)=>v*f.k[j][k]),-1,'green'))}
    ${formula(`${fmt(dot(f.q[i],f.k[j]))} ÷ √3 ≈ <em>${fmt(f.scores[i][j])}</em>`)}</div></div>`
}

function maskTest(causal) {
  return `<div class="compare">${['hell','help'].map(word=>{
    const result=forward(w,word,causal)
    return `<div><b>原文 ${word}</b><div class="letters">${[...word].map((c,j)=>
      `<b class="tile ${j===3?(causal?'hidden':'future'):''}">${c}</b>`).join('')}</div>
      <span>读到 hel 时猜 l 的概率</span><strong>${percent(result.probs[2][2])}</strong></div>`
  }).join('')}</div>`
}

export const forwardSteps = [
  lesson('两个 l，模型怎么分得清？','Transformer 先把每个位置写成 3 个数。切换两个 l，哪行没变？','embed',
    '每个字符编号选中词表的一行，每个位置另查一张表。把两行对应的数字相加，得到这个位置的向量。输入编号 [1, 4] 变成 [1, 4, 3]，即一条样本、四个位置、每个位置三个数。以下都从训练前的同一组参数开始。',({i})=>[
      positions(i)+stack(vector(`字符 ${input[i]}`,w.tok[f.ids[i]]),
        vector(`＋ 位置 ${i+1}`,w.pos[i],-1,'gold'),vector('＝ 输入',f.x[i],-1,'green')),
      `两个 <b>l</b> 共用一行字符向量。加上各自的位置向量后，模型就能分清它们。`
    ]),
  lesson('输入放大三倍，后面也会变三倍吗？','固定一个位置，只改变输入的整体尺度。观察除数和最后一行。','norm',
    '这一步叫 RMSNorm。把三个数分别平方、求平均，加 0.00001 后开方，得到这一行的尺度。除完再乘上可训练的增益，初始为 1。Pre-LN 表示进入注意力和前馈网络前都做归一化。直达残差加号的那条路保留原输入。',({i,scale=1})=>{
      const x=f.x[i].map(v=>v*scale)
      const norm=normalize([x],w.norm1)
      return [positions(i)+choose('scale',scale,[[1,'原输入'],[3,'整行 × 3']])+
        stack(vector('输入',x),vector('逐项平方',x.map(v=>v*v),-1,'gold'),
          formula(`平方的平均值加 0.00001，再开方 ≈ <b>${fmt(norm.rms[0])}</b>`),
          vector(`÷ ${fmt(norm.rms[0])}`,norm.out[0],-1,'green')),
        scale===3?'输入和除数几乎等比例放大，最后一行几乎不变。这一步叫 RMSNorm。':'三个数共用同一个除数。后面求梯度时，改变任意一个数都会影响整行。']
    }),
  lesson('同一个字母，怎样读前文？','点三种用途，看看同一行输入分别乘上了哪些数。','qkv',
    '将归一化后的向量分别乘上三张 3 × 3 权重表，得到 Query、Key 和 Value。Q 与别处的 K 做匹配，匹配结果决定从各处的 V 取多少信息。图中展示输出第一个数的计算，另外两列做法相同。三组结果的形状都是 [1, 4, 3]。',({i,kind=0})=>{
      const name=['Q','K','V'][kind], weights=[w.wq,w.wk,w.wv][kind].map(row=>row[0])
      const result=[f.q,f.k,f.v][kind][i]
      return [positions(i)+choose('kind',kind,[[0,'想找什么 Q'],[1,'如何匹配 K'],[2,'提供什么 V']])+
        stack(vector('同一行输入',f.first.out[i]),vector(`${name} 表第 1 列`,weights,-1,'gold'),
          formula(`${product(f.first.out[i],weights)} ≈ <b>${fmt(result[0])}</b>`),
          vector(`算出 ${name}`,result,0,'green')),
        ['<b>Q</b> 带着当前位置的问题，去和各个位置的 K 比较。','<b>K</b> 用来和提问位置的 Q 匹配，决定这个位置能分到多少权重。','<b>V</b> 是实际传递的内容。下一步先用 Q 和 K 算匹配分。'][kind]]
    }),
  lesson('当前位置和谁更匹配？','点一个格子。行是发问的位置，列是被查看的位置。','scores',
    '每个 Q 都和 4 个 K 做点积，得到 4 × 4 个分数。点积是三个对应乘积的和，除以 √3 控制数值尺度。Q 与 K 不共用权重，换一下行列，得分往往会变。形状从 [1, 4, 3] 变成 [1, 4, 4]。',({i,j=1})=>[
      scores(i,j),`位置 <b>${i+1}</b> 看位置 <b>${j+1}</b> 的匹配分是 <em>${fmt(f.scores[i][j])}</em>。${j>i?'它还没读到这里，下一步要遮住。':'分数越高，稍后能分到的权重越大。'}`
    ]),
  lesson('还没读到的字母会泄露答案吗？','固定在第 3 个位置。只换最后一个字母，再试试取消遮挡。','mask',
    '训练时整段文字一起送入模型。给第 i 行的第 j 列打分时，若 j 大于 i，就把分数改成负无穷。这叫因果遮罩。对照实验只改变第 4 个字符和遮罩开关，不改参数。后续步骤始终使用有遮罩的 hell。',({mask=1})=>[
      choose('mask',mask,[[1,'遮住后文'],[0,'取消遮挡']])+maskTest(Boolean(mask)),
      mask ? '最后一格被遮住。两边读到的都是 <b>hel</b>，预测完全相同。' : '前面三个字母没变，概率却变了。模型提前看到了第 4 个字母。'
    ]),
  lesson('怎么把匹配分变成占比？','只给已经读到的位置分配份额。点不同位置，看看哪些格子是零。','weights',
    '将遮挡后的每个分数取指数，再除以这一行的指数和，得到注意力权重。这个运算叫 softmax，负无穷取指数等于 0。实现时整行减去最大值，避免指数过大，比例不变。',({i})=>{
      const a=f.attn[i]
      return [positions(i)+stack(vector('查看位置',headings,-1,'plain',x=>x),vector('遮挡后',f.masked[i],-1,'',short),
        vector('分到的份额',a,-1,'green',percent))+
        `<div class="shares">${a.map((v,j)=>v?`<i style="width:${v*100}%">${j+1}·${input[j]}</i>`:'').join('')}</div>`,
      `第 ${i+1} 行能读 ${i+1} 个位置，权重之和为 <em>100%</em>。${i===3?'最后一行能读全部四个字母。':'右边的 −∞ 对应 0%。'}`]
    }),
  lesson('每个位置实际贡献了多少？','选一个数，按上一页的份额把四个位置提供的内容加起来。','context',
    '注意力权重乘上 V，形状从 [1, 4, 4] 回到 [1, 4, 3]。每个输出分量都取 V 的同一列，用相同的四个权重做加权求和。前向时保存 Q、K、V 和这张权重表，反向时还会用到。',({i,d})=>{
      const column=f.v.map(row=>row[d]), a=f.attn[i]
      return [positions(i)+dimension(d)+stack(vector('权重',a,-1,'',percent),
        vector('各处的 V',column,-1,'gold',short),vector('逐项相乘',column.map((v,j)=>v*a[j]),-1,'',short),
        vector('合并结果',f.ctx[i],d,'green')),
      `把四项贡献相加，得到合并结果的第 ${d+1} 个数 <em>${fmt(f.ctx[i][d])}</em>。`]
    }),
  lesson('读完前文，原来的信息还在吗？','试着拿掉原来的输入，再把它加回来。','skip',
    '先让合并结果乘上输出矩阵 Wo，得到注意力分支。另一条路把最初的输入直接送到加号，两路逐项相加，这叫残差连接。这样即使新信息接近 0，原信息也有一条直达的路径。后续使用两路相加的结果。',({i,skip=1})=>[
      positions(i)+choose('skip',skip,[[0,'只留新信息'],[1,'加回原输入']])+
      stack(vector('合并结果',f.ctx[i]),vector('乘 Wo 后',f.projected[i]),
        vector('＋ 原输入',skip?f.x[i]:[0,0,0],-1,'gold'),vector('＝ 输出',skip?f.h[i]:f.projected[i],-1,'green')),
      skip ? '原输入走了一条直达的路。反向求导时，也要算上这条路。' : '拿掉直达的路，就只剩从前文读出来的新信息。'
    ]),
  lesson('每个位置怎样加工自己的信息？','先扩成 6 个数，负数归零，再压回 3 个。点开关对比中间一行。','mlp',
    '每个位置独立经过一次 RMSNorm、两层线性变换和一次 ReLU。ReLU 对每个数取 max(0, x)，让两层线性变换能表达非线性关系。最后把压回的三个数加到上一步输出，形成第二次残差连接。',({i,relu=1})=>[
      positions(i)+choose('relu',relu,[[0,'查看负数'],[1,'负数归零']])+
      stack(vector('归一化后',f.second.out[i]),vector('扩成 6 个',f.up[i],-1,'gold',short),
        ...(relu?[vector('负数归零',f.active[i],-1,'',short),vector('压回 3 个',f.down[i]),vector('加回原值',f.block[i],-1,'green')]:[])),
      relu ? '每个位置都用同样的两张表加工自己。这一段叫前馈网络（MLP）。' : '带负号的数会被截成 0。点「负数归零」看哪些数能传下去。'
    ]),
  lesson('怎样从 3 个数猜出字母？','切换位置，看看模型给正确答案（绿色）分了多少概率。','head',
    '最后一次 RMSNorm 后，每行乘一张 3 × 6 的输出表，为字典里的每个字母打分。这些原始分叫 logits，形状为 [1, 4, 6]。在字母这一维做 softmax 得到预测概率。训练同时检查四行，生成只读最后一行。',({i})=>[
      positions(i)+stack(vector('归一化后',f.final.out[i]),vector('六个分数',f.logits[i],-1,'',short))+
      bars(f.probs[i],targets[i]),
      `读到 <b>${text.slice(0,i+1)}</b> 要猜 <em>${text[i+1]}</em>，模型给它的概率是 <em>${percent(f.probs[i][targets[i]])}</em>。`
    ]),

  lesson('再接一层，能多读到哪个字母？','只把第 2 个 e 换成 p。观察第 4 个位置的预测会不会变。','stack',
    '每个 Transformer 块接收 [1,4,3]，两次残差相加后仍输出 [1,4,3]，所以能直接串起来。第二层用另一套固定权重。课程默认让每个位置读到全部前文。这里再限制每层只看自己和前一格，L 层最多覆盖 1 + L × (窗口宽度 − 1) 个位置，且不超过已有前文。图里亮起的格子表示存在路径。',({layers=1,span=2})=>{
      const visible=Math.min(4,1+layers*(span-1))
      const lines=['hell','hpll'].map(word=>{
        const {prob}=stackProbe(word,layers,span)
        return `<div class="reach"><div>${[...word].map((c,j)=>
          `<b class="${4-j<=visible?'seen':''} ${j===1?'changed':''}">${c}</b>`).join('')}</div>
          <span>→ 猜 o</span><strong>${fmt(prob*100,2)}%</strong></div>`
      }).join('')
      return [choose('span',span,[[2,'只看两格'],[4,'看全部前文']],'每层')+
        choose('layers',layers,[[1,'一层'],[2,'两层']],'模型')+
        `<div class="probe">${lines}</div>`+
        formula(`输入 4 × 3　→　${layers} 层　→　输出 4 × 3`),
        visible===2?'末位只能看两个 l，换掉 e 也没影响。试着接上第二层。':span===2?
          '第 2 格先传到第 3 格，再传到第 4 格。末位多看了一格，每层输出的大小没变。':
          '全注意力第一层就能看到第 2 格。堆叠更多层能再加工信息，能读的范围已覆盖整段。']
    }),
  lesson('算完预测，哪些数还不能丢？','试着删掉注意力权重。预测已经算完，反向还能继续吗？','cache',
    '前向把输出交给下一层，把反向还要用的中间值放进 cache。这里单独检查 softmax 反向。给定上游传回的 da，只要保存权重 a，就能算出 a × (da − Σ a·da)，无需保存原分数。若 a 也丢了，可以用保存的 Q 和 K 重算一行，再做因果遮挡和 softmax。',({i,cacheMode=0})=>{
      const {attn,grad}=recoverAttention(i,cacheMode)
      const blank=Array(4).fill('—')
      return [positions(i)+choose('cacheMode',cacheMode,[[0,'只丢分数'],[1,'再丢权重'],[2,'用 Q、K 重算']])+
        stack(vector('权重 a',attn??blank,-1,'',attn?percent:x=>x),
          vector('传回的量',first.b.da[i],-1,'gold',short),
          vector('分数梯度',grad??blank,-1,grad?'green':'faded',grad?short:x=>x)),
        !attn?'最后的预测还在，反向却缺了每格的权重。用保存的 Q、K 再算一次试试。':
        cacheMode===2?'梯度和「只丢分数」完全相同。少存一行权重，代价是重算一次匹配和归一化。':
        '匹配分丢了也能求导。前向额外返回的 cache 里，保留了这行权重。']
    }),
]
