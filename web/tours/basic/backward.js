import { headContributions, normCheck, overwrittenUpdate } from './experiments.js'
import { targets, text, vocab, dot, difference } from './model.js'
import { lesson, variants, first, round, input, fmt, percent, vector, stack, positions, choose, bars, dimension, formula, losses } from './figures.js'

const {f,w,b,loss} = first
const correct = targets.map((y,i)=>f.probs[i][y])
const cost = losses(f)
const four = v => fmt(v,4)
const columns = [...input].map((c,i)=>`${i+1}·${c}`)
const leak = missing => choose('missing',missing,[[0,'两处相加'],[1,'漏掉位置 3']])

export const backward = [
  lesson('猜得有多差，怎么算？','四道题各看一次正确答案的概率。点一题，找出哪题扣分最多。','loss',
    '一题的交叉熵损失等于正确字母概率的负自然对数。概率越接近 1，损失越接近 0。四题取平均得到本次训练损失。这里回到第一轮训练之前，使用上一章算出的同一组预测。',({i})=>[
      positions(i)+stack(vector('正确答案',text.slice(1).split(''),i,'plain',x=>x),
        vector('猜中概率',correct,i,'',percent),vector('每题损失',cost,i,'gold'),
        formula(`−ln(${fmt(correct[i])}) ≈ <b>${fmt(cost[i])}</b>`)),
      `这题要猜 <em>${text[i+1]}</em>。四题的损失加起来除以 4，得到 <b>${fmt(loss)}</b>。`
    ]),
  variants(
    ['分数的梯度',lesson('哪个字母的分数应该提高？','点任意一根柱子。绿色标出这道题的正确字母。','gradient',
    '对每个原始分数求平均损失的导数，得到梯度。正确字母用概率减 1，其他字母减 0，再除以四个位置。负梯度表示单独提高这项分数会降低损失。真正更新的是所有位置共用的参数。',({i,letter=targets[i]})=>{
      const g=b.ds[i][letter], y=Number(letter===targets[i])
      return [positions(i)+bars(f.probs[i],targets[i],letter)+formula(
        `${vocab[letter]}　(${fmt(f.probs[i][letter])} − ${y}) ÷ 4 ≈ <b>${four(g)}</b>`),
      `第 ${i+1} 题的答案是 <em>${text[i+1]}</em>。${vocab[letter]} 的梯度为${g<0?'负，提高':'正，降低'}它的分数能让这题的损失变小。`]
    })],
    ['输出层',lesson('所有位置共用的权重，听哪一题的？','选输出表的一行，追踪给字母 o 打分的那个权重。每列是一道题。','readout',
      '输出是隐藏向量与权重的矩阵乘积。输出权重表的梯度 dW = xᵀ × dlogits。这里选定输出字母 o，前向存下的 x 是末尾归一化的结果。先将每个位置的输入分量乘以该位置传回的分数梯度，再把四项加起来。',({d})=>{
        const o=vocab.indexOf('o'), parts=headContributions(o,d)
        return [dimension(d)+stack(
          vector('存下的输入',f.final.out.map(row=>row[d])),
          vector('× o 的梯度',b.ds.map(row=>row[o]),-1,'gold',four),
          vector('每题贡献',parts,-1,'green',four)),
        `四题相加得到 <em>${four(b.grads.head[d][o])}</em>。同一个权重在四处打过分，每处都要算。`]
      })],
    ['前馈与残差',lesson('从输出层回来，怎么穿过前馈网络？','末尾投影和归一化已把每个位置的 6 个分数梯度变回 3 个数。','mlpGrad',
      '输出层先算 dlogits × Wᵀ，再通过末尾 RMSNorm。接下来沿第二次残差连接反向走，直达支路把梯度原样送回，前馈支路依次经过第二层线性变换、ReLU、第一层线性变换和归一化。若 ReLU 输入为负，对应通路传回 0。',({i})=>[
        positions(i)+stack(vector('直达分支',b.dBlock[i]),vector('＋ 前馈分支',b.mlp[i],-1,'gold'),
          vector('传回注意力',b.dh[i],-1,'green')),
        '两路相加，得到传给前一处加号的梯度。下一步继续往回，看看哪几个字母参与了计算。'
      ])],
  ),
  variants(
    ['权重怎样传回',lesson('前向存下的权重有什么用？','看看第 3 行的最后一格。被遮住的位置，会收到这条路传回的信号吗？','softmax',
    '设前向保存的注意力权重为 a，传回来的梯度为 da。先算出 da 的加权平均值，再用每个 a 乘上对应的差，得到缩放后匹配分的梯度。代码继续乘 1/√3，传回到未缩放的点积。',({i})=>{
      const mean=dot(f.attn[i],b.da[i])
      return [positions(i)+stack(vector('位置',columns,-1,'plain',x=>x),
        vector('保存的权重',f.attn[i],-1,'',percent),
        vector('传回的量',b.da[i],-1,'gold',four),
        vector('分数梯度',b.dScore[i],-1,'green',four)),
      `每格用权重乘以「传回的量 − 加权平均 ${four(mean)}」。${i===3?'这一行能看见所有位置。':'权重为 0 的格子，梯度也为 0。'}`]
    })],
    ['Q、K、V 三路汇合',lesson('同一行被用了三次，漏一路会怎样？','点一个位置，再暂时去掉 V 这条路。比较最后一行的三个数。','paths',
      '同一个归一化向量同时乘上 Wq、Wk、Wv。每条分支通过各自的矩阵转置传回一份输入梯度。计算图上，同一输入对最终损失的影响必须沿所有路径求和。这里单独试验少算一路的结果，后续仍用完整梯度。',({i,drop=0})=>{
        const [q,k,v]=b.paths.map(t=>t[i])
        const total=drop?q.map((z,j)=>z+k[j]):b.combined[i]
        return [positions(i)+choose('drop',drop,[[0,'三路相加'],[1,'漏掉 V']])+stack(
          vector('从 Q 回来',q),vector('从 K 回来',k),vector('从 V 回来',v,-1,drop?'faded':'gold'),
          vector('传给归一化',total,-1,'green')),
          drop?'形状还是 3 个数，值却变了。只检查形状找不到这个错误。':'这三路回到同一个输入，相加后才能交给第一次归一化。']
      })],
  ),
  variants(
    ['两条残差路径',lesson('两条路传回来的量怎么算？','输入既直达加号，也参与了注意力计算。切换开关，看看少一条路会差多少。','split',
    '前向算 h = x + attention(norm(x))。反向时，加号把上游梯度分给两条路。直达分支保持原值，另一支经过注意力和归一化的反向计算。两路最终都影响 x，需要逐项相加。',({i,both=1})=>[
      positions(i)+choose('both',both,[[0,'只看直达'],[1,'两路相加']])+
      stack(vector('直达',b.dh[i]),vector('＋ 注意力',both?b.branch[i]:[0,0,0],-1,'gold'),
        vector('＝ 传给输入',both?b.dx[i]:b.dh[i],-1,'green')),
      both?'加号把梯度分给两路。回到同一个输入时，两路的贡献又汇合了。':'只保留直达的一路，会漏掉输入对注意力计算的影响。'
    ])],
    ['检查 RMSNorm',lesson('除数也随输入变化，会漏算哪一项？','固定第 3 个位置。选一个数，再试试把均方根当常数。','normGrad',
      '单独取出第一次 RMSNorm。把从 Q、K、V 汇合的上游梯度 R 固定，设目标为 Σ(R × 输出)。用中心差分检查输入梯度。只算 R × g / rms 会漏掉除数本身的变化。分母依赖整行，必须再减去 x × Σ(R × g × x) / (D × rms³)。',({d,omit=0})=>{
        const {direct,correct,numeric}=normCheck(2,d)
        const actual=omit?direct:correct
        return [dimension(d)+choose('omit',omit,[[0,'让除数跟着变'],[1,'除数当常数']])+
          `<div class="audit">
            <div><span>只算分子</span><b>${fmt(direct,5)}</b></div>
            <div><span>除数变化的贡献</span><b>${fmt(omit?0:correct-direct,5)}</b></div>
            <div><span>独立差分</span><b>${fmt(numeric,5)}</b></div>
            <div class="${omit?'bad':'ok'}"><span>反向求导</span><b>${fmt(actual,5)}</b></div>
          </div>`,
        `单算子误差 <b>${Math.abs(numeric-actual).toExponential(2)}</b>。${omit?'改一个数会改变全行共用的除数，漏掉这项就对不上。':'两项相加后，和只跑前向得到的差分吻合。'}`]
      })],
  ),
  lesson('两个 l 共用一行，梯度写几次？','选一个数，试着只留下最后一次写入。下一步可以检查这个错误。','scatter',
    '第 3、4 个位置都查了字符表中编号 2 的行。写回时要把两处的梯度累加到这一行。NumPy 的高级索引遇到重复下标时可能覆盖其中一次贡献，所以课程用 np.add.at。',({d,missing=0})=>{
      const g=missing?b.dx[3]:b.grads.tok[2]
      return [dimension(d)+leak(missing)+stack(vector('位置 3 · l',b.dx[2],d,missing?'faded':''),
        vector('位置 4 · l',b.dx[3],d,'gold'),vector('写入 l 行',g,d,'green')),
      missing?`只记下了 <b>${four(g[d])}</b>，遗漏了第 3 个位置的 ${four(b.dx[2][d])}。`
        :`两个位置共用这个数，所以把两份贡献相加，得到 <em>${four(g[d])}</em>。`]
    }),
  lesson('怎样知道手算的梯度是对的？','给 l 的同一个参数加、减 0.00001，各跑一次预测。再故意漏掉一处试试。','check',
    '下面还用两组梯度分别让同一初始模型做一次 Adam 更新。漏加时模拟 dW[ids] += dout，重复编号 l 的整行只保留最后一次写入。两次前向损失之差除以参数之差，得到中心差分。它只依赖前向计算，能独立检验反向公式。这里对照的是字符表 l 行的一个数。数值差分有舍入和截断误差，因此比较误差大小。',({d,missing=0})=>{
      const {plus,minus,numeric}=difference(w,'tok',2,d)
      const actual=missing?b.dx[3][d]:b.grads.tok[2][d]
      const error=Math.abs(numeric-actual)
      const next=missing?overwrittenUpdate():round(1)
      return [dimension(d)+leak(missing)+`<div class="audit">
        <div><span>加一点后的损失</span><b>${fmt(plus,9)}</b></div>
        <div><span>减一点后的损失</span><b>${fmt(minus,9)}</b></div>
        <div><span>差值 ÷ 0.00002</span><b>${fmt(numeric,6)}</b></div>
        <div class="${missing?'bad':'ok'}"><span>反向算出的梯度</span><b>${fmt(actual,6)}</b></div></div>`+formula(`更新一次的损失　${fmt(loss)} → <b>${fmt(next.loss)}</b>`),
        `绝对误差 <b>${error.toExponential(2)}</b>。${missing?'损失降得更多，梯度却是错的。仅看训练曲线会误判。':'梯度吻合。试试漏掉位置 3，损失还会降吗？'}`]
    }),
]
