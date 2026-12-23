import { mergeExamples } from './experiments.js'
import { vocab, text, encode } from './model.js'
import { lesson, input, first, round, fmt, percent, maxIndex, button, choose, positions, letters, predict, bars } from './figures.js'

export const overview = [
  lesson('Transformer 怎样学会续写 hello？','切换训练次数，看看哪个字母的概率最高。','loop',
    '在浏览器里训练一个单层、单头的小模型。词表只有 6 个字母，每个位置用 3 个数表示。每轮用同一个 hello 练 4 道题，先预测，再衡量错误（四题的平均扣分就是损失）、反向求导、更新参数。固定初始权重和学习率，方便复现同一轮的数字。这个实验只检验能否记住这个词。',({n=0})=>{
      const state=round(n), p=state.f.probs.at(-1), best=maxIndex(p), goal=vocab.indexOf('o')
      const next=n===0 ? 1 : n===1 ? 5 : 20
      const action=n===20 ? button('n',0,'回到训练前') : button('n',next,n?`练到第 ${next} 次`:'训练一次',undefined,'action')
      const figure=`<div class="overview">
        <div><span class="label">${n?`练习 ${n} 次后`:'还没训练'}</span>
          ${predict(input,vocab[best],best===goal)}
          <div class="attempt">模型首选 <b>${vocab[best]}</b> <strong>${percent(p[best])}</strong></div>
        </div>
        <div><span class="label">下一个字母的概率</span>${bars(p,goal)}</div>
      </div><div class="options practice">${action}<span>平均扣分　${fmt(first.loss)}${n?` → ${fmt(state.loss)}`:''}</span></div>`
      const caption=n===0 ? `模型最看好 <b>${vocab[best]}</b>。正确答案 <em>o</em> 只占 ${percent(p[goal])}。`
        : n===1 ? `四道题的平均扣分降了，但最后一题的 <em>o</em> 从 ${percent(first.f.probs.at(-1)[goal])} 降到了 ${percent(p[goal])}。`
        : `现在 <em>o</em> 的概率是 ${percent(p[goal])}。${best===goal?'它已排在第一。':'再练几次，看看它能不能排到第一。'}`
      return [figure,caption]
    }),
]


const merges=mergeExamples()
// 前 45 个字符作训练段，最后 5 个作验证段。后续模型始终用起点 0。
const corpus='helloshelp'+'hello'.repeat(7)+'poles'
const split=Math.floor(corpus.length*.9)

export const data = [
  lesson('字母怎么变成编号？','点字母查编号。保持编号不变，换一张表读回来试试。','vocab',
    '预处理时对字符去重、排序，从 0 开始编号。课程把 65 个字符的顺序存进 meta.npz，训练与生成共用。这里缩为 6 个字符。只在解码时交换 l 和 o 的位置，观察同一串数字的含义。',({pick=2,swap=0})=>{
      const id=encode(text)[pick]
      const table=swap?[...'eholps']:vocab
      const restored=encode(text).map(index=>table[index]).join('')
      const word=`<div class="word">${[...text].map((c,j)=>button('pick',j,
        `<b class="tile">${c}</b><i>↓</i><strong>${vocab.indexOf(c)}</strong>`,j===pick,c===text[pick]?'match':'')).join('')}</div>`
      const dictionary=`<div class="dictionary"><span>读回</span>${table.map((c,j)=>
        `<div class="${id===j?'selected':''}"><b>${c}</b><span>${j}</span></div>`).join('')}</div>`
      return [word+dictionary+choose('swap',swap,[[0,'原词表'],[1,'互换 l 和 o']])+`<div class="readback">相同编号读出　<b>${restored}</b></div>`,
        swap ? '原来 2 表示 l，现在却读成了 o。采样时必须加载训练时那份 <b>meta.npz</b>。'
        : `第 ${pick+1} 个字母 <b>${text[pick]}</b> 的编号是 <em>${id}</em>。两个 l 共用编号 2。`]
    }),
  lesson('训练的答案从哪来？','取出连续 5 个字符，把答案后移一格。再试试起点 43。','batch',
    '按顺序把前 45 个字符留给训练，后 5 个单独验证。课程的词表小于 256，编号在 .bin 文件中各占 1 字节。训练时从 train.bin 按需读取，每批 32 段、每段 64 个输入。这里缩成 [1,4]。后续训练固定使用起点 0，答案后移一格。',({offset=0,start=0})=>{
      const slice=corpus.slice(start,start+5)
      const cross=start+5>split
      const range=`<div class="slice"><span>训练 0–44</span>${[...slice].map((c,n)=>`<b class="${start+n>=split?'invalid':''}">${c}<small>${start+n}</small></b>`).join('')}<span>验证 45–49</span></div>`
      const row=(label,word,cls)=>`<div class="pair"><span>${label}</span>${letters(word,-1,cls)}</div>`
      return [choose('start',start,[0,5,43],'抽取起点')+range+choose('offset',offset,[[0,'起点相同'],[1,'后移一格']])+
        `<div class="pairs">${row('输入',slice.slice(0,4),'')}<div class="pair"><span></span>${letters('↓↓↓↓',-1,'arrows')}</div>
        ${row('答案',slice.slice(offset,offset+4),offset?'green':'')}</div>`,
      cross ? '红色位置来自验证段，不能拿来训练。四道题需要连续 5 个训练字符，这个起点得丢弃。' :
      offset ? `读到 <b>${slice[0]}</b> 要猜 <em>${slice[1]}</em>。4 个输入加上最后的答案，共用 5 个字符。` : '两行相同，照抄就能得满分。点「后移一格」，让模型预测下一个字母。']
    }),
  lesson('一个 hello 能出几道题？','点不同的位置，看看这一题能读到哪里。','batch',
    '四个位置同时参与训练。每个位置都要预测紧跟在它后面的字符，右侧的内容必须遮住。下一章会用一个 4 × 4 的表实现这个限制。',({i})=>{
      const table=`<div class="prefixes">${[...input].map((_,j)=>
        button('i',j,`<span>第 ${j+1} 题</span>${letters(input.slice(0,j+1)+'·'.repeat(3-j))}<i>→</i><b class="answer">${text[j+1]}</b>`,j===i)).join('')}</div>`
      return [table,`读到 <b>${input.slice(0,i+1)}</b>，答案是 <em>${text[i+1]}</em>。两个 l 的位置不同，下一字母也不同。`]
    }),

  lesson('切得更短，模型就能直接用吗？','试着合并 hellohello 里的相邻字节，观察注意力要算多少个匹配分。','bpe',
    '单独运行字节级 BPE 的前四轮。每轮选出现最多的一对，平手取最先出现者。合并规则按顺序重放，前 256 个编号保留给原始字节。序列缩短会减少 T × T 个匹配分，但模型的字符表和输出头都要匹配新词表。课程把这个实验单独放在 bpe.py，训练继续用字符级编号。',({mergesDone=0})=>{
      const {pieces,rule,count}=merges[mergesDone]
      const n=pieces.length
      const strip=`<div class="tokens">${pieces.map(p=>`<b class="${p.id===rule?.id?'joined':''}">${p.label}</b>`).join('')}</div>`
      const squares=`<div class="squares" style="--cols:10">${Array.from({length:100},(_,i)=>
        `<i class="${i%10<n && Math.floor(i/10)<n?'live':''}"></i>`).join('')}</div>`
      return [choose('mergesDone',mergesDone,[0,1,2,3,4],'合并轮次')+strip+
        `<div class="cost">${squares}<div>${rule?`${rule.pair.join(' + ')} → <b>${rule.label}</b>　共 ${count} 处`:'每个字母占一个字节'}
        <strong>${n} × ${n} = ${n*n} 格</strong>${rule?`新编号 ${rule.id}，字符模型只有 0–5`:'用 256 个字节编号起步'}</div></div>`,
        mergesDone?'匹配表缩小了，词表变大了。换分词方法，输入表和输出表也得跟着换。下一节仍用字符模型。':'这里单独比较字节级 BPE。先点第 1 轮，看看哪个片段会多出一个新编号。']
    }),
]
