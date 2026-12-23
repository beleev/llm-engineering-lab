import {
  initialize, blockForward, readout, forward, normalize, scoreGradient, dot, softmax,
  train, width, rate, text, vocab,
} from './model.js'
import { first } from './figures.js'

// 只在独立的 BPE 对照里合并字节。hello 是 ASCII，一个字节恰好对应一个字符。
export function mergeExamples() {
  const bytes = [...new TextEncoder().encode(text.repeat(2))]
  const pieces = bytes.map(id=>({id, label:String.fromCharCode(id)}))
  const steps = [{pieces}]
  for (let round=0;round<4;round++) {
    const previous = steps.at(-1).pieces
    const counts = new Map()
    for (let i=1;i<previous.length;i++) {
      const pair = previous[i-1].id+','+previous[i].id
      counts.set(pair,(counts.get(pair) || 0)+1)
    }
    // 频次相同就用第一次出现的那一对，与 Counter.most_common 一致。
    const [best,count] = [...counts].sort((a,b)=>b[1]-a[1])[0]
    const next=[]
    let rule
    for (let i=0;i<previous.length;i++) {
      const a=previous[i], b=previous[i+1]
      if (b && a.id+','+b.id===best) {
        rule={id:256+round, label:a.label+b.label, pair:[a.label,b.label]}
        next.push(rule)
        i++
      } else next.push(a)
    }
    steps.push({pieces:next,rule,count})
  }
  return steps
}

// 对比相同的嵌入表与输出头。第二块另有一套权重，窗口只改变可见性。
const second = initialize(71)
export function stackProbe(word,layers,span) {
  const {w}=first
  let x=forward(w,word).x
  const entries=[x]
  for (const params of [w,second].slice(0,layers)) {
    x=blockForward(params,x,true,span).block
    entries.push(x)
  }
  const result=readout(w,x)
  return {entries,logits:result.logits,prob:result.probs.at(-1)[vocab.indexOf('o')]}
}

// 只在当前实验内构造指定的缓存。重算分支不能偷用原来的 scores 或 attn。
export function recoverAttention(i,mode) {
  const {f,b}=first
  const cache={q:f.q[i],k:f.k}
  if (mode===0) cache.attn=f.attn[i]
  if (mode===2) {
    const scores=cache.k.map((k,j)=>j>i?-Infinity:dot(cache.q,k)/Math.sqrt(width))
    cache.attn=softmax(scores)
  }
  const grad=cache.attn ? scoreGradient(cache.attn,b.da[i]) : null
  return {attn:cache.attn,grad}
}

// 单个算子的目标是 sum(out * R)，R 固定为这一行在整网收到的上游梯度。
export function normCheck(i,d,eps=1e-5) {
  const {f,b,w}=first
  const row=f.x[i]
  const value=delta=>{
    const shifted=row.map((x,j)=>j===d ? x+delta : x)
    return dot(normalize([shifted],w.norm1).out[0],b.combined[i])
  }
  return {
    direct:b.normDirect[i][d], correct:b.branch[i][d],
    numeric:(value(eps)-value(-eps))/(2*eps),
  }
}

// 模拟错误的高级索引写回。只让重复的 l 覆盖前一次写入，其余参数梯度完全相同。
export function overwrittenUpdate() {
  const {b}=first
  const tok=b.grads.tok.map((row,id)=>id===2 ? b.dx[3] : row)
  return train({...first,b:{...b,grads:{...b.grads,tok}}})
}

export function headContributions(letter,d) {
  return first.f.final.out.map((row,i)=>row[d]*first.b.ds[i][letter])
}

export function updateComparison() {
  const after=train(first)
  return [['tok',2,0],['head',0,1]].map(([name,i,j])=>{
    const g=first.b.grads[name][i][j]
    return {g,sgd:-rate*g,adam:after.w[name][i][j]-first.w[name][i][j]}
  })
}

const runs=new Map()
export function trial(mode) {
  if (!runs.has(mode)) {
    const states=[first]
    const options={clip:mode===1?1:0,decay:mode===2 ? .1 : 0}
    const warmup=2, budget=20, minRate=rate/10
    for (let t=1;t<=budget;t++) {
      const scheduled=t<=warmup ? rate*t/warmup :
        minRate+(rate-minRate)*(1+Math.cos(Math.PI*(t-warmup)/(budget-warmup)))/2
      const lr=mode===3?scheduled:rate
      states.push({...train(states.at(-1),lr,options),lr})
    }
    runs.set(mode,states)
  }
  return runs.get(mode)
}
