// 与 llm_basic/model.py 的单头 Pre-LN block 同构。只处理一条序列，省略批次轴。
// 教学词表和初始化固定，方便在不同章节重现同一个中间值。
export const vocab = [...'ehlops']
export const text = 'hello'
export const width = 3
export const context = text.length - 1
export const rate = 0.04
export const encode = str => [...str].map(c => vocab.indexOf(c))
export const sum = a => a.reduce((x,y) => x+y, 0)
export const dot = (a,b) => sum(a.map((v,i) => v*b[i]))
const matrix = (n,m,fn=()=>0) => Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>fn(i,j)))
const map = (a,fn) => a.map((row,i)=>row.map((v,j)=>fn(v,i,j)))
const transpose = a => matrix(a[0].length,a.length,(i,j)=>a[j][i])
const add = (a,b) => map(a,(v,i,j)=>v+b[i][j])
const times = (a,b) => {
  const columns = transpose(b)
  return a.map(row=>columns.map(col=>dot(row,col)))
}
const bias = (a,b) => map(a,(v,i,j)=>v+b[0][j])
const columnSums = a => [transpose(a).map(sum)]
export const softmax = row => {
  const max = Math.max(...row)
  const e = row.map(x=>Math.exp(x-max))
  const total = sum(e)
  return e.map(x=>x/total)
}

export function initialize(seed=42) {
  // 只在初始化时用固定序列。每个参数（包括偏置和增益）统一用二维数组保存。
  const random = () => {
    seed = (Math.imul(1664525,seed)+1013904223) >>> 0
    return (seed/2**32-.5)*1.2
  }
  const d=width, v=vocab.length
  const gain = () => matrix(1,d,()=>1)
  return {
    tok:matrix(v,d,random), pos:matrix(context,d,random),
    norm1:gain(), wq:matrix(d,d,random), wk:matrix(d,d,random),
    wv:matrix(d,d,random), wo:matrix(d,d,random), norm2:gain(),
    w1:matrix(d,2*d,random), b1:matrix(1,2*d), w2:matrix(2*d,d,random),
    b2:matrix(1,d), final:gain(), head:matrix(d,v,random),
  }
}

export function normalize(x,g) {
  const rms = x.map(row=>Math.sqrt(dot(row,row)/width+1e-5))
  const out = map(x,(v,i,j)=>v/rms[i]*g[0][j])
  return {x,g,rms,out}
}
export function normBackward(dy,{x,g,rms}) {
  const dg = columnSums(map(dy,(v,i,j)=>v*x[i][j]/rms[i]))
  const direct = map(dy,(v,i,j)=>v*g[0][j])
  const correction = x.map((row,i)=>dot(row,direct[i])/(width*rms[i]**3))
  const plain=map(direct,(v,i,j)=>v/rms[i])
  return {dg,plain,dx:map(plain,(v,i,j)=>v-x[i][j]*correction[i])}
}

// 单独暴露 Q、K、V 的汇合点，便于只替换一行 K 或 V 做对照。
export function attention(q,k,v,causal=true,windowSize=Infinity) {
  const scores=map(times(q,transpose(k)),s=>s/Math.sqrt(width))
  const masked=map(scores,(s,i,j)=>causal && (j>i || i-j>=windowSize) ? -Infinity : s)
  return {scores,...mixValues(masked,v)}
}

// 对照实验也复用真实的 softmax、值混合和后续计算。
export function mixValues(masked,v) {
  const attn=masked.map(softmax)
  return {masked,attn,ctx:mixAttention(attn,v)}
}

export function mixAttention(attn,v) {
  return times(attn,v)
}

// 一个块的输入、输出形状相同，可以把上一块的结果直接送给下一块。
export function blockForward(w,x,causal=true,windowSize=Infinity) {
  const first=normalize(x,w.norm1)
  const [q,k,v]=[w.wq,w.wk,w.wv].map(weight=>times(first.out,weight))
  const {scores,masked,attn,ctx}=attention(q,k,v,causal,windowSize)
  return {first,q,k,v,scores,masked,attn,ctx,...finishBlock(w,x,ctx)}
}

export function finishBlock(w,x,ctx) {
  const projected=times(ctx,w.wo)
  const h=add(x,projected)
  const second=normalize(h,w.norm2)
  const up=bias(times(second.out,w.w1),w.b1)
  const active=map(up,z=>Math.max(0,z))
  const down=bias(times(active,w.w2),w.b2)
  const block=add(h,down)
  return {projected,h,second,up,active,down,block}
}

export function readout(w,block) {
  const final=normalize(block,w.final)
  const logits=times(final.out,w.head)
  return {final,logits,probs:logits.map(softmax)}
}

export function forward(w,input='hell',causal=true) {
  const ids=encode(input)
  const x=ids.map((id,i)=>w.tok[id].map((v,j)=>v+w.pos[i][j]))
  const layer=blockForward(w,x,causal)
  return {ids,x,...layer,...readout(w,layer.block)}
}

export function scoreGradient(attn,da) {
  const mean=dot(attn,da)
  return attn.map((a,j)=>a*(da[j]-mean))
}

export const targets=encode(text.slice(1))
export const lossOf = f => sum(targets.map((y,i)=>-Math.log(f.probs[i][y])))/context

// 显式写出梯度，便于在画面里跟踪分叉、累加以及共用参数。
export function backward(w,f) {
  const ds=map(f.probs,(p,i,j)=>(p-Number(j===targets[i]))/context)
  const grads={head:times(transpose(f.final.out),ds)}
  const last=normBackward(times(ds,transpose(w.head)),f.final)
  grads.final=last.dg
  grads.w2=times(transpose(f.active),last.dx)
  grads.b2=columnSums(last.dx)
  const du=map(times(last.dx,transpose(w.w2)),(z,i,j)=>f.up[i][j]>0 ? z : 0)
  grads.w1=times(transpose(f.second.out),du)
  grads.b1=columnSums(du)
  const second=normBackward(times(du,transpose(w.w1)),f.second)
  grads.norm2=second.dg
  const dh=add(last.dx,second.dx)
  grads.wo=times(transpose(f.ctx),dh)
  const dc=times(dh,transpose(w.wo))
  const dv=times(transpose(f.attn),dc)
  const da=times(dc,transpose(f.v))
  const dScore=f.attn.map((row,i)=>scoreGradient(row,da[i]))
  const dqk=map(dScore,z=>z/Math.sqrt(width))
  const dq=times(dqk,f.k), dk=times(transpose(dqk),f.q)
  let combined=matrix(context,width)
  const paths=[]
  for (const [name,grad] of [['wq',dq],['wk',dk],['wv',dv]]) {
    grads[name]=times(transpose(f.first.out),grad)
    const path=times(grad,transpose(w[name]))
    paths.push(path)
    combined=add(combined,path)
  }
  const first=normBackward(combined,f.first)
  grads.norm1=first.dg
  const dx=add(dh,first.dx)
  grads.pos=dx
  grads.tok=matrix(vocab.length,width)
  f.ids.forEach((id,i)=>dx[i].forEach((g,j)=>{grads.tok[id][j]+=g}))
  return {grads,ds,dh,da,dScore,branch:first.dx,dx,paths,combined,
    dBlock:last.dx,mlp:second.dx,normDirect:first.plain}
}

export function difference(w,name,i,j,eps=1e-5) {
  const lossAt = change => {
    const weight=map(w[name],(v,r,c)=>i===r && j===c ? v+change : v)
    return lossOf(forward({...w,[name]:weight}))
  }
  const plus=lossAt(eps), minus=lossAt(-eps)
  return {plus,minus,numeric:(plus-minus)/(2*eps)}
}

// 每一步保留独立快照。点击后退时无需反向修改当前权重。
export function snapshot(w=initialize(), t=0, m={}, v={}) {
  const f=forward(w)
  return {w,t,m,v,f,b:backward(w,f),loss:lossOf(f)}
}
export function train(state,lr=rate,{clip=0,decay=0}={}) {
  const t=state.t+1, w={}, m={}, v={}
  const gradients=state.b.grads
  const norm=clip ? Math.hypot(...Object.values(gradients).flat(2)) : 0
  const scale=clip ? Math.min(1,clip/(norm+1e-6)) : 1
  for (const [name,raw] of Object.entries(gradients)) {
    const grad=scale===1 ? raw : map(raw,g=>g*scale)
    m[name]=map(grad,(g,i,j)=>.9*(state.m[name]?.[i][j]??0)+.1*g)
    v[name]=map(grad,(g,i,j)=>.999*(state.v[name]?.[i][j]??0)+.001*g*g)
    w[name]=map(state.w[name],(z,i,j)=>{
      const direction=m[name][i][j]/(1-.9**t)
      const magnitude=Math.sqrt(v[name][i][j]/(1-.999**t))
      // 教学实现用单行矩阵存一维 bias 和增益。与 Python 一样只衰减真正的二维表。
      const penalty=state.w[name].length>1 ? decay*z : 0
      return z-lr*(direction/(magnitude+1e-8)+penalty)
    })
  }
  return snapshot(w,t,m,v)
}

export function distribution(w, prefix, temperature=1, topK=vocab.length) {
  const last=forward(w,prefix.slice(-context)).logits.at(-1)
  const threshold=[...last].sort((a,b)=>b-a)[topK-1]
  return softmax(last.map(v=>v<threshold ? -Infinity : v/temperature))
}
export function sample(probs, draw) {
  let cumulative=0
  for (let i=0;i<probs.length;i++) {
    cumulative+=probs[i]
    if (draw<cumulative) return vocab[i]
  }
  return vocab[probs.findLastIndex(p=>p>0)]
}
