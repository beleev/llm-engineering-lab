// 教学样本与计算分离，数字随操作重算。容量只计 K/V，不含模型权重和运行时开销。
export const positions = (prompt, count, cached) =>
  Array.from({length:count}, (_, j) => cached && j ? 1 : prompt+j)
export const kvHeads = [32,8,1]
export const kvBytes = (tokens, heads, layers=32, width=128, bytes=2) =>
  tokens * layers * 2 * heads * width * bytes

// 同一提示下两份完整回答的概率，与冻结参考模型比较。
export function dpoPair(a,b,refA,refB,beta=1) {
  const margin=Math.log(a/refA)-Math.log(b/refB)
  return {a,b,margin,loss:Math.log1p(Math.exp(-beta*margin))}
}

export function allocate(lengths, block, capacity, reserved) {
  const rows = []
  let cursor = 0
  lengths.forEach((length,id) => {
    const need = reserved || Math.ceil(length/block)*block
    if (cursor+need>capacity) return
    rows.push({ id, length, offset:cursor, need })
    cursor+=need
  })
  return {rows, used:cursor, waste:cursor-rows.reduce((n,r)=>n+r.length,0)}
}
export function shared(a,b,block=1) {
  let count=0
  while (count<a.length && count<b.length && a[count]===b[count]) count++
  return Math.floor(count/block)*block
}

// 两维示例。遮罩作用在 softmax 之前。概率与聚合始终使用未舍入的分数。
export const dot = (a,b) => a.reduce((n,v,j)=>n+v*b[j],0)
export function attend(query,keys,values,temperature=1,visible=keys.length) {
  const scores = keys.map((k,j)=>j<visible ? dot(query,k)/Math.sqrt(query.length)/temperature : -Infinity)
  const peak = Math.max(...scores)
  const exp = scores.map(s=>Math.exp(s-peak))
  const weights = exp.map(v=>v/exp.reduce((s,x)=>s+x,0))
  const output = values[0].map((_,j)=>dot(weights,values.map(v=>v[j])))
  return {scores, weights, output}
}
export const rotated = angle => [Math.cos(angle),Math.sin(angle)]

// 单个参数在八个样本上的梯度。每张卡只持有一份同起点的模型副本。
export const samples = [0,2,2,4,4,6,6,8]
export const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length
export function partition(count,uneven=false) {
  let cursor=0
  const sizes=uneven ? [4,2,1,1] : Array(count).fill(samples.length/count)
  return sizes.map(n=>{
    const data=samples.slice(cursor,cursor+n)
    cursor+=n
    return {data,avg:mean(data)}
  })
}
export function aggregate(parts,weighted) {
  return weighted
    ? parts.reduce((s,p)=>s+p.avg*p.data.length,0)/parts.reduce((s,p)=>s+p.data.length,0)
    : mean(parts.map(p=>p.avg))
}
export const update = gradient => 10-.5*gradient

// 按 TrainRingAllReduceLab 的环形顺序发块。每轮同时读取旧状态，避免就地相加污染下一跳。
export function ring(rows) {
  const n=rows.length
  const frames=[{rows,messages:[]}]
  for (const gather of [false,true]) {
    for (let r=0; r<n-1; r++) {
      const next=rows.map(row=>[...row])
      const messages=rows.map((row,src)=>{
        const dst=(src+1)%n, k=(src-r+(gather?1:0)+n)%n
        next[dst][k]=gather ? row[k] : rows[dst][k]+row[k]
        return {src,dst,k,value:row[k]}
      })
      rows=next
      frames.push({rows,messages})
    }
  }
  return frames
}
