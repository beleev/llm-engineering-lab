// 主线只显示当前计算。所有格子都从同一次前向或反向的数组生成。
import { sum } from './model.js'
import { fmt, percent } from './figures.js'

export const short = n=>fmt(n,3)
export const precise = n=>fmt(n,4)
export const indices = ['h₁','e₂','l₃','l₄']
export const column = (w,c=0)=>w.map(row=>row[c])
export const products = (a,b)=>a.map((v,j)=>v*b[j])
export const math = body=>`<div class="equation">${body}</div>`
export const flow = (...items)=>`<div class="flowline">${items.join('<i>→</i>')}</div>`
export const tile = (label,value,css='')=>`<div class="unit ${css}"><small>${label}</small><strong>${value}</strong></div>`

export function word(s,pick=-1) {
  return `<div class="letterline">${[...s].map((c,i)=>`<span class="${i===pick?'current':''}">${c}</span>`).join('')}</div>`
}

// 表头决定一列是字母、位置还是向量的一个分量。各行对齐，不需要读者选择格子。
export function grid(rows,focus=-1) {
  const count=rows[0][1].length
  return `<table class="calc cols-${count}${rows.length===1?' single':''}"><tbody>${rows.map(([label,values,tone='',format=short])=>
    `<tr class="${tone}"><th scope="row">${label}</th>${values.map((v,j)=>
      `<td class="${j===focus?'focus':''}"${format===percent?` style="--share:${100*v}%"`:''}>${typeof v==='number'?format(v):v}</td>`
    ).join('')}</tr>`).join('')}</tbody></table>`
}

export function addition(a,b,out,left,branch,label) {
  return grid([[left,a],['＋ '+branch,b,'warm'],['＝ '+label,out,'out']],0)
    + math(`第 1 格　${short(a[0])} + (${short(b[0])}) ≈ <em>${short(out[0])}</em>`)
}

export function normalized(x,cache,label) {
  const scale=cache.rms[3], output=cache.out[3]
  return grid([[label,x],['÷ 同一尺度',x.map(()=>scale),'warm'],['＝ 归一化后',output,'out']],0)
    +math(`第 1 格　${short(x[0])} ÷ ${short(scale)} ≈ <em>${short(output[0])}</em>`)
}

export function percentages(scores,probs,columns,highlight) {
  const exp=scores.map(x=>Math.exp(x))
  return grid([['',columns,'names'],['分数',scores],['取指数',exp,'warm'],['所占比例',probs,'out',percent]],highlight)+
    math(`${columns[highlight]}　${short(exp[highlight])} ÷ ${short(sum(exp))} ≈ <em>${percent(probs[highlight])}</em>`)
}
