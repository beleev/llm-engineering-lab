import { snapshot, train, text, vocab, targets, context } from './model.js'

export const input = text.slice(0,context)
export const first = snapshot()
const rounds = [first]
export function round(n) {
  while (rounds.length <= n) rounds.push(train(rounds.at(-1)))
  return rounds[n]
}
export const lesson = (title,hint,source,note,render) => ({title,hint,source,note,render})
// 深入同一处计算时沿用所选行、列和原有步骤链接。
export function variants(...items) {
  const pages=items.map(([,page])=>page)
  return {
    ...pages[0],pages,
    render(state) {
      const index=state.detail??0
      const [body,reason]=pages[index].render(state)
      const tabs=choose('detail',index,items.map(([name],j)=>[j,name]))
      return [tabs+body,reason]
    },
  }
}
export const fmt = (v,d=3) => v === -Infinity ? '−∞' : Number(v.toFixed(d)).toFixed(d).replace('-','−')
export const percent = p => p === 0 ? '0%' : p < .0005 ? '<0.1%' : fmt(p*100,1)+'%'
export const maxIndex = values => values.indexOf(Math.max(...values))

export function button(key,value,label,pressed,style='') {
  return `<button class="${style}" data-key="${key}" data-value="${value}"
    ${pressed===undefined ? '' : `aria-pressed="${pressed}"`}>${label}</button>`
}
export function choose(key,active,options,label='') {
  return `<div class="options">${label && `<span>${label}</span>`}${options.map(option=>{
    const [val,caption]=Array.isArray(option) ? option : [option,option]
    return button(key,val,caption,val===active)
  }).join('')}</div>`
}
export const dimension = d => choose('d',d,[[0,'第 1 个数'],[1,'第 2 个数'],[2,'第 3 个数']])
export function positions(i) {
  return `<div class="options positions"><span>选位置</span>${[...input].map((c,j)=>
    button('i',j,`${j+1} · <b>${c}</b>`,i===j)).join('')}</div>`
}
export function vector(label,values,active=-1,tone='',format=fmt) {
  return `<div class="vector ${tone}"><span>${label}</span><div>${values.map((v,j)=>
    `<b class="${active===j?'selected':''}" style="--heat:${typeof v==='number'?Math.min(.30,Math.abs(v)*.22):0}">${format(v)}</b>`
  ).join('')}</div></div>`
}
export const stack = (...rows) => `<div class="stack">${rows.join('')}</div>`
export const formula = content => `<div class="formula">${content}</div>`
export function letters(word,highlight=-1,tone='') {
  return `<div class="letters ${tone}">${[...word].map((c,j)=>
    `<b class="tile ${j===highlight?'selected':''}">${c}</b>`).join('')}</div>`
}
export function predict(prefix,answer,correct) {
  return `<div class="predict">${letters(prefix)}<span>→</span>${letters(answer,0,correct?'green':'blue')}</div>`
}
export function bars(probs,goal,selected) {
  const best=maxIndex(probs)
  return `<div class="bars">${probs.map((p,j)=>{
    const tone=j===goal?'green':j===best?'blue':''
    const content=`<span>${percent(p)}</span><i style="--p:${100*p}%"></i><b>${vocab[j]}</b>`
    return selected===undefined ? `<div class="${tone}">${content}</div>` :
      button('letter',j,content,selected===j,tone)
  }).join('')}</div>`
}
export function losses(f) {
  return targets.map((id,i)=>-Math.log(f.probs[i][id]))
}
