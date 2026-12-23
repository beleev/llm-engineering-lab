// 共用的 SVG 画笔。坐标以 660 × 290 为基准，宽窄屏沿用同一组比例。
export const N='#18354e', M='#536b80', S='#047965', P='#dff4ed', A='#b85420', F='#ffeddf', U='#325ebc', B='#e6effe', L='#e8eef2', C='#b6c5cf', W='#fff'
export const many=(arr,fun)=>arr.map(fun).join('')
export const times=(n,fun)=>many(Array.from({length:n},(_,i)=>i),fun)
export const pc=n=>(n*100).toFixed(1)+'%'
export const fmt=(n,k=3)=>n.toFixed(k).replace('-','−')
export const text=(x,y,s,c=N,size=24,weight=520,anchor='middle')=>`<text x="${x}" y="${y}" fill="${c}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}" dominant-baseline="central">${s}</text>`
export const box=(x,y,w,h,fill=L,r=12,stroke='none',sw=1.5)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`
export const dot=(x,y,r,c=S,stroke='none',sw=2)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="${stroke}" stroke-width="${sw}"/>`
export const path=(d,c=M,w=3,dash='',fill='none')=>`<path d="${d}" stroke="${c}" fill="${fill}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="${dash||'none'}"/>`
export const ln=(x,y,u,v,c=C,w=2,dash='')=>path(`M${x},${y}L${u},${v}`,c,w,dash)
export function arrow(x,y,u,v,c=M,w=4,tip=11){
 const a=Math.atan2(v-y,u-x),p=n=>[u-tip*Math.cos(a+n),v-tip*Math.sin(a+n)].join(',')
 return ln(x,y,u,v,c,w)+path(`M${p(.62)} L${u},${v} L${p(-.62)}`,c,w)
}
export const chip=(x,y,w,s,fg=N,bg=L,h=50,size=25)=>box(x-w/2,y-h/2,w,h,bg,11)+text(x,y-1,s,fg,size,650)
export const seq=(x,y,word,pitch=62,hot=-1)=>many([...word],(v,i)=>chip(x+i*pitch,y,pitch-9,v,i===hot?W:N,i===hot?S:L,52,31))
export const labels=['h','e','l','l']
export const letters=['e','h','l','o','p','s']
export function trace(points,c=S,w=4,dash=''){return path('M'+points.map(x=>x.join(',')).join(' L'),c,w,dash)}
export function moving(grads){
 let m=0,v=0
 return grads.map((g,i)=>{
  m=m*.9+g*.1;v=v*.999+.001*g*g
  const mean=m/(1-.9**(i+1)),rms=Math.sqrt(v/(1-.999**(i+1)))
  return {mean,rms,step:-mean/(rms+1e-8)}
 })
}
