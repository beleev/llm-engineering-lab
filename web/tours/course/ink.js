import { N,M,S,P,A,F,U,B,L,C,W, box,ln,text,dot,path,trace,arrow,chip,times,many } from '../basic/art.js'
export { N,M,S,P,A,F,U,B,L,C,W, box,ln,text,dot,path,trace,arrow,chip,times,many }
export const V='#7650be', H='#f0eafd', R='#bb4851', D='#ffe8e9'
export const colors=[U,S,V,A,R], tints=[B,P,H,F,D]
export const lesson=(name,...runs)=>({ name,runs })
export const exp=(question,labels,lead,draw,proof,dial)=>({
  question,labels:labels.split('|'),lead,draw,proof,dial,
})
export const sum=a=>a.reduce((s,v)=>s+v,0)
export const pct=x=>+(100*x).toFixed(1)+'%'
export const fix=x=>+x.toFixed(3)
export function softmax(scores) {
  const m=Math.max(...scores), z=scores.map(s=>Math.exp(s-m))
  return z.map(v=>v/sum(z))
}
export const span=(s,w,n)=>Math.min(n,w/[...String(s)].reduce((l,c)=>l+(/[^\x00-\xff]/.test(c)?1.04:.65),0))
export const label=(x,y,s,c=N,w=640,n=24)=>text(x,y,s,c,span(s,w,n),650)
export const title=(s,c=N)=>label(330,25,s,c,636,25)
// 用同一处读数生成图底说明和随读对照，避免在面板里重新计算一次。
export const foot=(s,c=S)=>'<g data-outcome="">'+label(330,264,s,c,632,24)+'</g>'
export const tag=(x,y,w,s,c=U,b=B,h=49,n=23)=>chip(x,y,w,s,c,b,h,span(s,w-10,n))
export const pick=(i,svg)=>`<g class="target" role="button" tabindex="0" aria-label="查看第 ${i+1} 个条件" data-pick="${i}">${svg}</g>`
export const wire=(x,y,a,b,c=C,w=3,dash='')=>path(`M${x},${y} C${(x+a)/2},${y} ${(x+a)/2},${b} ${a},${b}`,c,w,dash)
export const grid=(x,y,cols,rows,pitch,paint,dy=pitch)=>times(rows,r=>times(cols,k=>paint(x+k*pitch,y+r*dy,r,k)))
export const tiles=(x,y,n,m,p,c,alpha=()=>1)=>grid(x,y,n,m,p,(u,v,r,k)=>`<g opacity="${alpha(r,k)}">${box(u,v,p-3,p-3,c,Math.min(5,p*.2))}</g>`)
export function strip(y,values,paint,x=24,w=612,h=48) {
  const width=w/values.length
  return many(values,(v,j)=>{
    const k=typeof paint==='function'?paint(j,v):paint?.[j]??-1
    const [fg,bg]=k===-2?[W,S]:k===-1?[M,L]:[colors[k],tints[k]]
    return tag(x+width*(j+.5),y,width-5,v,fg,bg,h,23)
  })
}
// 行内的每一格代表同一单位的资源，可以是时钟周期、token 槽或页。
export function rows(header,data,end) {
  const h=188/data.length
  return title(header)+many(data,([name,values,palette],j)=>{
    const y=48+(j+.5)*h
    return label(74,y,name,N,132,22)+strip(y,values,palette,146,502,Math.min(56,h-8))
  })+foot(end)
}
export function bars(header,data,limit,end) {
  const h=180/data.length
  return title(header)+many(data,([name,value,caption,k=0],j)=>{
    const y=54+h*(j+.5), w=357*Math.abs(value)/limit
    return label(82,y,name,N,146,22)+box(168,y-14,357,28,L,8)+
      (w?box(168,y-14,w,28,colors[k],Math.min(8,w/2)):'')+
      label(586,y,caption,colors[k],118,23)
  })+foot(end)
}
export function linechart(header,xs,series,i,end,interactive=true) {
  const tick=(j,svg)=>interactive?pick(j,svg):svg
  const x=j=>63+533*j/(xs.length-1), max=Math.max(...series.flatMap(s=>s[1])), y=v=>199-133*v/max
  return title(header)+times(4,j=>ln(44,199-44*j,617,199-44*j,L,2))+
    ln(x(i),53,x(i),205,C,2,'4 6')+
    many(series,([k,ys])=>trace(ys.map((v,j)=>[x(j),y(v)]),colors[k],4)+
      many(ys,(v,j)=>dot(x(j),y(v),i===j?9:5,colors[k],W)))+
    many(xs,(s,j)=>tick(j,label(x(j),222,s,i===j?S:M,Math.min(101,525/(xs.length-1)),21)+box(x(j)-23,51,46,186,'transparent',0)))+foot(end)
}
export function columns(header,names,nums,max,end,selected=[]) {
  const w=600/nums.length
  return title(header)+ln(28,190,632,190)+many(nums,(v,j)=>{
    const x=30+(j+.5)*w, h=v/max*112, c=selected.includes(j)?S:U
    return box(x-w*.31,190-h,w*.62,h,c,6)+label(x,171-h,fix(v),c,w-4,22)+label(x,215,names[j],N,w-3,21)
  })+foot(end)
}
// 一组来源经过路由后，分别送往不同的目的地。
export function routes(header,src,dst,edges,end) {
  const pos=(j,n)=>48+(j+.5)*190/n
  return title(header)+many(edges,([a,b,k=0,w=5])=>wire(175,pos(a,src.length),481,pos(b,dst.length),colors[k]||C,w))+
    many([src,dst],(arr,z)=>many(arr,(s,j)=>{
      const k=edges.find(e=>e[z]===j)?.[2]??-1
      return tag(z?550:107,pos(j,arr.length),162,s,colors[k]||M,tints[k]||L,Math.min(51,181/arr.length-5))
    }))+foot(end)
}
export function stages(header,nodes,active,captions,end,bad=false) {
  const p=620/nodes.length
  return title(header)+many(nodes,(s,j)=>{
    const x=20+(j+.5)*p, c=j===active?(bad?R:S):j<active?U:M
    return (j?arrow(x-p+69,131,x-69,131,j>active?C:c,3,8):'')+
      dot(x,78,16,c)+text(x,77,j+1,W,19,720)+
      tag(x,132,Math.min(133,p-34),s,c,j===active?(bad?D:P):j<active?B:L,55)+
      label(x,196,captions[j],c,p-5,21)
  })+foot(end,bad?R:S)
}
