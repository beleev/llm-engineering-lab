import { N,M,S,P,U,B,L,C,W, box,dot,ln,path,label,times,many,arrow } from '../course/ink.js'
export * from '../course/ink.js'
export const ice='#253f60', pale='#e3efff', sky='#96bfff', gold='#ffc87a', mint='#80e7cb'
export function avatar(x,y,color,coat=color) {
  return dot(x,y,28,color)+dot(x,y-7,10,W)+path(`M${x-16},${y+13} q16,-24 32,0`,W,6)+
    ln(x-6,y+19,x+6,y+19,coat,3)
}
export function mail(x,y,w,word,fg,bg) {
  return box(x,y-30,w,60,bg,17)+path(`M${x+11},${y+17} l-16,14 29,-6`,bg,2,'',bg)+
    label(x+w/2,y,word,fg,w-22,26)
}
export function cloud(x,y,rain=true,s=1) {
  return `<g transform="translate(${x} ${y}) scale(${s})">`+
    dot(31,-17,23,gold)+box(-44,-6,91,28,W,14)+dot(-16,-5,24,W)+dot(13,2,20,W)+
    (rain ? times(3,j=>ln(-22+22*j,31,-28+22*j,45,U,5)) : '')+'</g>'
}
export function umbrella(x,y,c=S) {
  return path(`M${x},${y-44}v75 q0,22 -17,15 q-5,-3 -5,-8`,N,5)+
    path(`M${x-49},${y+2} q6,-41 49,-41 q43,0 49,41 q-17,-13 -33,0 q-16,-13 -32,0 q-16,-13 -33,0Z`,c,3,'',c)+
    path(`M${x-16},${y}q3,-29 16,-38 q13,9 16,38`,W,2)
}
export function journey(items,active) {
  const step=630/items.length
  return many(items,([name,note],i)=>{
    const x=15+step*(i+.5), c=i<active?S:i===active?U:M
    return (i?arrow(x-step+45,125,x-45,125,i<=active?S:C,3):'')+
      dot(x,125,34,i<active?P:i===active?B:L,c)+label(x,124,i<active?'✓':i+1,c,56,32)+
      label(x,47,name,N,step-10,25)+label(x,211,note,c,step-8,23)
  })
}
