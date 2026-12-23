import { first,round,maxIndex } from './figures.js'
import { vocab,rate,sum } from './model.js'
import { N,M,S,P,A,F,U,B,L,C,W, many,times,pc,fmt,text,box,dot,path,ln,arrow,chip,seq,labels,letters,trace } from './art.js'

const {w,f,b}=first
const purple='#7148bc'
const chosen=3
const proposed=state=>vocab[maxIndex(state.f.probs[3])]

export function cover(){
  // 输入四个位置，四条线在注意力区相交，右边逐点经过前馈网络。
  const tones=['#91aeff','#c3aeff','#69ded2','#ffc783']
  const rows=[90,126,162,198]
  const shell=`<defs>
    <linearGradient id="rim" x2="1" y2="1"><stop stop-color="#90c5ff"/><stop offset=".5" stop-color="#7793de"/><stop offset="1" stop-color="#61e2c3"/></linearGradient>
    <linearGradient id="glass" x1="0" y1="0" x2="1" y2=".4"><stop stop-color="#223b62"/><stop offset="1" stop-color="#172d4a"/></linearGradient>
    <radialGradient id="aura"><stop stop-color="#449ee6" stop-opacity=".32"/><stop offset="1" stop-color="#254264" stop-opacity="0"/></radialGradient>
  </defs>`
  return shell+box(132,0,443,289,'url(#aura)',100)+
    many(tones,(color,i)=>{
      const x=27+i*47, target=rows[i],y=i<2?111:177
      return path(`M${x} ${y} V${target+(i===0?-16:i===3?16:0)} Q${x} ${target+(i<2?-38:38)} ${x+30} ${target+(i<2?-38:38)} H186 Q212 ${target+(i<2?-38:38)} 230 ${target} H270`,color,2)
    })+
    times(4,i=>chip(27+i*47,144,40,labels[i],i===3?'#112540':W,i===3?'#7aebd5':'#2d4669',55,30))+
    text(97,32,'已读到','#c7d7f6',22,550)+
    box(255,57,225,191,'#122a45',22,'#41678d')+box(248,50,225,191,'#1e3657',22,'#6685a4')+
    box(241,43,225,191,'url(#glass)',22,'url(#rim)',2)+
    text(353,20,'Transformer','#d1e4ff',24,680)+
    many(rows,(y,i)=>many(rows,(dest,j)=>path(`M264 ${y} C303 ${y} 304 ${dest} 342 ${dest}`,tones[i]+'9a',1.3+f.attn[i][j]*3)))+
    many(rows,(y,i)=>times(6,k=>ln(342,y,393,76+k*26,'#8ba8d943',1.5)+ln(393,76+k*26,439,y,'#b5d8ff52',1.3)))+
    many(rows,(y,i)=>dot(264,y,6,tones[i])+dot(342,y,5.2,tones[i])+dot(439,y,6,tones[i]))+
    times(6,i=>dot(393,76+i*26,4.5,'#b8d5ff'))+
    many(rows,(y,i)=>path(`M480 ${y} C515 ${y} 504 144 552 144`,tones[i],2.4))+
    arrow(542,144,562,144,'#a4eedb',3,8)+
    box(577,100,77,88,'#15404e',17,'#6de3c8',2)+text(616,141,'?','#97f8df',55,750)+
    text(607,68,'下一个','#c7d7f6',22,570)+
    text(356,271,'读前文　→　加工信息','#bfdaff',21,540)
}

export function alphabet(){
  return text(329,24,'共用一份字典',M,23,620)+
    times(6,i=>chip(104+90*i,75,66,letters[i],i===2?W:N,i===2?U:L,55,29)+
      text(104+i*90,126,String(i),i===2?U:M,23,620))+
    path('M284 148 C284 190 329 156 329 195 M284 148 C284 193 419 156 419 195',U,3)+
    times(5,i=>chip(149+i*90,219,63,'hello'[i],i===2||i===3?U:N,i===2||i===3?B:L,49,28)+
      text(149+i*90,266,String(vocab.indexOf('hello'[i])),i===2||i===3?U:M,22,650))
}
export function tasks(){
  return times(4,i=>{
    const y=44+i*66
    return text(54,y,'题 '+(i+1),i===3?S:M,23,620)+
      times(4,j=>chip(160+72*j,y,54,j<=i?labels[j]:'·',j>i?C:j===i?W:N,j===i?U:j>i?'#f4f6f8':B,50,28))+
      arrow(426,y,510,y,i===3?S:C,3)+
      chip(569,y,69,'ello'[i],i===3?W:S,i===3?S:P,50,29)
  })
}

export function lookup(){
  return seq(127,41,'hell',125,3)+
    path('M377 76 C377 96 443 81 443 111 M502 76 C502 99 443 83 443 111',U,3)+
    chip(442,131,147,'编号 2',U,B,45,24)+
    arrow(441,164,441,189,U,3)+text(163,129,'两个 l',U,26,660)+text(163,165,'都取同一行',M,22)+
    many(w.tok[2],(v,i)=>chip(304+138*i,225,123,fmt(v),S,P,53,23))+
    text(442,272,'字母表里可训练的三个数',S,21)
}

export function measure(){
  const row=f.x[3],peak=Math.max(...row.map(Math.abs))
  return text(144,28,'输入的三个数',M,23)+text(495,28,'各自平方',M,23)+times(3,i=>{
    const v=row[i],y=82+i*55
    return ln(137,y-23,137,y+23,C,2)+box(137+Math.min(0,v/peak*109),y-10,Math.abs(v)/peak*109,20,v<0?A:U,6)+
      arrow(279,y,353,y,C,3)+box(396,y-10,210,20,L,6)+box(396,y-10,(v/peak)**2*210,20,S,6)
  })+text(325,254,'三个平方求平均，再开方　≈ '+fmt(f.first.rms[3]),S,24,680)
}
export function scores(){
  const s=f.scores[3],max=Math.max(...s)
  return text(200,23,'匹配分',M,23)+text(533,23,'换成正数',S,23)+
    times(4,i=>{
      const y=71+i*57,v=s[i],x=192*Math.abs(v),value=Math.exp(v)
      return text(43,y,['h₁','e₂','l₃','l₄'][i],v===max?S:N,24,675)+
        box(303-x,y-8,x,16,v===max?S:'#a1b2cd',4)+text(112,y-20,fmt(v),M,18)+
        arrow(346,y,398,y,C,3,9)+box(455,y-8,value*171,16,v===max?S:'#99afd7',5)+
        text(487,y-20,fmt(value),v===max?S:M,18)
    })+ln(304,51,304,261,C,2)
}

function stripe(x,y,list,c){
  return ln(x-62,y,x+62,y,C,2)+many(list,(v,i)=>
    box(x-50+i*39,y-Math.max(0,v*50),22,Math.max(2,Math.abs(v*50)),v<0?A:c,4))
}
export function residual(which){
  const second=which===2
  const a=(second?f.h:f.x)[3], change=(second?f.down:f.projected)[3], out=(second?f.block:f.h)[3]
  return text(92,53,'保留的输入',N,23,620)+stripe(92,109,a,U)+
    path('M173 109 H396 Q420 109 420 133 V144',U,3)+arrow(420,124,420,147,U,3)+
    path('M92 168 V208 H162',U,3)+arrow(137,208,168,208,U,3)+
    stripe(252,208,change,S)+text(252,263,second?'前馈输出':'注意力输出',S,22,650)+
    arrow(334,208,393,183,S,3)+dot(420,173,22,N)+text(420,169,'+',W,29,640)+
    arrow(452,173,489,173,M,3)+stripe(572,173,out,S)+text(570,102,second?'块输出':'加回后',S,24,650)
}
export function normAgain(final){
  const state=final?f.final:f.second
  return text(328,24,final?'每行各算一次，准备打分':'每行只处理自己的三个数',M,22)+
    times(4,i=>{
      const y=73+54*i
      const part=(list,x)=>many(list,(v,j)=>box(x+58*j,y-13,48,27,v<0?'#fde3d4':B,6)+
        box(x+58*j+(v>=0?24:24-13*Math.abs(v)),y-9,Math.abs(v)*13,18,v<0?A:U,3))
      return (i===3?box(18,y-25,624,51,P,10):'')+text(51,y,['h₁','e₂','l₃','l₄'][i],N,23,660)+part(state.x[i],85)+
        arrow(267,y,405,y,C,2)+chip(336,y,103,'÷ '+fmt(state.rms[i],2),i===3?S:M,W,35,20)+
        part(state.out[i],444)
    })
}
export function voteBars(probs,focus,goal=chosen){
 const best=maxIndex(probs),high=Math.max(...probs)
 return times(6,i=>{
   const x=80+i*100,y=213-(probs[i]/high)*127,c=i===goal?S:i===best?A:'#7293c9'
   return box(x-27,y,54,213-y,c,7)+text(x,y-21,pc(probs[i]),i===best||i===goal?c:M,21,650)+
    chip(x,246,55,letters[i],i===goal?S:i===best?A:N,i===goal?P:i===best?F:L,43,26)
 })+text(330,24,focus,M,23,590)+ln(30,214,630,214,C,2)
}

export function shareDiagram(kind){
  const paths=kind==='qkv'?b.paths.map(arr=>arr[3][0]):
    kind==='ffn'?[b.dBlock[3][0],b.mlp[3][0]]:[b.dh[3][0],b.branch[3][0]]
  const names=kind==='qkv'?['Q 路','K 路','V 路']:['直达路径',kind==='ffn'?'前馈路径':'注意力路径']
  return chip(546,146,198,kind==='ffn'?'传回 h 的梯度':'传回的梯度',U,B,55,22)+
    chip(108,146,190,fmt(sum(paths),4),S,P,55,24)+
    text(108,200,'各路相加',S,22,650)+
    many(paths,(value,i)=>{
      const y=paths.length===3?51+i*95:64+i*168,c=[U,purple,S][i]
      return path(`M443 146 C414 146 444 ${y} 399 ${y} M251 ${y} C202 ${y} 244 146 210 146`,c,3)+
        text(326,y-24,names[i],c,20,620)+text(326,y+5,fmt(value,4),c,22,650)
    })+arrow(239,146,208,146,S,3)
}
export function fromCache(){
 const p=f.attn[3],delta=b.dScore[3],peak=Math.max(...delta.map(Math.abs))
 return text(168,27,'取回的权重',M,23)+text(477,27,'对匹配分的梯度',M,23)+
 times(4,i=>{
  const y=75+i*52,d=delta[i]/peak*123
  return text(38,y,['h₁','e₂','l₃','l₄'][i],N,22,660)+
    box(80,y-10,p[i]*506,20,i===1?S:'#8aaddb',5)+arrow(296,y,337,y,C,3,8)+
    box(493+Math.min(0,d),y-10,Math.abs(d),20,d<0?A:U,5)
 })+ln(493,49,493,256,M,2)+text(490,273,'负　←　0　→　正',M,20)
}
export function updateOne(){
 const before=w.tok[2][0],after=round(1).w.tok[2][0]
 return text(330,28,'l 的第一个参数',M,23)+
   ln(45,154,616,154,C,3)+times(17,i=>ln(50+i*35,145,50+i*35,163,C,2))+
   dot(508,154,12,U)+text(508,107,fmt(before,4),U,28,680)+text(508,201,'更新前',M,22)+
   arrow(485,154,168,154,S,5)+text(328,124,'减去 '+fmt(rate,2),S,22,670)+
   dot(146,154,12,S)+text(146,107,fmt(after,4),S,28,680)+text(146,201,'更新后',M,22)+
   text(330,259,'梯度为正，这个参数向左走',S,22)
}
export function oneStep(){
 const after=round(1)
 return text(195,38,'四题平均损失',M,23)+text(489,38,'末题猜 o 的概率',M,23)+ln(338,51,338,257,C,2,'4 8')+
   many([first,after],(st,i)=>{
     const y=104+i*101
     return text(48,y,i?'更新后':'更新前',N,21,580)+
       box(101,y-10,108*st.loss,20,S,5)+text(185,y-33,fmt(st.loss),S,23,640)+
       box(387,y-10,st.f.probs[3][3]*1500,20,A,5)+text(492,y-33,pc(st.f.probs[3][3]),A,23,640)
   })+text(190,257,'下降了',S,23,660)+text(493,257,'也下降了',A,23,660)
}

export function timeline(t){
 const plot=(i,key)=>[85+i*25,226-key(round(i))*152]
 const prob=r=>r.f.probs[3][3],loss=r=>r.loss/2
 const state=round(t)
 return text(168,25,'损失  '+fmt(state.loss),U,24,650)+text(473,25,'猜 o  '+pc(prob(state)),S,24,650)+
  ln(78,226,600,226,C,2)+ln(85,74,85,226,C,2)+ln(585,74,585,226,C,2)+
  text(55,74,'2',U,20)+text(55,226,'0',U,20)+text(623,74,'100%',S,19)+text(623,226,'0%',S,19)+
  many([loss,prob],(key,j)=>{
    const points=Array.from({length:21},(_,i)=>plot(i,key)),c=j?S:U
    return trace(points,c+'35',3)+(t?trace(points.slice(0,t+1),c,4):'')+dot(...points[t],8,c,W)
  })+ln(85+t*25,51,85+t*25,229,M,1.5,'4 7')+
  text(331,264,`更新了 ${t} 次　当前首选 ${proposed(state)}`,N,23,650)
}
export function writing(prefix,probs,next){
 const idx=prefix.length,newWord=prefix+next
 return text(330,24,'模型写出的字母会留在输入里',M,22)+
   times(5,i=>chip(122+i*104,88,78,newWord[i]??'·',i===idx?W:i>idx?C:U,i===idx?S:i>idx?'#f3f6f9':B,67,38))+
   times(6,i=>{
    const x=70+i*104,h=probs[i]*62,isNext=next===letters[i]
    return box(x-27,223-h,54,h,isNext?S:'#96acd4',5)+text(x,247,letters[i],isNext?S:M,24,650)+
      (isNext?text(x,204-h,pc(probs[i]),S,21,670):'')
   })+ln(29,223,631,223,C,2)
}
export function finale(t){
 const state=round(t),v=state.f.probs[3][chosen],color=vocab[chosen]===proposed(state)?'#77f2cd':'#ffd49c'
 return text(330,26,'训练 '+t+' 次后，它会接什么？','#c4ddff',23)+
   times(5,i=>chip(126+i*102,110,84,i===4?proposed(state):labels[i],i===4?'#16283f':W,i===4?color:'#2a4364',86,47))+
   box(84,192,492,16,'#35506f',8)+box(84,192,492*v,16,color,8)+
   text(330,248,`下一格是 o 的概率　${pc(v)}`,color,25,650)
}
