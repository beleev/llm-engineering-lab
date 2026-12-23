import { box,dot,text,ln,arrow,wire,path,times,many,label,trace } from './ink.js'

const mint='#86eed8', sky='#96b9ff', gold='#ffc676', lilac='#ceb3ff', pale='#d6e7ff'
const ice='#243f61', sea='#12454d', shade='#345474', colors=[sky,lilac,mint,gold]
const caption=(x,y,s,c=pale,w=220,n=24)=>label(x,y,s,c,w,n)
const windowBox=(x,y,w,h,c=sky,bg=ice)=>box(x,y,w,h,bg,17,c,2)
function weather(x,y,scale=1,rain=true) {
  return `<g transform="translate(${x} ${y}) scale(${scale})">`+
    dot(26,-15,19,gold)+dot(-8,-4,24,pale)+dot(16,4,17,pale)+dot(-29,5,15,pale)+
    box(-30,1,47,19,pale,5)+(rain?times(3,j=>ln(-19+18*j,30,-24+18*j,41,sky,5)):'')+'</g>'
}
function umbrella(x,y,s) {
  return `<g transform="translate(${x} ${y}) scale(${s})">`+
    path('M0,-46 V30 Q0,52 -17,42 Q-22,39 -22,33',pale,5)+
    path('M-47,0 Q-45,-39 0,-39 Q45,-39 47,0 Q23,-13 16,0 Q0,-13 -16,0 Q-28,-13 -47,0Z',mint,2,'',mint)+
    path('M-16,0 Q-14,-29 0,-39 Q14,-29 16,0',sea,2)+'</g>'
}
export function modelArt(done) {
  return caption(87,30,'一张图')+windowBox(15,66,146,140)+weather(88,133,1.24)+
    times(3,j=>ln(51+j*36,66,51+j*36,206,'#6788ae',1)+ln(15,101+j*35,161,101+j*35,'#6788ae',1))+
    caption(331,30,'多头注意力')+times(4,j=>{
      const y=75+41*j
      return wire(161,85+34*j,237,y,colors[j],3)+dot(238,y,8,colors[j])+
        times(4,k=>wire(244,y,406,75+41*k,j===(k+1)%4?colors[j]:shade,j===(k+1)%4?4:1.6))+
        wire(417,y,510,137,colors[j],3)
    })+times(4,j=>dot(414,75+41*j,9,colors[j]))+caption(576,30,'回答')+
    windowBox(510,66,133,140,mint,sea)+(done?umbrella(577,136,1):caption(577,131,'？',mint,100,58))+
    caption(330,262,done?'图像也能加入同一条序列':'图里的雨滴，怎样传到最后一个词？',mint,630)
}
export function trainArt(done) {
  return caption(80,21,'一批数据')+caption(321,21,'各算一份')+caption(564,21,'合成一步')+
    times(4,j=>{
      const y=68+52*j, c=colors[j]
      return box(26,y-18,106,36,c,10)+times(4,k=>box(36+k*22,y-10,15,20,ice,4))+
        arrow(142,y,211,y,c,3,9)+windowBox(222,y-22,194,44,c)+
        box(242,y-12,31,24,c,5)+times(3,k=>ln(237,y-7+k*7,278,y-7+k*7,c,2))+
        caption(345,y,'GPU '+(j+1),pale,108,21)+wire(416,y,519,145,c,3)
    })+windowBox(511,87,106,116,mint,sea)+
    caption(564,144,done?'均值':'Σ',mint,87,40)+
    caption(332,271,done?'收到相同的平均梯度，做相同的更新':'算力分开，参数怎样保持一致？',pale,590)
}
export function tuneArt(done) {
  const lengths=done?[70,205,83]:[172,80,110]
  return caption(90,28,'看一道题')+windowBox(16,67,148,142)+weather(89,126)+
    caption(90,184,'带什么？',pale,125,21)+
    caption(287,28,'候选回答')+caption(531,28,'模型的偏好')+
    many(['墨镜','雨伞','帽子'],(s,i)=>{
      const y=74+i*65,c=i===1?mint:sky
      return wire(165,135,227,y,c,3)+windowBox(227,y-23,119,46,c,i===1?sea:ice)+
        caption(286,y,s,c)+box(378,y-12,218,24,ice,8)+box(378,y-12,lengths[i],24,c,8)+
        (i===1?caption(624,y,'✓',mint,40,29):'')
    })+caption(330,263,done?'把任务能力装进可替换的补丁':'给出示范，再比较两个回答',mint,580)
}
export function inferArt(done) {
  const used=[0,0,-1,-1,1,1,1,1,2,2,2,-1,0,2,-1,1]
  if (done) for (const i of [2,3,11]) used[i]=3
  return caption(91,23,'同时提问')+caption(354,23,'显存里的页')+caption(573,23,'逐字回复')+
    times(4,j=>{
      const y=73+52*j,c=colors[j]
      return dot(39,y-6,10,c)+path(`M20,${y+16} q19,-29 38,0`,c,6)+
        box(72,y-16,82,33,ice,9,c)+times(3,k=>dot(93+k*18,y,4,c))+
        wire(155,y,251,82+43*j,c,2.5)+
        (done||j!==3?arrow(456,y,501,y,c,3,8)+times(done?4-j%2:[2,4,3][j],k=>box(515+32*k,y-16,25,32,c,6)):caption(573,y,'等待…',gold,130,22))
    })+windowBox(245,52,211,195,'#729ccf','#162945')+
    many(used,(k,j)=>box(258+j%4*47,65+Math.floor(j/4)*43,42,38,k===-1?shade:colors[k],6))+
    caption(330,270,done?'空位让给下一位，就不用整批等齐':'还空四格，能放下连续三格吗？',mint,590)
}
export function agentArt(done) {
  return caption(80,29,'用户')+caption(321,29,'助手')+caption(577,29,'天气工具')+
    windowBox(8,84,145,108)+caption(80,116,'去杭州',pale,123,23)+caption(80,158,'带伞吗？',pale,125,22)+
    arrow(163,136,229,136,sky,3)+windowBox(239,65,163,146,mint,sea)+
    (done?umbrella(320,136,1.13):box(270,107,102,62,ice,18,mint,3)+dot(299,138,8,mint)+dot(344,138,8,mint)+ln(320,106,320,93,mint,3)+dot(320,90,5,gold))+
    path('M403 106 Q458 59 517 100',lilac,3)+path('M503 101 L517 100 L514 86',lilac,3)+
    path('M524 171 Q468 223 408 174',mint,3)+path('M423 173 L408 174 L411 187',mint,3)+
    caption(454,57,'查询',lilac,76,20)+caption(464,225,'回执',mint,76,20)+
    windowBox(523,85,123,105,gold)+weather(585,132,.97)+
    caption(320,266,done?'有了可核对的结果，再交给用户':'先查预报，再决定怎样回答',mint,590)
}

export function book(number,path,art,intro,outro,lessons) {
  const make=([question,lead,result],done)=>({
    name:done?'阶段回顾':'第'+number+'阶段总览', crumb:done?'把线索连起来':'从一个问题开始',
    meta:Object.keys(lessons).length+' 章',question,lead,draw:()=>[art(done),result],
  })
  return { path,overview:make(intro,false), review:make(outro,true),lessons }
}
