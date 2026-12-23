import {frame as f,choose} from './frames.js'
import {attend} from '../calculations.js'
import {N,M,S,P,A,U,B,L,C,W,box,path,ln,dot,wire,times,many,label,tag,arrow,
  title,foot,rows,sky,mint,ice,pale,gold,cloud,umbrella,pct,fix,softmax} from './art.js'

// 同一张窗边照片贯穿前五幕。水珠可以移到杯子，字条上的时间保持不变。
function photo(x,y,scale,wet=true,cup=false,cut=false) {
  return `<g transform="translate(${x} ${y}) scale(${scale})">`+
    box(0,0,288,204,wet&&!cup?'#aaccdf':'#bbe6ff',14)+
    (wet&&!cup?cloud(76,40,true,.68):dot(70,39,19,gold))+
    path('M0 117 Q48 74 83 101 Q142 48 222 111 L288 93 V163 H0Z','#7db7b6',1,'','#7db7b6')+
    path('M0 144 Q80 112 164 134 Q233 93 288 136 V171 H0Z','#548e96',1,'','#548e96')+
    ln(149,53,149,129,N,11)+times(4,j=>path('M'+(138-4*j)+' '+(62+j*15)+' q'+(11+4*j)+' -4 '+(22+8*j)+' 0',N,5))+
    box(0,143,288,39,'#73b6d7',0)+times(3,j=>ln(15+30*j,152+j*8,55+29*j,152+j*8,pale,2))+
    ln(186,2,186,172,W,6)+box(0,178,288,26,'#d6a375',5)+
    box(204,104,60,83,'#e9f9ff',13,'#82abc2',2)+box(211,131,46,50,'#a0cbee',8)+
    ln(208,107,260,107,W,4)+box(14,146,108,45,'#fff4d6',6)+label(68,168,'14:20',N,94,25)+
    (wet?times(5,j=>{
      const [a,b]=cup?[[218,139],[248,151],[232,160],[245,174],[221,174]][j]:
        [[27,109],[53,85],[82,118],[112,69],[146,93]][j]
      return path(`M${a} ${b-10} q-12 16 0 16 q12 0 0 -16Z`,W,1.3,'',U)
    }):'')+
    (cut?ln(144,0,144,204,N,3,'5 6')+ln(0,102,288,102,N,3,'5 6')+
      times(4,i=>dot(15+i%2*144,15+Math.floor(i/2)*102,13,N)+label(15+i%2*144,15+Math.floor(i/2)*102,i+1,W,24,16)):'')+'</g>'
}
function unchanged(wet) {
  return photo(20,39,1,wet)+arrow(326,139,400,139,wet?C:sky)+
    tag(522,85,222,'出门带什么？',wet?U:pale,wet?B:ice,52)+
    tag(522,184,222,'带上墨镜',wet?A:gold,wet?L:ice,57)+
    label(330,271,'模型只收到了文字',wet?M:mint)
}
function pieces() {
  return photo(10,42,1,true,false,true)+times(4,i=>{
    const y=49+i*63
    return wire(304,69+45*i,405,y,C,2)+tag(431,y,47,i+1,U,B,43)+
      times(3,j=>{
        const v=[[.9,.2,.45],[.4,.25,.6],[.1,.94,.3],[.2,.3,.86]][i][j]
        return box(474+j*57,y-18,49,36,L,6)+box(474+j*57,y+18-36*v,49,36*v,[U,S,A][j],5)
      })
  })+label(538,279,'每块变成 3 个数',S,241,19)
}
const labels=['窗外','时刻','水杯']
export function readClues(cup,time) {
  // 显式给出这个小例子的投影。两个坐标分别编码雨和时间。
  const query=time?[0,2]:[2,0]
  const keys=[[cup?0:2,0],[0,2],[0,0]]
  const values=[[cup?0:1,0],[0,1],[0,0]]
  const a=attend(query,keys,values)
  const residual=[a.output[0]-.5,a.output[1]-(time ? .5 : 1.5)]
  const hidden=residual.map(x=>Math.max(0,x))
  const features=residual.map((x,j)=>x+hidden[j])
  const probs=softmax([...features.map(x=>4*x),0])
  return {...a,query,keys,values,residual,hidden,features,probs,answer:['记得带伞','14:20 出发','看不出下雨'][probs.indexOf(Math.max(...probs))]}
}
function focus(cup,time,model) {
  return title(time?'Q　几点出发？':'Q　出门带什么？')+photo(11,58,.85,true,cup)+
    many([[82,110],[116,202],[206,167]],([x,y],i)=>{
      const p=model.weights[i],k=p>.5?S:U
      return dot(x,y,7,k,W,3)+wire(x,y,351,80+i*63,k+'bc',2+p*9)+
        tag(399,80+i*63,89,labels[i],k,p>.5?P:B,46)+
        box(459,69+i*63,107,22,L,6)+box(459,69+i*63,p*107,22,k,6)+label(612,80+i*63,pct(p),k,86,21)
    })+foot('把注意力分给三处线索，合计 100%')
}
function process(m,time) {
  const k=time?1:0
  return title('跟踪「'+(time?'时间':'雨')+'」这一条线索')+
    many([['读回',m.output[k]],['加回问题',m.residual[k]],['加工后',m.features[k]]],([name,val],j)=>{
      const x=91+159*j
      return tag(x,95,138,name,U,B)+label(x,168,fix(val),val>0?S:A,135,28)+arrow(x+58,166,x+93,166,C,3,7)
    })+box(512,57,137,159,P,14)+
    (m.answer==='记得带伞'?umbrella(580,115):label(580,120,time?'14:20':'？',S,118,35))+
    label(580,191,m.answer,S,130,21)+foot('最终候选中，「'+m.answer+'」排第一')
}
const days=['杭州出发','游西湖','去灵隐','看展','登山','访古镇','杭州返程']
function locate(day) {
  const ranks=days.map((s,i)=>({i,score:Number(s.includes('杭州'))+Number(s.includes(day?'返程':'出发'))*2}))
  const top=ranks.sort((a,b)=>b.score-a.score).slice(0,2).map(r=>r.i)
  return title('先找「杭州」和「'+(day?'返程':'出发')+'」')+
    many(days,(s,i)=>{
      const x=54+i*92,hot=top.includes(i),c=hot?S:M
      return box(x-41,65,82,102,hot?P:L,10)+label(x,94,'第'+(i+1)+'天',c,78,19)+
        label(x,137,s,c,77,19)+(hot?wire(x,170,330,214,c,3):'')
    })+tag(330,246,358,day?'第 7 天　18:10 返回':'第 1 天　14:20 出发',W,S,51)
}

export default function models({cup=0,query=0,day=0}={}) {
  const m=readClues(cup,query), q=query?'几点出发':'出门带什么'
  const detail='用两维教学向量演算。Q = ['+m.query+']。和 K 点积除以 √2 后得到匹配分。softmax 把分数转成份额，再按份额混合 V，读回 ['+m.output.map(fix).join('，')+']。'
  const trace=[['线索','键 K','匹配分','份额','值 V'],...labels.map((s,i)=>
    [s,'['+m.keys[i]+']',fix(m.scores[i]),pct(m.weights[i]),'['+m.values[i]+']'])]
  const contextual='模型回答「'+m.answer+'」后，再问「哪天回？」'
  return [
    [f('试一张晴天照片','一张雨天照片，怎么变成一句「记得带伞」？','先传一张晴天照，问「出门带什么？」它建议带墨镜。',unchanged(false),
      '答案很合理。把文字原封不动留着，只换照片试试。','这段对照固定解码方式，开头的助手只接收文字。图片画在聊天窗口里，尚未编码进输入序列。',{night:true}),
     f('换成雨天','我换了照片，它的回答却没变','窗上多了水珠。沿着箭头看，问题和答案都和刚才一样。',unchanged(true),
      '人能看见变化，模型收到的输入却一模一样。先给它一条读图的路。','只把图片文件放在问题旁，语言模型仍只能处理文字向量。需要先从视觉编码器取出图像特征。')],
    [f('切开照片','给四块画面各留一个位置','沿虚线切成四块。每块先提取特征，再投影成和文字一样宽的一排数。',pieces(),
      '照片也有了四个能和文字并排放的位置。','以宽度 3 演示维度对齐。图像块经过编码后，各自乘投影矩阵，输出 4 × 3。真实视觉模型可以保留更多图块。'),
     f('排进同一行','把图片和问题送进同一个模型','蓝色是四个图块，绿色是五个字。每格都有三个数。',rows('最后一个字可以读前面的图块和文字',[['输入',['图1','图2','图3','图4',...'出门带什么'],j=>j<4?0:1],['宽度',Array(9).fill('3'),j=>j<4?0:1]],'4 格图片 + 5 格文字 = 9 格'),
      '排好以后，还有个问题。右下角的水珠和左上角的水珠意思一样吗？','这里只画语言侧的输入，省略边界标记。宽度对齐后可以做注意力计算。因果模型里，图像排在文字前面才能被后面的提问读取。',{step:2})],
    [f('移动水珠','水珠在窗外，还是在杯壁上？','移动水珠，再看它和哪件东西落在同一区域。时间字条始终留在原处。',
      photo(18,42,1,true,cup,true)+arrow(319,137,383,137,C)+tag(508,97,232,cup?'右下 · 杯壁':'左上 · 窗外',U,B)+
        tag(508,178,232,cup?'可能只是冷饮':'窗外有雨迹',S,P)+foot('同一特征 + 不同位置 → 不同线索'),
      cup?'杯子有水珠不代表外面下雨。下一步会把窗外的雨信号设为 0。':'把水珠放回窗外。下一步会把这条雨信号设为 1。',
      '位置编码让模型区分图块的空间关系。这里手工指定两个位置对应的语义，模拟视觉编码器融合邻近特征后的结果。位置本身不能判断天气。',{choice:choose('cup','水珠在哪里','窗玻璃上','冷饮杯上')})],
    [f('提出问题','问法变了，模型会看向哪里？','只追踪三处线索。保持画面不动，切换问题，看哪条线变粗。',focus(cup,query,m),
      query?'时刻字条得到最多关注。它写着 14:20。':cup?'没有明显的雨线索，三处都没有匹配优势。':'窗外的线索占 '+pct(m.weights[0])+'。接下来要把它用到回答里。',detail,
      {trace,choice:choose('query','问照片','出门带什么','几点出发')})],
    [f('写回问题','线索怎样变成「'+m.answer+'」？','你问「'+q+'」。读回的线索先加回原来的问题，再经过一层加工。',process(m,query),
      '本次回答是「'+m.answer+'」。改变上一幕的问题或水珠的位置，答案也会重算。',
      detail+'\n这里演示一个简化的残差块。问题底数为 [−0.5，'+(query?'−0.5':'−1.5')+']。第一次相加得到 ['+m.residual.map(fix).join('，')+']，再加上 ReLU 保留的正值。两个分量乘 4，第三个候选得分固定为 0，取分数最高者。省略归一化。',{trace:[['候选','记得带伞','14:20 出发','看不出下雨'],['概率',...m.probs.map(pct)]]})],
    [f('再追问一句','照片还要从头算吗？',contextual,rows('保留蓝色部分，只计算绿色部分',[['上轮',['图1','图2','图3','图4','提问','回答','·','·','·'],j=>j<6?0:-1],['追问',['图1','图2','图3','图4','提问','回答','哪','天','回'],j=>j<6?0:1]],'可以继续读照片，但照片没有返程日期'),
      '旧位置的键和值可以接着读。即使算得再快，也没法从车票时间推断哪天回。','这里把上轮的整段文字折叠成两组。固定模型、旧输入与位置，保存各层已处理位置的 K、V。追问时只为新增词算新的 K、V。')],
    [f('补上七天行程','七天行程里，先翻哪两页？','先给每天打粗分，选出两个候选，再从原文核对车次时间。',locate(!day),
      '问'+(day?'出发':'返程')+'就先读第 '+(day?1:7)+' 天。行程齐了，下一步要让模型学会读大量这样的资料。',
      '粗筛演示给「杭州」1 分，给目标词 2 分。只保留得分最高的两页，再细读原文。真实 DSA 用学到的索引器筛选位置，漏选的证据无法靠后面的注意力取回。',{choice:choose('day','查哪项行程','返程时间','出发时间')})]
  ]
}
