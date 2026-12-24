import {choose, note} from './frames.js'
import { lesson as f,diagram } from './teaching.js'
import { projectPatch,matchClues,pickAnswer } from './vision.js'
import {attend} from '../calculations.js'
import {pct,fix,softmax} from '../course/ink.js'
import {ink,gray,blue,sea,amber,white,orange,ceramic,glass,part,tap,local,oval,
  key,deck,robot,weather,parasol,cable,down,shadow,slab,box,dot,path,ln,label,times,many} from './art.js'

// 同一扇窗。切片直接取自原画的四个区域，时间和杯子始终在同一个位置。
function landscape(wet,cup) {
  return box(0,0,288,204,wet&&!cup?'url(#ice)':'url(#sky)',9)+
    weather(51,43,.62,wet&&!cup)+
    path('M0 99Q40 54 83 89Q149 26 218 96L288 71V160H0Z','none',0,'','#7296b1')+
    path('M0 113Q55 78 94 111Q128 86 162 107Q208 58 288 118V163H0Z','none',0,'','#338e90')+
    box(0,131,288,54,'#67bdda',0)+times(6,i=>ln(10+i*37,139+(i%3)*14,35+i*37,139+(i%3)*14,'#c3f9ff',2))+
    ln(145,50,145,132,ink,4)+
    times(5,i=>local(145,66+i*13,.58+i*.13,box(-12,0,24,12,'#884e38',0)+
      ln(-6,4,-6,9,'#ffd99d',4)+ln(6,4,6,9,'#ffd99d',4)+path('M-20 0Q-9 1 0 -9Q9 1 20 0',ink,3,'',ink)))+
    ln(192,1,192,173,white,7)+ln(199,1,199,173,'#ffffff75',3)+box(0,174,288,30,'#e2ab70',6)+
    shadow(238,189,50,10)+box(210,111,53,76,'#b4edfaad',10,white,3)+
    box(215,134,43,48,'#67c3f0',6)+oval(236,134,21,4,'#bbfaff')+oval(236,112,25,6,'#e3faff')+
    ln(220,122,220,169,'#ffffff9c',4)+box(18,144,107,46,'#fff1bd',6)+box(56,140,32,8,'#ffcb6f',2)+
    (wet?many(cup?[[220,143],[247,147],[231,162],[249,174]]:[[23,83],[71,70],[112,43],[93,91]],([x,y])=>
      path('M'+x+' '+(y-10)+'q-12 17 0 17q12 0 0 -17Z',white,1.2,'','#2078e9')+dot(x-2,y+1,1.7,white)):'')
}
function photo(x,y,s=1,wet=true,cup=false,cut=false) {
  return part('photo',slab(x-9,y-9,288*s+18,204*s+18,ceramic,14,7)+
    local(x,y,s,landscape(wet,cup)+(cut?ln(144,0,144,204,ink,2.5,'5 5')+ln(0,102,288,102,ink,2.5,'5 5'):''))+
    label(x+71*s,y+168*s,'14:20',ink,99*s,24*s))
}
function patch(i,x,y,w) {
  const h=w*102/144
  return part('patch'+i,slab(x-w/2-3,y-h/2-3,w+6,h+6,ceramic,6,3)+
    '<svg x="'+(x-w/2)+'" y="'+(y-h/2)+'" width="'+w+'" height="'+h+'" viewBox="'+
      (i%2*144)+' '+(i>1?102:0)+' 144 102" overflow="hidden">'+landscape(true,false)+'</svg>'+
    (i===2?label(x,y+h*.65-h/2,'14:20',ink,w*.64,w*.17):''))
}
function unchanged(wet) {
  return deck(sea)+photo(29,35,.94,wet)+key(475,46,'出门带什么？',262,48,blue,white,23)+
    robot(402,155,.73)+label(541,93,'只收到文字',gray,191,19)+
    part('glasses',path('M483 138Q489 180 525 165L536 139Q543 134 553 139L562 165Q603 179 606 138Q569 126 542 135Q513 127 483 138',ink,3,'',glass)+
      ln(500,157,518,139,'#7dd3f8',4)+ln(568,157,586,139,'#7dd3f8',4)+label(544,204,'带上墨镜',amber,193,23))
}
function pieces() {
  return photo(16,46,.92,true,false,true)+many([[.9,.2,.45],[.4,.25,.6],[.1,.94,.3],[.2,.3,.86]],(arr,i)=>{
    const y=42+i*67
    return cable(297,72+i*45,345,y,blue,3)+patch(i,391,y,69)+
      many(arr,(v,j)=>slab(458+j*61,y-20,49,40,ceramic,6,4)+box(461+j*61,y+18-36*v,43,36*v,[blue,sea,orange][j],4))
  })
}
function sequenceRow(cache=false) {
  const names=cache?['提问','回答','哪','天','回']:[...'出门带什么']
  return deck(sea)+label(163,35,cache?'旧图块还在':'照片切成四块',blue,292,22)+
    label(474,35,cache?'只追加三个字':'问题排在后面',sea,293,22)+
    times(9,j=>{
      const x=58+j*68,old=j<(cache?6:4),c=old?blue:sea
      return (j<4?patch(j,x,98,57):key(x,98,names[j-4],60,46,c,white,25))+
        ln(x,130,x,151,c,3)+slab(x-27,152,54,44,glass,8,4)+
        (cache?label(x,174,j<6?'读':'算',j<6?'#c6e1ff':'#7bf9d8',45,21):
          times(3,k=>box(x-20+k*14,161,11,26,old?'#75a3ff':'#34e4bd',3)))
    })+label(330,222,cache?'读 6 组旧记录　＋　新算 3 组':'每个位置都装下 3 个数',ink,509,21)
}
function inspect(cup) {
  const x=cup?284:92,y=cup?188:78
  return photo(26,26,1.1,true,cup,true)+
    part('lens',dot(x,y,48,'#ffffff18',white,6)+dot(x,y,51,'none',blue,3)+
    ln(x+36,y+36,x+66,y+66,ink,10))+
    cable(x+56,y,398,78,sea)+
    key(514,78,cup?'右下 · 杯壁':'左上 · 窗外',215,52,sea,white)+
    label(517,161,cup?'可能只是冷饮':'窗外有雨迹',ink,232,25)+
    label(517,208,'雨信号　'+(cup?0:1),sea,226,23)+
    tap(0,box(26,26,158,112,'transparent'))+tap(1,box(184,138,158,112,'transparent'))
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
function focus(cup,time,m) {
  return photo(21,52,.96,true,cup)+key(498,33,time?'几点出发？':'出门带什么？',263,44,blue,white,22)+
    many([[0,128,101],[2,274,188],[1,141,235]],([i,x,y],row)=>{
      const p=m.weights[i],c=p>.5?sea:blue,y2=101+row*67
      return dot(x,y,6,c,white,2)+cable(x+7,y,356,y2,c,2+p*8)+key(412,y2,labels[i],89,43)+
        box(472,y2-10,88,20,'#cfdef2',6)+part('focus'+i,box(472,y2-10,p*88,20,c,6))+
        label(609,y2,pct(p),c,85,20)
    })+tap(0,box(25,56,112,87,'transparent'))+tap(1,box(34,190,109,41,'transparent'))
}
function process(cup,m,time) {
  const k=time?1:0
  return deck(sea)+photo(35,79,.57,true,cup)+
    many([['读回',m.output[k]],['加回问题',m.residual[k]],['加工后',m.features[k]]],([name,v],i)=>{
      const y=61+66*i
      return (i===0?cable(209,132,247,y,blue):down(416,y-38,416,y-26,sea,2))+label(304,y,name,gray,101,19)+
        key(416,y,fix(v),101,45,v>0?sea:ceramic,v>0?white:ink,22)
    })+cable(474,193,503,115)+
    (m.answer==='记得带伞'?parasol(568,115,.87):key(569,115,time?'14:20':'?',115,59,blue,white,28))+
    label(563,185,m.answer,sea,151,22)
}
const days=['杭州出发','游西湖','去灵隐','看展','登山','访古镇','杭州返程']
export function selectDays(mode) {
  const target=mode===1?'出发':'返程'
  // 第三组只改变索引，细读时用的七页原文不变。同分按日期排序。
  const ranks=days.map((page,i)=>{
    const indexed=mode===2 && i===6?'':page
    return {i,score:Number(indexed.includes('杭州'))+2*Number(indexed.includes(target))}
  })
  const top=ranks.slice().sort((a,b)=>b.score-a.score).slice(0,2).map(r=>r.i)
  const hit=top.find(i=>days[i].includes(target))
  const answer=hit===undefined?'缺少返程依据':hit===6?'第 7 天　18:10 返回':'第 1 天　14:20 出发'
  return {target,ranks,top,hit,answer}
}
function locate({ranks,top,hit,answer}) {
  const left=Math.min(...top)
  return many(days,(s,i)=>{
    const x=54+i*92,hot=top.includes(i),won=i===hit,c=won?sea:hot?blue:gray
    const page=slab(x-43,28,86,131,ceramic,9,5)+box(x-43,28,86,37,c,7)+
      ln(x-23,20,x-23,36,ink,5)+ln(x+23,20,x+23,36,ink,5)+label(x,49,'第'+(i+1)+'天',white,78,18)+
      label(x,95,s,c,81,18)+label(x,134,ranks[i].score+' 分',c,74,20)+
      (hot?down(x,171,i===left?231:429,209,c,won?5:3):'')
    return i===6||i===0?tap(i===6?0:1,page):page
  })+key(330,241,answer,311,49,hit===undefined?amber:sea,white,23)
}

export default function models({cup=0,query=0,day=0}={}) {
  const m=readClues(cup,query), q=query?'几点出发':'出门带什么'
  const detail='用两维教学向量演算。Q = ['+m.query+']。和 K 点积除以 √2 后得到匹配分。softmax 把分数转成份额，再按份额混合 V，读回 ['+m.output.map(fix).join('，')+']。'
  const trace=[['线索','键 K','匹配分','份额','值 V'],...labels.map((s,i)=>
    [s,'['+m.keys[i]+']',fix(m.scores[i]),pct(m.weights[i]),'['+m.values[i]+']'])]
  const route=selectDays(day)
  const {target,top,hit,answer}=route
  const contextual='模型回答「'+m.answer+'」后，再问「哪天回？」'
  return [
    [f('试一张晴天照片','一张雨天照片，怎么变成一句「记得带伞」？','先传一张晴天照，问「出门带什么？」它建议带墨镜。',diagram(unchanged(false),'沿连线看模型收到什么','文字进去了，照片还在外面'),
      '答案很合理。把文字原封不动留着，只换照片试试。','这段对照固定解码方式，开头的助手只接收文字。图片画在聊天窗口里，尚未编码进输入序列。',{
      note:note('先检查它能看到什么', '助手说带墨镜，恰好符合晴天。先别给它打满分，看看哪条信息真的进了模型。', '沿输入路径检查',
        [['聊天窗口','文字和照片'],['模型收到','只有文字'],['回答','带墨镜']], '保持问题和生成方式不变，换一张照片。这样才知道回答有没有用上图像。')}),
     f('换成雨天','我换了照片，它的回答却没变','窗上多了水珠。注意小助手收到的文字。答案和刚才一样。',diagram(unchanged(true),'换成雨天，仍只有文字进来','输入没变，回答也没变',amber),
      '人能看见变化，模型收到的输入却一模一样。先给它一条读图的路。','只把图片文件放在问题旁，语言模型仍只能处理文字向量。需要先从视觉编码器取出图像特征。',{
      note:note('换一张图做对照', '人能看到窗上的水珠。模型两次收到的文字却完全相同，计算第一步就没有差别。', '只改变照片',
        [['照片','晴天','雨天'],['图像输入','0 格','0 格'],['建议','墨镜','墨镜']], '要让雨天改变回答，先把像素变成模型能读取的一组数。')})],
    [f('切开照片','给四块画面各留一个位置','沿虚线切成四块。每块先提取特征，再投影成和文字一样宽的一排数。',diagram(pieces(),'从左上角的窗户开始追踪','一个图块对应一行特征',sea),
      '照片也有了四个能和文字并排放的位置。','以宽度 3 演示维度对齐。图像块经过编码后，各自乘投影矩阵，输出 4 × 3。真实视觉模型可以保留更多图块。',{
      closeups:[projectPatch()],note:note('把图块变成向量', '沿两条虚线切开照片。视觉编码器先为每块提取特征，再用同一个投影矩阵调整宽度。', '每个图块占一行',
        [['图块','2 × 2'],['每行数字','3 个'],['输出形状','4 × 3']], '这里的 3 是教学宽度。它和文字向量一样宽，后面才能放进同一张表。')}),
     f('排进同一行','把图片和问题送进同一个模型','蓝色是四个图块，绿色是五个字。每格都有三个数。',diagram(sequenceRow(),'4 块图片排在 5 个字前面','最后一字能读到全部 9 格',sea),
      '排好以后，还有个问题。右下角的水珠和左上角的水珠意思一样吗？','这里只画语言侧的输入，省略边界标记。宽度对齐后可以做注意力计算。因果模型里，图像排在文字前面才能被后面的提问读取。',{step:2,
      note:note('图片排在问题之前', '把四行图像向量放在问题前面。每个字只能向前看，最后一个字能读到全部图块。', '把两段接起来',
        [['图片','4 × 3'],['问题','5 × 3'],['合在一起','9 × 3']], '拼接增加了位置数，每个位置仍有三个分量。排在问题后面的图块无法被前面的字读取。')})],
    [f('移动水珠','水珠在窗外，还是在杯壁上？','只移动同样的水珠。对照水珠旁边的物体，看看它还能不能作为下雨的线索。',
      diagram(inspect(cup),cup?'水珠和杯壁在同一个图块':'水珠和窗户在同一个图块',cup?'窗外没有雨迹，信号为 0':'窗外有雨迹，信号为 1',sea),
      cup?'杯壁上的水珠说明不了窗外的天气。要用这张图继续，可以直接选「冷饮杯上」。':'只有窗外的水珠能提供这个例子里的雨信号。把它移到一样亮的杯壁上看看。',
      '位置编码让模型区分图块的空间关系。这里手工指定两个位置对应的语义，模拟视觉编码器融合邻近特征后的结果。位置本身不能判断天气。',{resume:cup?'用杯壁图提问':'用窗外图提问',choice:{...choose('cup','水珠在哪里','窗玻璃上','冷饮杯上'),actions:['移到窗外','移到杯壁']},
      note:note('水珠落在什么地方', '相同的水珠出现在不同物体上，含义就会变。移动水珠，看看哪条线索还能用。', '当前位置对应的线索',
        [['水珠',cup?'杯壁':'窗外'],['雨信号',cup?0:1],['字条时间','14:20']], '位置编码保留相对位置。这里手工指定信号，真实模型还要结合相邻图块识别物体。')})],
    [f('提出问题','问法变了，模型会看向哪里？','只追踪三处线索。保持画面不动，切换问题，看哪条线变粗。',diagram(focus(cup,query,m),query?'问时间，追踪下方的字条':'问带什么，追踪窗外的雨迹',labels[query]+'分到 '+pct(m.weights[query]),sea),
      query?'时刻字条得到最多关注。它写着 14:20。':cup?'没有明显的雨线索，三处都没有匹配优势。':'窗外的线索占 '+pct(m.weights[0])+'。接下来要把它用到回答里。',detail,
      {trace,closeups:[matchClues(m,query)],resume:query?'用时间作答':'用天气作答',choice:{...choose('query','问照片','出门带什么','几点出发'),actions:['问带什么','改问时间']},
      note:note('拿问题去匹配线索', '问题给出查询 Q，线索带着键 K。点积越大，两者越匹配。把分数缩放后用 softmax 分成份额。', 'Q = ['+m.query+'] 时的注意力',
        labels.map((s,i)=>[s,'['+m.keys[i]+']',pct(m.weights[i])]), '用这些份额加权混合各自的值 V，读回 ['+m.output.map(fix).join('，')+']。切换问题再看。')})],
    [f('写回问题','线索怎样变成「'+m.answer+'」？','你问「'+q+'」。沿右边向下看，读回的数减去 0.5，正数再加一次。',diagram(process(cup,m,query),'把读回的线索加到问题上',fix(m.output[query])+' − 0.5 ≈ '+fix(m.residual[query]),sea),
      '本次回答是「'+m.answer+'」。改变上一幕的问题或水珠的位置，答案也会重算。',
      detail+'\n这里演示一个简化的残差块。问题底数为 [−0.5，'+(query?'−0.5':'−1.5')+']。第一次相加得到 ['+m.residual.map(fix).join('，')+']，再加上 ReLU 保留的正值。两个分量乘 4，第三个候选得分固定为 0，取分数最高者。省略归一化。',{closeups:[pickAnswer(m)],trace:[['候选','记得带伞','14:20 出发','看不出下雨'],['概率',...m.probs.map(pct)]],
      note:note('把线索加回问题', '保留原来的问题，先加上刚读到的线索。接着让正的分量再加一次，负的分量保持不变。', '简化的残差块',
        [['相加后',...m.residual.map(fix)],['加工后',...m.features.map(fix)]], '把两项各乘 4，和第三个候选的 0 分比较。本次最高分对应「'+m.answer+'」。')})],
    [f('再追问一句','照片还要从头算吗？',contextual,diagram(sequenceRow(true),'旧位置看不见后加的三个字','保留旧键值，少算 6 组',sea),
      '旧位置的键和值可以接着读。即使算得再快，也没法从车票时间推断哪天回。','这里把上轮的整段文字折叠成两组。固定模型、旧输入与位置，保存各层已处理位置的 K、V。追问时只为新增词算新的 K、V。',{
      note:note('追问时复用旧结果', '只追加「哪天回」时，前文各位置看不到后来的字，已经算好的键和值可以留着。', '图中每格代表一组输入',
        [['可复用','6 格'],['新输入','3 格'],['能读取','9 格']], '这份记录叫 KV 缓存。它能省掉重复计算。要回答返程日期，还得补充行程。')})],
    [f('补上七天行程','七天行程里，先翻哪两页？',day===2?'仍然查返程。第 7 天的索引丢了，原文还在。看它能不能进入前两名。':
      '索引里有「杭州」加一分，有「'+target+'」再加两分。只翻开得分最高的两页。',diagram(locate(route),'只翻第 '+(top[0]+1)+' 和第 '+(top[1]+1)+' 天',hit===undefined?'原文在，索引却漏掉了它':'从原文读出'+target+'时间',hit===undefined?amber:sea),
      hit===undefined?'第 7 天落选。即使细读完全正确，也只能说证据不足。':'从两页原文中读到「'+answer+'」。试试让索引漏掉返程页。',
      '粗筛用关键词模拟稀疏注意力的索引器。同分优先选较早的页。只有入选页面的原文进入细读，才能取出具体时刻。真实 DSA 用学习到的分数选取位置，每次查询都要重新筛选。',{
      choice:{...choose('day','查哪项行程','返程时间','出发时间','漏掉返程页'),actions:['查返程','改查出发','漏掉第 7 天']},
      trace:[['页码','索引得分','进入细读','原文时刻'],...route.ranks.map(({i,score})=>[i+1,score,top.includes(i)?'是':'否',i===0?'14:20':i===6?'18:10':'—'])],
      note:note('先粗选，再细读','稀疏注意力先选位置，再对入选的值做加权。这里用关键词打分，模拟索引器筛出两页。', '寻找'+target+'时间',
        [['粗查','7 天'],['入选',top.map(i=>'第 '+(i+1)+' 天').join('、')],['细读',answer]],
        hit===undefined?'第 7 天的分数降到 0。其余同分时按日期选，第 2 天入围。细读阶段看不到返程时间。':'索引只负责筛页。时间来自入选页的原文。试试让第 7 天索引丢失，观察两步之间的依赖。')})]
  ]
}
