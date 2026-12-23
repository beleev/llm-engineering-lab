// 插图直接读取对应样本的前向、反向与更新结果。对照实验不写入训练状态。
import { grid,math,precise } from './equations.js'
import { first, round } from './figures.js'
import { normalize, forward, lossOf, distribution, difference, softmax } from './model.js'
import { updateComparison, overwrittenUpdate, trial } from './experiments.js'
import { N,M,S,P,A,F,U,B,L,C,W, many,times,pc,fmt,text,box,dot,path,ln,arrow,chip,seq,labels,letters,trace,moving } from './art.js'

const {w,b,f}=first
const grad=b.grads.tok[2][0]
function moved(d){
 const tok=w.tok.map((r,i)=>r.map((x,j)=>x+((i===2&&j===0)?d:0)))
 return {...w,tok}
}
const loss=d=>lossOf(forward(moved(d)))
let samples
const D={
 get curve(){return samples??=Array.from({length:121},(_,i)=>loss((i-60)*.001))},
 grad,mask:[true,false].map(m=>['hell','help'].map(s=>forward(w,s,m).probs[2][2])),
 attn:f.attn[3],v:f.v.map(row=>row[0]),
 x:f.x[3],prev:f.x[2],tok:w.tok[2], pos:[w.pos[2],w.pos[3]],up:f.up[3],
 p:f.probs[3],scores:f.logits[3],d:[b.dx[2][0],b.dx[3][0]],diff:difference(w,'tok',2,0),
 wrong:overwrittenUpdate().loss,ok:round(1).loss,loss:first.loss,updates:updateComparison(),
 sample:[distribution(round(20).w,'hell',1),distribution(round(20).w,'hell',2),distribution(round(20).w,'hell',2,3)],
 get lr(){return trial(3).slice(1).map(s=>s.lr)},
}

export const diagrams={}
function picture(id,action,title,hint,draw,result,slider) {
  diagrams[id]={action,title,hint,draw,result,slider}
}

picture('tokens','分词与词表','两个字母，什么时候能只占一个位置？',
'把 hello 写两次。两处 h 和 e 都挨在一起。这一轮有几对并列最常见，示例先选 he。',
()=>text(330,29,'字符切分　·　10 个位置',M,23)+times(10,i=>chip(60+i*60,81,51,'hellohello'[i],i%5<2?U:N,i%5<2?B:L,56,30))+
 times(2,i=>path(`M${60+i*300} 120 Q${65+i*300} 140 ${105+i*300} 140 H${120+i*300} Q${123+i*300} 140 ${123+i*300} 125`,U,3)+arrow(91+300*i,141,91+300*i,169,U))+
 times(2,i=>chip(91+i*300,209,111,'he',W,S,55,30)+seq(181+300*i,209,'llo',60))+
 text(330,267,'合并后　·　8 个位置，词表多了 he',S,24,630),
'固定词表让编号能还原成原文。<strong>BPE</strong> 反复合并常见相邻片段，用更大的词表换更短的序列。接下来仍按字符读。')
picture('batch','错位取样','没有人标答案，四道题从哪里来？',
'同一个 hello 看两遍。上排从第一个字符起取四个，下排从第二个起取四个。',
()=>text(62,59,'输入',M)+text(62,216,'答案',M)+times(4,i=>
 chip(158+123*i,59,75,'hell'[i],i===3?W:N,i===3?U:B,64,34)+arrow(158+123*i,103,158+123*i,170,i===3?S:C,4)+
 chip(158+123*i,216,75,'ello'[i],i===3?W:S,i===3?S:P,64,34))+
 text(65,138,'猜下一格',M,20)+text(330,269,'最后一列　读到 hell，目标是 o',S,22,650),
'把文本切成训练段和验证段，再在各自段内取样。<strong>一段文字能同时提供多道题</strong>，答案来自它的下一格。')
function vector(x,y,values,color,unit=33){
 return ln(x-61,y,x+61,y,C,2)+many(values,(v,j)=>box(x-48+j*38,y-Math.max(0,v*unit),21,Math.max(1,Math.abs(v*unit)),v<0?A:color,4))
}
picture('shape','形状变化','一串字母进来，为什么得到四份预测？',
'看同一段 hell。每一行跟着一个位置走，字母先变成三个数，最后对六个候选各打一个分。',
()=>text(77,25,'4 个位置',M,22)+text(287,25,'每处 3 个数',U,22)+text(541,25,'6 个候选',S,22)+
 times(4,i=>{
 const y=81+55*i
 return chip(77,y,60,labels[i],i===3?W:N,i===3?S:L,43,28)+arrow(123,y,193,y,M,3,9)+
 times(3,j=>box(225+j*45,y-16,34,32,i===3?U:'#c0d1ef',6))+arrow(375,y,430,y,M,3,9)+
 times(6,j=>text(460+32*j,y,letters[j],i===3?S:M,25,650))
 }),
'<strong>一行给出一份预测。</strong> B 是一批有几段，T 是每段几格，D 是每格有几个数，V 是候选总数。这里一段有四格，所以能同时问四道题。')
picture('position','字符与位置','两个 l 查到同一行，怎么区分先后？',
'把每一小组竖条看成一个位置的三个数。基线以上为正，以下为负。先看左边相同的两组，再看右边。',
()=>text(158,27,'查字母表',M,23)+text(354,27,'加位置',M,23)+text(552,27,'送进模型',S,23)+
 times(2,i=>{
 const y=100+i*115
 return chip(43,y,68,'l'+(i?'₄':'₃'),U,B,62,32)+vector(158,y,D.tok,U,61)+text(257,y,'＋',M,31)+
 vector(354,y,D.pos[i],U,61)+text(451,y,'＝',M,31)+vector(552,y,i?D.x:D.prev,S,61)
 })+text(330,273,'两份输入已经不同',S,22,620),
'<strong>字母表提供身份，位置表提供顺序。</strong> 每个位置都有一组数，经过一层后仍保留这一组数的宽度。')
picture('norm','归一化','同一组数一起放大，怎样让尺度接近？',
'只把最后一个 l 的输入整体放大三倍。上下两路各算一个共同的除数，再分别除过去。',
()=>{
 const norm=a=>normalize([a],w.norm1).out[0]
 return text(181,24,'输入',M,22)+text(502,24,'归一化后',S,22)+times(2,i=>{
 const y=94+i*120,a=D.x.map(v=>v*(i?3:1))
 return text(58,y,i?'三倍':'原样',N,23)+vector(181,y,a,U,32)+
 arrow(268,y,399,y,M,3)+text(332,y-26,'除以自身尺度',M,19)+vector(502,y,norm(a),S,32)
 })+path('M589 64 h16 v184 h-16',S,3)+text(635,154,'≈',S,32)
},
'<strong>RMSNorm 让两路输出几乎重合。</strong> 因为三个数共用一个除数，单改一个，另外两个也会变。')

picture('mask','遮住后文','偷换末尾字母，前一道题会变吗？',
'只看第 3 个位置。它刚读完 hel，要猜的就是下一格。下面两行只改第 4 格，比较它猜 l 的概率。',
()=>{
 return text(177,34,'两份输入',M,23)+text(393,34,'挡住第 4 格',S,22)+text(565,34,'允许偷看',A,22)+
 times(2,i=>{
 const y=99+i*98
 return seq(44,y,'hel',55,2)+ln(181,y-34,181,y+34,S,4,'5 7')+chip(226,y,53,i?'p':'l',A,F,52,31)+
 [0,1].map((j)=>{let p=D.mask[j][i],x=391+173*j
 return box(x-70,y-6,140,12,L,6)+box(x-70,y-6,p*440,12,j?A:S,6)+text(x,y+29,pc(p),j?A:S,23,620)
 }).join('')
 })+text(390,265,'相同',S,22,650)+text(565,265,'变了',A,22,650)
},
'<strong>因果遮罩让过去看不见未来。</strong> 训练时答案都在同一行文本里，挡住后文，才能让四道题安全地一起算。')
picture('match','匹配分数','怎么给前文的每个位置打分？',
'把 Q 画成蓝色箭头，K 画成紫色箭头。先让所有 K 一样长，只比较它们的朝向。',
()=>times(3,i=>{
 const x=97+i*213,y=148,angles=[.36,Math.PI/2,Math.PI-.36],a=angles[i],x2=x+81*Math.cos(a),y2=y-81*Math.sin(a)
 return ln(x-81,y,x+83,y,C,2)+arrow(x,y,x+82,y,U,5)+ln(x2,y2,x2,y,C,2,'4 4')+
 arrow(x,y,x2,y2,'#754bc0',5)+dot(x,y,5,N)+text(x2,y2-22,'K','#754bc0',25,650)+text(x+77,y+25,'Q',U,23,650)+
 text(x,216,['同侧','垂直','反侧'][i],N,24,660)+text(x,257,['正分','零分','负分'][i],M,22)
}),
'<strong>点积衡量两支箭头的匹配程度。</strong> 长度固定时，方向越接近，得分越高。真实计算中，箭头长度也会影响得分。')
picture('attention','自注意力','最后一个 l 从哪些位置读信息？',
'把最后一行取指数后的四个数，分别除以它们的总和。这叫 softmax。线越粗，权重越大。',
()=>times(4,i=>{
 const x=82+i*165,c=i===1?S:U,p=D.attn[i]
 return path(`M${x} 109 C${x} 165 330 136 330 207`,i===1?'#32a999':'#95b4e7',p*36)+
 chip(x,47,81,['h₁','e₂','l₃','l₄'][i],i===1?W:U,i===1?S:B,58,32)+
 text(x,90,pc(p),c,23,680)
 })+chip(330,224,206,'最后一个 l',W,S,54,26)+text(330,273,'四份权重合计 100%',M,21),
'<strong>e 分到最多的注意力。</strong> 这四个比例决定各取多少内容。模型会接哪个字母，要等输出层再算。')
picture('value','读出的内容','看得最多，带来的变化也最大吗？',
'每个位置还提供一份内容 V。只看其中一个分量，左边是分到的权重，右边是乘过权重后实际带来的变化。',
()=>text(181,23,'权重',M,23)+text(472,23,'负　←　贡献　→　正',M,22)+ln(423,50,423,243,C,2)+
 times(4,i=>{
 const y=70+49*i,x=D.attn[i]*D.v[i]*1140,selected=i===1||i===2
 return text(46,y,['h₁','e₂','l₃','l₄'][i],N,26,650)+box(90,y-9,190,18,L,9)+
 box(90,y-9,D.attn[i]*510,18,i===1?S:'#8db3e9',9)+
 box(423+Math.min(0,x),y-10,Math.abs(x),20,x<0?A:selected?S:'#88b5e7',7)
 })+text(179,265,'e 占比最大',S,23,620)+text(468,265,'第一个 l 贡献更大',S,23,620),
'<strong>权重乘内容，才得到这一份贡献。</strong> e 的这一项为负，左边的 l 提供较大的正值。四份相加，再变换后加回原输入。')
picture('block','残差与前馈','前文读完之后，这个位置还要做什么？',
'先沿中间一行从左往右看。每到一个加号，都把加工结果和上方绕过来的原输入加在一起。',
()=>chip(47,129,73,'输入',N,L,54,23)+arrow(91,129,124,129)+chip(196,129,127,'读前文',U,B,68,25)+
 arrow(267,129,296,129)+dot(317,129,18,U)+text(317,127,'+',W,26,650)+arrow(342,129,376,129)+
 chip(448,129,131,'单独加工',S,P,68,23)+arrow(521,129,554,129)+dot(575,129,18,S)+text(575,127,'+',W,26,650)+arrow(600,129,644,129)+
 path('M105 129 V49 H317 V91',U,3)+arrow(317,80,317,102,U,3)+
 path('M358 129 V49 H575 V91',S,3)+arrow(575,80,575,102,S,3)+
 text(200,24,'原输入留一份',U,21)+text(465,24,'再留一份',S,21)+
 text(195,195,'自注意力',U,24,670)+text(448,195,'前馈网络',S,24,670)+
 text(330,257,'进入时有 3 个数，出去时仍有 3 个数',M,23),
'<strong>绕过加工的路就是残差连接。</strong> 这两次相加组成一个 Transformer 块的主干。输入输出宽度相同，下一层能直接接上。')
picture('ffn','前馈与 ReLU','单独加工时，哪几条信号被关掉了？',
'跟着最后一个 l 看一遍。左边三个输入先组合出六个中间值，负值过不了中间的开关，剩下的再组合成三个输出。',
()=>times(6,i=>{
 const y=29+46*i,on=D.up[i]>0
 return path(`M137 143 C200 143 189 ${y} 264 ${y}`,on?'#75aeef':C,3)+
 dot(277,y,10,on?U:A)+ln(294,y,352,y,on?U:A,4)+
 (on?path(`M370 ${y} C450 ${y} 451 143 520 143`,'#49ad99',4)+dot(362,y,9,S):
 text(365,y,'×',A,31,750)+ln(383,y,435,y,C,2,'5 6'))
 })+chip(77,143,122,'3 个数',U,B,60)+chip(583,143,121,'3 个数',S,P,60)+text(80,86,'扩展',U,23)+text(581,86,'压回',S,23)+text(604,238,'× 变为零',A,21),
'<strong>ReLU 把负数变成零，正数保持原值。</strong> 这一层里有三条被关掉。前馈加工时，各位置独立使用同一套参数。')
picture('reach','堆层与感受野','每次只看两格，两层后能看多远？',
'做个限制实验。每层里的每个位置只允许读自己和左邻。看第 2 格里的 e 能不能传到第 4 格。',
()=>times(3,i=>times(4,j=>{
 const x=220+j*126,y=41+i*101,lit=j===1+i
 return (i<2&&j<3?arrow(x+22,y+32,x+105,y+71,lit?S:C,lit?5:2):'')+(i<2?ln(x,y+29,x,y+70,C,2):'')+
 chip(x,y,76,i?String(j+1):labels[j],lit?W:N,lit?S:L,53,29)
 }))+text(80,42,'输入',M,24)+
 text(80,142,'第一层',M,24)+text(80,243,'第二层',M,24),
'<strong>第 2 格 → 第 3 格 → 第 4 格。</strong> 两层提供了间接传递的路径。能传到，只表示有这条通路，实际影响还取决于权重。')
picture('cache','保存中间结果','算完注意力，为什么还要留下那四份权重？',
'预测完，训练还得倒着求梯度。现在只看注意力这一步，它会再用一次刚才的权重。',
()=>text(68,61,'前向',U,24,650)+chip(205,61,128,'算权重',U,B)+arrow(284,61,477,61,U)+chip(555,61,134,'做预测',U,B)+
 arrow(555,100,555,188,M)+text(613,142,'损失',M,21)+
 chip(555,229,137,'传回来',S,P)+arrow(476,229,285,229,S)+chip(205,229,135,'求梯度',S,P)+text(68,229,'反向',S,24,650)+
 arrow(205,95,205,115,A,3,8)+chip(205,144,160,'权重副本',A,F,42,22)+arrow(205,171,205,194,A,3,8)+text(383,143,'丢了就得重算',A,22),
'<strong>存着就占空间，丢掉就要补算。</strong> 一头有 4 个位置时，完整的两两匹配有 16 格。长度翻倍，分数格数变成四倍。')

function altered(t){
 const scores=D.scores.map((v,j)=>j===3?v+t*.1:v)
 return softmax(scores)
}
picture('loss','概率与损失','猜错以后，怎么量出错了多少？',
'读完 hell，正确答案是 o。拖动下方滑杆，只改 o 的原始得分。看绿色柱子和右边的扣分怎样一起变。',
t=>{
 const p=altered(t),loss=-Math.log(p[3])
 return text(192,23,'六个候选的概率',M,23)+text(528,23,'这道题的扣分',M,23)+
 ln(24,215,365,215)+times(6,i=>{
 const x=54+i*56,h=162*p[i]
 return box(x-19,215-h,38,h,i===3?S:'#96b3da',4)+text(x,246,letters[i],i===3?S:N,29,650)+
 (i===3?text(x,193-h,pc(p[i]),S,21,650):'')
 })+box(417,80,220,142,F,22)+text(527,128,fmt(loss,2),A,49,720)+text(527,186,t===0?'起点':t>0?'扣分减少':'扣分增加',A,23,600)
},
t=>`正确答案获得的概率越高，<strong>交叉熵损失就越小</strong>。当前 o 有 ${pc(altered(t)[3])}。训练会把四道题的损失取平均。`,
[-30,45,0,'降低 o 的分数','提高 o 的分数','改变字母 o 的分数'])
picture('signals','得分的梯度','六个字母，哪些分数该升，哪些该降？',
'左边的圆点表示正确答案。右边从中线出发，箭头表示只改一个得分时，往哪边调能少扣分。',
()=>text(167,23,'当前预测',M,22)+text(392,23,'降低',A,22,650)+text(551,23,'提高',S,22,650)+
 ln(455,45,455,273,C,2)+times(6,i=>{
 const p=D.p[i],y=66+i*38,g=p-Number(i===3)
 return (i===3?dot(21,y,6,S):'')+text(44,y,letters[i],i===3?S:N,25,650)+
 box(79,y-8,p*847,16,i===3?S:'#94b3df',6)+
 arrow(455,y,455-g*192,y,i===3?S:A,4,9)
 })+text(312,181,'目标',S,20,630),
'<strong>把 o 的得分调高，其他的调低。</strong> 这道题的得分梯度是「预测概率减目标份额」，正确字母的目标为 1，其余为 0。下降方向和梯度相反。')
picture('gradient','梯度','只动一个参数，往哪边挪能少扣分？',
'选中字母 l 共用的一个参数，把其余参数固定。左右拖动圆点，曲线的高度就是四道题的平均损失。',
t=>{
 const J=t+60,x=i=>94+i*4.1,y=n=>138-(n-D.loss)*2160
 const xp=x(J),yp=y(D.curve[J])
 const line=trace(D.curve.map((v,i)=>[x(i),y(v)]),U,5)
 return arrow(74,236,74,31,M,2.4,9)+arrow(74,236,627,236,M,2.4,9)+text(39,54,'损失',M,22)+
 ln(340,55,340,236,C,2,'5 7')+ln(80,138,600,138,C,2,'5 7')+line+
 dot(340,138,6,W,U,3)+dot(xp,yp,20,'#14827122')+dot(xp,yp,11,S,W,3)+
 text(122,266,'减小',M,23)+text(340,266,'原参数',N,23,620)+text(558,266,'增大',M,23)+
 text(229,42,t===0?'当前损失':(t<0?'损失下降':'损失上升'),t>0?A:S,24,680)+
 text(229,82,fmt(D.curve[J],4),t>0?A:S,32,690)+arrow(495,158,414,189,S,4,11)+text(506,204,'下坡方向',S,22,640)
},
t=>t===0?'曲线向右上方倾斜。在起点，<strong>增大这个参数会让损失上升</strong>。这里的斜率是梯度中的一项。把各个参数的斜率排在一起，就是梯度。':
`参数比起点${t<0?'小':'大'}了 ${fmt(Math.abs(t)/1000)}，损失${t<0?'少':'多'}了 ${fmt(Math.abs(D.curve[t+60]-D.loss),4)}。<strong>回到起点，往左挪一点就能降低损失。</strong>`,
[-60,60,0,'减小一点','增大一点','挪动 l 的参数，观察损失变化'])
picture('backward','链式法则','每个参数都要单独试一遍吗？',
'上排是刚做完的前向计算。现在从损失出发，顺着下排把影响逐段传回去。',
()=>text(47,79,'正算',U,22,660)+text(47,211,'倒推',S,22,660)+
 times(3,i=>{
 const x=[159,357,557][i]
 return chip(x,77,i?138:122,['权重','o 的得分','损失'][i],U,B,59,24)+
 ln(x,116,x,173,C,2,'5 6')+
 chip(x,210,i===1?149:134,['权重梯度','得分梯度','从 1 开始'][i],S,P,57,23)
 })+arrow(232,77,275,77,U)+arrow(438,77,475,77,U)+arrow(475,210,445,210,S)+arrow(269,210,240,210,S)+
 path('M633 77 H645 V210 H637',S,3)+arrow(645,210,633,210,S,3,7)+
 text(252,143,'用当时的输入',M,21)+text(460,143,'用当时的概率',M,21)+text(331,268,'每倒过一段，就乘上这一段的局部斜率',S,22,640),
'<strong>前向记下沿途用过的量，反向沿原路算影响。</strong> 例如得分里有「输入 × 权重」，传回权重时，就把得分的梯度乘以当时的输入。')
picture('merge','重复使用与累加','同一个 l 出现两次，梯度该写到哪里？',
'把整条反向路径缩到字母表附近。第 3、4 个位置在前向时取了同一份参数，反向时也都要把影响送回来。',
()=>text(330,27,'两条路径传回的影响',M,23)+
 times(2,i=>{
 const x=166+i*328,c=i?U:S
 return chip(x,82,190,i?'第 4 格的 l':'第 3 格的 l',c,i?B:P,55,25)+
 path(`M${x} 120 C${x} 182 330 133 330 176`,c,5+D.d[i]*16)+
 text(i?543:117,166,'+'+fmt(D.d[i],4),c,24,650)
 })+dot(330,182,20,N)+text(330,180,'+',W,29,670)+arrow(330,207,330,223,M,3,8)+
 chip(330,255,294,'l 的梯度  +'+fmt(D.grad,4),W,S,49,25),
'<strong>两条路径要相加。</strong> 只写最后一次，就抹掉了第一个 l 的贡献。这正是课程里用 np.add.at 处理重复编号的原因。')
picture('check','数值校验','写漏一条，损失也会下降吗？',
'把两个版本都更新一次。左图的数越小越好。再回到同一起点，左右各挪一点，测出应有的斜率，作为右图的绿线。',
()=>{
 const x=450+D.diff.numeric*251
 return text(236,32,'更新后损失',M,23)+text(531,32,'算出的斜率',M,23)+
 ln(x,66,x,221,S,3,'6 5')+times(2,i=>{
 const y=107+i*83,v=i?D.ok:D.wrong,g=i?D.grad:D.d[1],c=i?S:A
 return text(64,y,i?'都加上':'漏一条',N,23,620)+box(134,y-12,174*v/2,24,c,6)+text(324,y,fmt(v),c,23,680)+
 ln(433,y,634,y,C,2)+dot(450+251*g,y,10,c,W,2)+text(i?554:488,y-26,fmt(g,4),c,21,620)
 })+text(244,255,'两者都有下降',M,22)+text(533,255,'绿线是实测值',S,22,660)
},
'起点损失为 1.798。漏加后这一步降得更多，但<strong>只有完整的梯度对得上实测斜率</strong>。这就是 gradcheck 要检查的事。')

picture('sgd','学习率与 SGD','一个学习率，为什么很难兼顾两个方向？',
'示意一条细长的谷底。左右很平，上下很陡。两边从同一点出发，用同一套梯度下降法，只改变学习率。',
()=>times(2,j=>{
 const x=166+328*j,y=142,lr=j ? .093 : .018
 let a=-111,b=13
 const points=[]
 for(let i=0;i<=10;i++){
  points.push([x+a,y-b*2.35])
  a*=1-lr;b*=1-20*lr
 }
 return text(x,25,j?'步子较大':'步子较小',N,23,650)+
 times(4,k=>`<ellipse cx="${x}" cy="${y}" rx="${148-k*34}" ry="${(148-k*34)*2.35/Math.sqrt(20)}" fill="${k%2?'#e4f1ed':'#edf6f3'}" stroke="#bbd8d0" stroke-width="1.5"/>`)+
 dot(x,y,8,S)+trace(points,j?A:U,3)+many(points,([u,v],i)=>dot(u,v,i===0||i===10?6:3,i===0?N:j?A:U))+
 text(x,259,j?'来回跨过谷底':'沿谷底移动很慢',j?A:U,22,620)
}),
'<strong>梯度给出方向，学习率决定沿这个方向走多远。</strong> 两边陡峭程度相差大时，一个学习率很难兼顾两个方向。')
const histories=[Array(6).fill(1),[-1,1,-1,1,-1,1]]
picture('adam','Adam 的历史','最后一次梯度相同，为什么走的距离不同？',
'两组示例的梯度大小相同，朝上为正，朝下为负。拖动滑杆，比较每一步的更新。',
t=>text(241,22,'收到的梯度',M,23)+text(541,22,'本次更新',M,23)+
 times(2,i=>{
  const y=92+i*117,track=histories[i],s=moving(track)[t-1].step
  const walk=122*Math.abs(s)
  return text(53,y,i?'交替':'同向',N,23,650)+
  ln(105,y,393,y,C,2)+times(6,k=>{
    const x=127+k*49,c=k<t?(track[k]>0?U:A):C
    return (k===t-1?box(x-21,y-48,42,96,L,10):'')+arrow(x,y,x,y-track[k]*32,c,4,9)+dot(x,y,4,c)
  })+ln(432,y,637,y,C,2)+dot(543,y,5,M)+
  arrow(543,y,543+s*99,y,S,5,Math.min(10,walk*.45))+
  text(535,y+38,fmt(Math.abs(s),2)+' 倍学习率',S,20,650)
 })+text(238,272,'第 '+t+' 次',M,21),
t=>t===1?'第一步只有一次记录，大小相同、方向相反。两次更新的距离几乎一样。':
'Adam 分别记住<strong>梯度的平均方向和典型大小</strong>。方向反复改变时，有正有负的平均值靠近零，平方的平均值仍然很大。这时更新就短了。',
[1,6,6,'第 1 步','第 6 步','选择累计观察到的梯度步数'])
picture('moments','方向和大小','Adam 究竟记住了什么？',
'继续看那组交替的箭头。绿色记正负，会抵消。橙色先平方、取平均、再开方，朝上朝下都算进大小。',
()=>{
 const obs=moving(histories[1]),xs=[110,196,282,368,454,540]
 return ln(74,157,601,157,C,2)+text(37,155,'零',M,22)+
 trace(xs.map((x,i)=>[x,157-87*obs[i].rms]),A,4)+
 trace(xs.map((x,i)=>[x,157-87*obs[i].mean]),S,4)+
 text(333,36,'典型大小一直是 1',A,22,630)+
 many(xs,(x,i)=>dot(x,70,7,A)+dot(x,157-obs[i].mean*87,7,S)+text(x,272,i+1,M,19))+
 text(426,212,'带正负的平均接近 0',S,22,630)+text(604,147,'0.05',S,21,650)
},
'<strong>把绿色的值除以橙色的值，再乘学习率，得到要减去的量。</strong> 这两条线分别来自梯度和梯度平方的移动平均。开始时从零起算，所以还要做偏差修正。')
picture('adam-scale','逐个参数调步长','梯度相差两百多倍，第一步要差这么远吗？',
'从真实小模型中挑两个参数，用同一个学习率分别算 SGD 和 Adam 的第一步。只比移动距离，条越长，移动越远。',
()=>text(205,33,'普通 SGD',U,24,650)+text(492,33,'Adam',S,24,650)+
 times(2,i=>{
 const y=99+i*89
 return text(42,y,i?'乙':'甲',M,25)+
 times(2,j=>{
 const base=j?381:91,v=Math.abs(D.updates[i][j?'adam':'sgd']),w=v*5500
 return box(base,y-13,220,26,L,7)+box(base,y-13,Math.max(w,.55),26,j?S:U,Math.min(7,w/2))+
 text(base+110,y+37,fmt(v,4),j?S:U,23,640)
 })
 })+text(206,262,'乙几乎不动',U,22,630)+text(494,262,'两者相近',S,22,630),
'SGD 按梯度大小走。<strong>Adam 用每个参数自己的历史尺度做除数。</strong> 第一步修正初始偏差后，只要梯度绝对值远大于极小的防零项，走的距离就接近学习率。')
picture('clip','裁剪与权重衰减','遇到一次特别大的梯度，要缩短哪支箭头？',
'左图在更新之前限制整组梯度的总长度。右图沿着另一条路把参数往零拉一点。两种操作作用在不同地方。',
()=>text(163,27,'全局梯度裁剪',U,24,650)+text(494,27,'AdamW 权重衰减',S,24,650)+ln(330,35,330,255,C,2,'6 7')+
 dot(116,172,66,B,'#7596d2',2)+arrow(116,172,274,68,C,5)+arrow(116,172,171,136,U,6)+dot(116,172,7,U)+
 text(94,78,'上限',U,21)+text(236,230,'方向保留',U,22,630)+
 ln(373,151,627,151,M,3)+dot(389,151,6,M)+text(389,186,'零',M,22)+
 dot(600,151,11,A)+text(597,109,'参数',A,22,620)+arrow(587,151,523,151,S,5)+dot(514,151,8,S)+
 text(513,225,'额外向零收缩',S,22,630),
'裁剪把过长的梯度<strong>等比例缩短</strong>。AdamW 在自适应更新之外单独衰减权重。右图只展示额外的衰减部分。')
picture('schedule','预热与余弦调度','训练开始和结束，学习率要一样吗？',
'把二十次更新沿时间摊开。橙色虚线一直使用同一学习率。绿色先预热，再逐渐减小步幅。',
()=>{
 const pts=D.lr.map((v,i)=>[88+i*27,230-3850*v])
 return text(82,25,'学习率',M,21)+arrow(70,231,70,49,M,2,9)+arrow(70,231,627,231,M,2,9)+ln(89,76,606,76,A,3,'6 7')+
 text(496,51,'固定学习率',A,22,650)+trace(pts,S,5)+many(pts,([x,y])=>dot(x,y,4,S))+
 text(163,193,'预热',S,22,650)+text(420,125,'余弦下降',S,22,650)+text(91,260,'第 1 次',M,20)+text(586,260,'第 20 次',M,20)
},
'在相同的二十步预算里，后半段<strong>每一步能走的距离提前变短</strong>。要一起看训练时长、学习率曲线和验证结果，才能判断安排是否合适。')

picture('sample','温度与候选范围','同一个模型，怎么让它多试几个字母？',
'仍然给训练后的模型看 hell。三幅图使用完全相同的打分，只调整选字方式。每张图的柱子加起来都是 100%。',
()=>times(3,i=>{
 const x=115+215*i,p=D.sample[i]
 return text(x,30,['原温度','温度翻倍','再保留前三'][i],N,22,640)+ln(x-91,209,x+91,209)+
 times(6,j=>{
 const xx=x-75+j*30,h=p[j]*166
 return box(xx-11,209-h,22,h,j===3?S:'#84a3df',4)+
 text(xx,231,letters[j],!p[j]?C:j===3?S:N,23,640)
 })+text(x,267,'o 占 '+pc(p[3]),S,21,610)
}),
'<strong>升高温度让分布更平。</strong> top-k 只保留最高的 k 个候选，再把剩下的份额重新分完。这些操作都不改训练好的参数。')

diagrams.loss.calc=t=>{
  const p=altered(t)
  return grid([['候选',letters,'names'],['分数',D.scores.map((z,i)=>i===3?z+t*.1:z)],
    ['概率',p,'out',pc]],3)+math(`最后一题的损失 = −ln(${precise(p[3])}) ≈ <em>${precise(-Math.log(p[3]))}</em>`)
}
diagrams.gradient.calc=t=>{
  const state=moved(t*.001)
  const {plus,minus,numeric}=difference(state,'tok',2,0)
  return math(`当前参数 ${precise(state.tok[2][0])}　平均损失 ${precise(D.curve[t+60])}`)+
    grid([['轻微扰动',['往左','往右'],'names'],['测得损失',[minus,plus],'out',v=>fmt(v,8)]])+
    math(`损失差 ÷ 0.00002 ≈ <em>${fmt(numeric,6)}</em>`)
}
diagrams.adam.calc=t=>{
  const history=histories.map(track=>moving(track)[t-1])
  return math(`第 ${t} 步　β₁ = 0.9　β₂ = 0.999`)+
    grid([['梯度方向',['始终同向','正负交替'],'names'],['本次梯度',histories.map(track=>track[t-1])],
      ['修正后均值',history.map(a=>a.mean)],['均方根',history.map(a=>a.rms),'warm'],
      ['位移 ÷ 学习率',history.map(a=>a.step),'out',precise]])+
    math('位移 = −学习率 × 修正后均值 ÷（均方根 + 10⁻⁸）')
}
diagrams.moments.calc=()=>diagrams.adam.calc(6)
diagrams['adam-scale'].calc=()=>grid([['参数',['甲','乙'],'names'],['梯度',D.updates.map(o=>o.g),'',precise],
  ['SGD 位移',D.updates.map(o=>o.sgd),'warm',precise],['Adam 位移',D.updates.map(o=>o.adam),'out',precise]])
