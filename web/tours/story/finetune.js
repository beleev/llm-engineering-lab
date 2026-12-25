import { stage,range } from '../basic/volume.js'
import { dpoPair } from '../calculations.js'
import { pct,fix,sum } from '../course/ink.js'
import { choose } from './frames.js'
import { detail,experiment as f } from './experiment.js'
import { bench,lampNames,locateBook } from './workbench.js'
import { feedback,adapterView,preferenceView,clipView } from './alignment.js'
import { blue,sea,amber,violet } from './art.js'

const gray='#becde1'

function labels(keep) {
  const s=stage('targets',.19,.54,[23,25,390,232])
  const text='哪盏灯？左灯。',start=keep?3:4
  range(6,i=>{
    const x=(i-2.5)*54,c=i>=start?sea:gray
    s.tile('input'+i,[x,76,-45],[49,16,44],i===3?blue:gray)
    s.tile('label'+i,[x,0,45],[49,16,44],i===3&&!keep?amber:c)
    if(i>=start)s.rod('learn'+i,[x,67,-35],[x,11,36],sea,2.4,true)
    if(i>=3)s.tag('label'+i,text[i+1],i===3&&!keep?amber:sea,0,32,36,true)
  })
  s.tag('input3','读到「？」',blue,0,-36,113)
  s.describe('上排是输入，下排是向前错一格的目标',keep?'读到问号，就该预测「左」':'多遮一格，漏掉了最关键的方向字',keep?sea:amber)
  s.panel('逐字检查',[['提示','哪盏灯？'],['忽略',start+' 格'],['计分',text.slice(1+start),sea]],(6-start)+' 个目标',keep?sea:amber)
  return s.view()
}

function adapter(r) {
  const s=stage('low-rank',.36,.46,[29,19,388,232])
  range(8,i=>range(8,j=>{
    const y=(3.5-j)*14
    s.tile('w'+i+j,[(i-3.5)*14,y,-61],[12,12,18],gray)
    if(j<r) {
      s.tile('a'+i+j,[-90+(i-3.5)*14,(j-(r-1)/2)*14,60],[12,12,19],blue)
      s.tile('b'+i+j,[90+(j-(r-1)/2)*14,(i-3.5)*14,60],[12,12,19],violet)
    }
  }))
  s.rod('route',[-28,0,60],[57,0,60],sea,2.4,true)
  s.tag('w43','冻结 W',blue,0,-65,94)
  s.tag('a30','压缩 A',blue,0,48,91)
  s.tag('b00','展开 B',violet,35,44,91)
  s.describe('灰色是原来的 64 个参数，只训练前面两块','8 × '+r+' + '+r+' × 8 = '+16*r)
  s.panel('LoRA 旁路',[['A',r+' × 8',blue],['B','8 × '+r,violet],['最多秩',r]],'训练 '+16*r+' 个')
  return s.view()
}

export function firstUpdate(b) {
  const x=2,a=3,g=1
  return {delta:b*a*x,da:g*b*x,db:g*a*x}
}

function zeroB() {
  const {da,db}=firstUpdate(0),b=-.1*db,next=firstUpdate(b)
  const s=stage('warm-start',.25,.35,[27,27,388,225])
  ;[da,db,next.da,next.db].forEach((v,i)=>{
    const x=(i-1.5)*73,h=Math.abs(v)*23
    s.tile('zero'+i,[x,0,0],[65,3,66],gray)
    if(v)s.tile('bar'+i,[x,v*11.5,0],[47,h,53],i%2?violet:blue)
    s.tag('zero'+i,(i%2?'B ':'A ')+fix(v,1),i%2?violet:blue,0,v>0?-h-25:v<0?51:32,74)
  })
  s.describe('左两柱是第一步梯度，右两柱是更新后重算','先更新 B，第二步 A 才收到梯度')
  s.panel('第一次反传',[['输入 x',2],['A × x',6,blue],['B',0,violet]],'B 更新到 −0.6')
  return detail('把 B 置零','初始修正量是零，旁路怎么学起来？','看一条通道 y = Wx + BAx。把上游梯度固定为 1，先令 A = 3，B = 0。',s.view(),
    '第一步只有 B 移动。用同一个输入和上游梯度再算一次，A 的梯度变成 −1.2。',
    '链式法则给出 ∂L/∂B = gAx，∂L/∂A = gBx。这里用学习率 0.1 的 SGD。若两块同时初始化为零，两边梯度都会消失。',
    ['零初始化只用在一侧','第一次前向时 BAx 为零。沿乘法反向走，计算一个因子的梯度时会乘到另一个因子。','两次反向传播',[['第一次','A 梯度 '+da,'B 梯度 '+db],['第二次','A 梯度 '+fix(next.da),'B 梯度 '+next.db]]])
}

export function preference(mode) {
  const [a,b]=[[.36,.06],[.5,.2],[.20,.15]][mode]
  return dpoPair(a,b,.4,.3)
}

function chips({a,b,loss}) {
  const s=stage('odds',.37,.7,[30,20,382,229])
  const green=Math.round(100*a),orange=Math.round(100*b)
  range(100,i=>{
    const h=i<green?26:i<green+orange?15:4
    s.tile('mass'+i,[((i%10)-4.5)*23,h/2,(Math.floor(i/10)-4.5)*23],[21,h,21],h===26?sea:h===15?amber:gray)
  })
  s.tag('mass4','首选 '+green,sea,0,-35,96,true)
  s.tag('mass'+(green+Math.floor(orange/2)),'落选 '+orange,amber,30,30,93)
  s.describe('每一格是 1% 概率，灰色流向其他回答','只用绿色和橙色的比值，和参考模型对照')
  s.panel('DPO · β = 1',[['参考','40 / 30'],['当前',green+' / '+orange],['其余',pct(1-a-b)]],'损失 '+fix(loss),sea)
  return s.view()
}

export function advantages(rewards) {
  const mean=sum(rewards)/rewards.length
  const std=Math.sqrt(sum(rewards.map(x=>(x-mean)**2))/rewards.length)
  return rewards.map(v=>std?(v-mean)/std:0)
}

function rewards(r,compare=false) {
  const adv=advantages(r),flat=!adv.some(Boolean),same=r[0]?'全对':'全错'
  const s=stage('group',.25,.32,[25,22,395,238])
  s.tile('baseline',[0,0,0],[321,2,98],gray,.55)
  adv.forEach((v,i)=>{
    const x=(i-1.5)*78
    s.tile('score'+i,[x,0,0],[65,6,70],gray)
    if(v)s.rod('signal'+i,[x,0,0],[x,v*82,0],v>0?sea:amber,5,true)
    s.tag('score'+i,'奖 '+r[i],v<0?amber:sea,0,v<0?88:-88,64)
  })
  s.describe(flat?'组内'+same+'，减均值后都为零':'绿箭头提高相对概率，橙箭头压低','本例只显示奖励项贡献的优势',flat?amber:sea)
  s.panel('四次采样',[['平均',sum(r)/4],['标准差',flat?0:0.5],['优势',adv.join(',')]],flat?'无组内差异':'有正有负',flat?amber:sea)
  return detail(compare?'改成四次全对':'算出每条的优势',compare?'如果四次全对，还有相对优势吗？':'怎样把方向对错变成更新信号？','书仍在右边。四次采样分别答“'+r.map(v=>v?'右':'左').join('、')+'”。答对给 1，答错给 0。',s.view(),
    flat?'四次'+same+'。减去均值后都是 0，组内分不出优劣。':'两次答对、两次答错。减去均值再除以标准差，得到 +1 或 −1。',
    '这里只展开 GRPO 的组内优势，用总体标准差，零方差时记作零。训练还涉及新旧策略比值、裁剪和可选的 KL 项。',
    ['看奖励差异','组内优势衡量这一次比同组平均好多少。全对和全错都可能无法拉开组内差距。','组内标准化',[['奖励',r.join('、')],['均值',sum(r)/4],['优势',adv.join('、')]]])
}

const identify=place=>lampNames[locateBook(place).target]??'先确认'
export default function finetune({rank=0,style=0,squeeze=0,fixed=0}={}) {
  const r=[2,1,4][rank],n=16*r,p=preference(squeeze)
  const preferred=style?'左灯，已经调好。':'书在左边，是左灯。'
  const rollout=fixed?[0,0,0,0]:[1,0,1,0]
  const prediction=i=>fixed?'左灯':identify(i)
  const test=i=>bench({place:i,target:locateBook(i).target,look:[-1,1,0][i],legend:'换图验收',
    caption:i===2?'两灯与书等距，不能唯一定位':'问题不变，只改书的位置',
    rows:[['期望',identify(i)],['回答',prediction(i)]],output:prediction(i)===identify(i)?'符合条件':'答错了',
    accent:prediction(i)===identify(i)?undefined:'#ffbf69'})
  return [
    [f('问它一个问题','问“哪盏灯？”，它为什么继续写手册？','桌上有了指向左灯的线索。预训练让模型擅长续写，接下来要教它在问号后直接回答。',bench({place:0,target:0,legend:'训练样本',rows:[['图像','书在左'],['问题','哪盏灯？']],output:'期望「左灯。」',caption:'把问题与正确回答拼成一条训练样本'}),
      '固定这张图和一条示范，追踪第一个决定方向的字。','监督微调 SFT 用示范回答作为目标。这里把图像作为额外条件，单独画出文字序列，每个字和标点占一格。',
      ['看一条监督样本','一条样本里既有条件也有目标。问题参与模型计算，回答部分提供直接的学习信号。','图像条件固定',[['问题','哪盏灯？'],['回答','左灯。'],['文字序列','7 格']]])],
    [false,true].map(keep=>f(keep?'把首字补回来':'错开一格',keep?'应该从哪一格开始算损失？':'最难猜的字，怎么没学到？',
      '输入和目标已经错开一格。上排读到问号，下排就应该检查“左”。',labels(keep),
      keep?'只跳过前三个目标，方向、灯和句号都参与计分。':'把四格全遮住，模型只能从“灯。”拿到直接反馈。',
      '外部已移位时，提示长 P，忽略 P − 1 格。若框架内部移位，通常在原序列遮住提示的 P 格。损失掩码和注意力掩码用途不同。',
      ['检查标签边界','逐个检查“读到哪一个字，下一格该猜什么”。先确定移位发生在哪里，再决定遮几格。','参与平均的目标',[['读到','哪盏灯？'],['预测','左'],['计分',keep?'左灯。':'灯。']]],{step:keep?3:2,closeups:[feedback(keep)]})),
    [f('接一条旁路','保留旧权重，怎样改变输出？','把八维输入压窄，再展开回八维。改变中间宽度，数一数需要训练的色块。',adapter(r),
      '原矩阵仍参与前向计算。宽 '+r+' 时，旁路训练 '+n+' 个参数。','LoRA 用 ΔW = BA 约束更新的秩。这里省略缩放项。宽 4 时参数量已和 8 × 8 相同，秩上限依然只有 4。',
      ['压缩后再展开','每增加一个通道，A 要增加一行，B 要增加一列。两个方向各多 8 个参数。','旁路与全量比较',[['A 与 B',2+' × 8 × '+r],['可训练',n+' / 64'],['最大秩',r]]],
      {choice:choose('rank','旁路宽度','宽 2','宽 1','宽 4'),step:[3,2,4][rank],closeups:[adapterView(r),zeroB()]})],
    [f('比较两个回答','方向都答对，就该给同样的反馈吗？','一句话指出书的位置，另一句声称灯已经调好。检查桌面和操作日志，再选要鼓励的答案。',bench({place:0,target:0,legend:'核对证据',rows:[['左灯','80%'],['写入','0 次']],output:style?'声称已调好':'说明位置',caption:preferred,accent:style?'#ffbf69':undefined}),
      style?'没有任何写入记录。偏好这种回答会鼓励虚报完成。':'方向有图像依据，回答也没有声称执行操作。','偏好对由同一输入和两个候选组成。标签决定比较方向。仅按语气或格式打分，可能奖励没有依据的回答。',
      ['给一对回答排序','只核对“左灯”两个字，会漏掉回答中错误的完成声明。','选中的回答',[['偏好',preferred],['实际操作','0 次'],['有依据',style?'否':'是']]],
      {choice:choose('style','选择首选回答','说明位置','声称已调好')})],
    [f('比较概率比','更偏好一个回答，它的概率就会升高吗？','首选“'+preferred+'” 参考模型给它 40%，给落选回答 30%。对比三组当前概率。',chips(p),
      '首选与落选的概率比变为参考值的 '+fix(Math.exp(p.margin))+' 倍。偏好目标只约束这一对的相对变化。',
      'β = 1，分差 = ln('+p.a+' / 0.4) − ln('+p.b+' / 0.3) = '+fix(p.margin)+'。DPO 损失 = ln(1 + exp(−分差)) = '+fix(p.loss)+'。',
      ['对照同一个参考模型','分差比较两份回答各自相对参考模型的变化。整段回答的概率可以同时变小。','整段回答概率',[['首选',pct(p.a)],['落选',pct(p.b)],['损失',fix(p.loss)]]],
      {choice:choose('squeeze','对比分布','两者都下降','一升一降','同时减半'),step:[3,2,1][squeeze],closeups:[preferenceView(p)]})],
    [f('验收训练结果','如果它每次都说左灯呢？','先把书放左边。查图和固定回答两种策略都能过这一题。',test(0),
       '单题答对区分不了两种策略。把书移到右边再问一次。','用成对反事实样本消除固定答案的捷径。后面比较的是两种候选策略，使用预设的奖励样本演示组内计算。',
       ['两个策略的共同得分','如果测试照片里书总在左边，忽略图像也能取得满分。','左侧样本',[['根据位置','左灯'],['固定回答','左灯'],['奖励','都是 1']]]),
     f('交换书的位置','怎样排除只会背答案的策略？','现在只改变图像，问题和评分规则保持相同。',test(1),
       fixed?'固定说左灯只能过一半。假如这一题采样四次都答错，能学到什么？':'两张图都答对了。再看四条采样的奖励能否提供新的反馈。','验证器对照真实位置。单次测试正确率和一组训练采样中的奖励差异，是两个不同的量。',
       ['比较两张图','把两张图组成一对。只有方向随输入正确改变，才说明策略通过了这次对照。','成对验收',[['书在左',prediction(0)],['书在右',prediction(1)],['正确',fixed?'1 / 2':'2 / 2']]],
       {choice:choose('fixed','候选策略','先看位置','总说左灯'),step:3,closeups:[rewards(rollout),clipView(advantages(rollout)),rewards([1,1,1,1],true)]})],
    [f('加入等距样本','两边一样近时，怎样才算答对？','把书放在正中间。验证器还要接受有依据的追问。',test(2),
      fixed?'固定策略只通过一道。测试集要覆盖无法定位的情况。':'三题通过。下一步算算生成回答需要读多少数据。','这里对三种观测各测一次。真实评测还需要改变背景、问法和物体位置，检查是否依赖无关线索。',
      ['单独检查有歧义的请求','测试集如果只有明确答案，就无法检查系统是否会在证据不足时追问。','三题验收',[['等距时',prediction(2)],['期望','先确认'],['正确',fixed?'1 / 3':'3 / 3']]],{step:3})],
  ]
}
