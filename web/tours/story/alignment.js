import { range, stage } from '../basic/volume.js'
import { dpoPair,dot } from '../calculations.js'
import { pct,fix } from '../course/ink.js'
import { blue,sea,violet,amber,ink } from './art.js'
import { note } from './frames.js'
import { closeup } from './teaching.js'

// 一道题同时演示掩码、分母和正确类别的梯度，只改变参与计分的标签。
export function feedback(keep) {
  const probs=[.2,.8,.95],count=keep?3:2
  const losses=probs.map((p,i)=>!keep&&!i?0:-Math.log(p)/count)
  const total=losses.reduce((a,b)=>a+b)
  const gradient=keep?(probs[0]-1)/count:0
  const s=stage('supervision',.39,.43,[29,28,396,238])
  const rows=['左','灯','。'].map((ch,i)=>{
    const x=113*(i-1), h=losses[i]*212, c=i?sea:keep?blue:amber
    s.tile('base'+i,[x,-6,0],[100,10,88],c)
    if(h)s.tile('term'+i,[x,h/2,0],[75,h,66],c)
    s.tag('base'+i,'猜「'+ch+'」',c,0,28,93)
    if(!i)s.tag(h?'term0':'base0',h?'重新计分':'被忽略',c,0,-42,110,true)
    return ['目标 '+ch,fix(losses[i]),c]
  })
  s.describe(keep?'首字猜对的概率只有 20%，纠正力度大':'首字被跳过，预测得再差也不扣分',
    keep?'首字梯度　(0.2 − 1) ÷ 3 ≈ '+fix(gradient):'首字梯度为 0',keep?blue:amber)
  s.panel('对平均损失的贡献',rows,'合计 '+fix(total),keep?blue:amber)
  return closeup('算首字的反馈',keep?'补回一个字，损失怎么反而高了？':'漏掉开头，损失看起来有多小？',
    '假设模型给「左、灯、。」分别留了 20%、80%、95% 的概率。柱越高，这一字给平均损失加得越多。',s.view(),
    keep?'预测完全没变。最难的「左」重新参加计分，模型终于能从这次错误里学到东西。':'现在只看后两个容易的字。小损失掩盖了第一个字的问题。',
    note('只调整哪些字要计分','固定同一组示例概率。对每个参与计分的字，取正确字概率的负对数，再除以计分字数。',
      '计分的字有 '+count+' 个',[['第一个字',keep?'参与':'跳过'],['平均损失',fix(total)],['首字分数的梯度',fix(gradient)]],
      '这里看的是首字分数直接收到的梯度。其他位置仍可通过共享参数影响它。'),
    '只对有效标签求平均。对正确字的得分求导为 (p − 1) ÷ 有效标签数。跳过的位置对这一项损失没有直接贡献。')
}

// 取 A 的前 r 行、B 的前 r 列。只跟踪第一个输出坐标，旁路缩放设为 1。
export function adapterSample(r) {
  const x=[2,1,0,0,0,0,0,0]
  const a=[[1,0],[0,1],[1,-1],[-1,1]].slice(0,r).map(row=>row.concat(x.slice(2)))
  const b=[1,-1,1,1].slice(0,r)
  const inner=a.map(row=>dot(x,row))
  const parts=b.map((v,i)=>v*inner[i])
  const change=dot(inner,b)
  return {x,a,b,inner,parts,change,updated:3+change}
}

export function adapterView(r) {
  const {inner,b,parts,change,updated}=adapterSample(r)
  const s=stage('adapter',.29,.44,[40,27,388,236])
  const out=[157,0,0],input=[-160,0,0]
  s.cable('skip',input,out,blue,3.5,139)
  s.ball('frozen',[-4,104,0],7,blue)
  s.tag('frozen','冻结输出 3',blue,0,-26,119,true)
  range(8,j=>{
    s.tile('in'+j,[-154,0,(j-3.5)*21],[27,18,17],j<2?blue:'#bfcee6')
    s.tile('out'+j,[152,0,(j-3.5)*21],[27,18,17],j? '#bfcee6':sea)
  })
  range(r,i=>{
    const z=59*(i-(r-1)/2),p=[-14,-11,z],c=parts[i]>0?sea:amber
    for(let j=0;j<2;j++)s.cable('a'+i+'-'+j,[-138,0,(j-3.5)*21],p,violet,1.4,-14)
    s.tile('channel'+i,p,[38,18+9*Math.abs(inner[i]),32],violet)
    s.cable('b'+i,p,[137,0,-73.5],c,2.8,-15)
  })
  s.tag('channel'+(r-1),r+' 条旁路',violet,0,37,102)
  s.tag('out0','新值 '+updated,sea,8,-32,92,true)
  s.describe('各路有加有减，再加回冻结的结果','修正量　'+(r===1?'2 × 1':parts.map((p,i)=>(i&&p>0?'+ ':'')+String(p).replace('-','− ')).join(' '))+' = '+change,violet)
  s.panel('第一项的修正',inner.map((v,j)=>['路 '+(j+1),v+' × '+b[j],parts[j]>0?sea:amber]),'3 + '+change+' = '+updated,violet)
  return closeup('沿旁路算一次','多开几条旁路，输出就一定更大吗？',
    '蓝线保留原输出 3。紫块是压缩后的数，经过右边的权重，绿色往上加，橙色往下减。',s.view(),
    r===1?'只有第一路传来 2，原来的 3 被改成 5。':'有的方向互相抵消。旁路更宽，能表示的变化更多，修正量却未必更大。',
    note('只追踪八个输出中的第一项','示例输入前两项是 2 和 1，另外六项为 0。先用 A 压缩，再乘 B 的第一行，就能看到这一项收到的修正。','示例缩放系数取 1',
      [['压缩结果',inner.join('，')],['展开权重',b.join('，')],['修正后',updated]],
      '真实训练会学习两张表。这里只固定一组数，观察前几条路径各贡献多少。'),
    '输出为 Wx + B(Ax)。示例只展示第一项，Wx 的第一项取 3。A 取 [1,0]、[0,1]、[1,−1]、[−1,1] 的前 '+r+' 行，其他列补 0。B 的第一行是 ['+b+']。')
}

// 横轴为首选概率，纵深为落选概率。网格始终满足两者之和小于 1。
export function lossAt(a,b) {
  return dpoPair(a,b,.4,.3).loss
}
export function preferenceView(pair) {
  const {a,b,margin,loss}=pair
  const s=stage('preference',-.32,.47,[37,15,389,254])
  const point=(x,z,height=0)=>[540*(x-.31),lossAt(x,z)*85+height,530*(.19-z)]
  const grid=[]
  range(17,j=>range(17,i=>grid.push(point(.05+i*.0325,.02+j*.02125))))
  s.nodes.push({id:'surface',kind:'surface',grid,p:grid[144],color:'#ffffff',size:[1]})
  for(let i=0;i<=16;i+=2)range(16,j=>{
    const k=i*17+j,t=j*17+i
    s.rod('row'+k,grid[k],grid[k+1],'#e0edff',.72,false,.65)
    s.rod('col'+t,grid[t],grid[t+17],'#e0edff',.72,false,.65)
  })
  s.rod('ratio',point(.08,.06,4),point(.46,.345,4),violet,3)
  s.ball('before',point(.4,.3,7),8,violet)
  s.ball('after',point(a,b,7),9,amber)
  s.tag('before','参考 4∶3',violet,49,-46,110)
  s.tag('after','现在 '+fix(a/b)+' 倍',amber,margin===0?-80:54,36,142,true)
  s.describe(margin===0?'沿紫线同时减半，概率比没变':'比值变大，橙点的损失更小',
    '首选 ÷ 落选　'+pct(a)+' ÷ '+pct(b)+' ≈ '+fix(a/b),amber)
  s.panel('只看两者的比值',[['原来',fix(.4/.3),violet],['现在',fix(a/b),amber],['对数差',fix(margin)]],'损失 '+fix(loss),sea)
  return closeup('看损失曲面','首选概率和偏好损失，为什么会分开走？',
    '往右增加首选概率，往远处增加落选概率，高度代表损失。整条紫线都保持 4∶3，橙点是当前模型。',s.view(),
    margin===0?'橙点沿紫线移动，两项概率都变小，损失仍是 0.693。':'哪怕两项同时下降，只要落选概率降得更快，比值就能上升，损失也能下降。',
    note('同一高度可以有多组概率','比较当前模型和参考模型的概率比。紫线上的点与参考模型有同样的偏好强度。','只改变两个候选的概率',
      [['首选 ÷ 落选',fix(a/b)],['比值变为原来的',fix(Math.exp(margin))+' 倍'],['其余回答',pct(1-a-b)]],
      '剩余概率流向其他回答。比较一对回答的相对偏好，无法单独决定首选回答出现的次数。'),
    '令 r = (首选 ÷ 落选) ÷ (0.4 ÷ 0.3)。本例 β = 1，DPO 损失为 ln(1 + 1/r)。橙点按当前概率计算，背景曲面只在概率和小于 1 的区域采样。')
}

export function clippedTerm(advantage,ratio) {
  const raw=advantage*ratio
  const limit=advantage*Math.max(.8,Math.min(1.2,ratio))
  return {raw,limit,used:Math.min(raw,limit)}
}

export function clipView(advantages) {
  const flat=advantages.every(n=>!n)
  const s=stage('policy-clip',-.13,.2,[52,26,556,180],660)
  const changes=[[.5,flat?.25:.75],[.5,.25]]
  const rows=changes.map(([old,next],i)=>{
    const x=i?142:-142,a=advantages[i],c=i?amber:sea,ratio=next/old
    const {raw,used}=clippedTerm(a,ratio)
    const point=(r,val)=>[x+(r-1)*136,(val-a)*84,0]
    s.rod('axis'+i,point(.2,a),point(1.8,a),'#9db4ce',1)
    s.rod('center'+i,point(1,a-.8),point(1,a+.8),'#9db4ce',1)
    s.rod('raw'+i,point(.2,.2*a),point(1.8,1.8*a),'#adc3dc',2.6)
    const bend=i?.8:1.2
    ;[.2,bend].forEach((r,j)=>{
      const end=j?1.8:bend
      s.rod('term'+i+j,point(r,clippedTerm(a,r).used),point(end,clippedTerm(a,end).used),c,3.4)
    })
    const p=point(ratio,used)
    s.ball('dot'+i,p,8,c)
    s.grow(point(1,a))
    s.tag('dot'+i,(i||flat?'左灯 ':'右灯 ')+fix(used),c,i?-10:10,-34,114,true)
    s.ball('before'+i,point(1,a),6,blue)
    s.tag('before'+i,'优势 '+(a>0?'+':'')+a,blue,0,40,92)
    return [i?'第 2 条':'第 1 条',fix(ratio),fix(raw),fix(used)]
  })
  s.flow(['原概率各 50%','右 75% · 左 25%',flat?'没有奖励信号':'两边都到达平台'],flat?amber:sea)
  return closeup('检查更新幅度',flat?'全错时，放大概率比能救回来吗？':'答对一次，就该一直提高它的概率吗？',
    '从蓝点出发，向右表示更可能选这个字。灰线是原始收益，彩线是裁剪后的收益。',s.view(),
    flat?'这四条的优势都是零。无论把概率改到哪里，这一项都没有梯度。':
    '答对的比值升到 1.5，收益只算到 1.2。答错的降到 0.5，收益只算到 −0.8。',
    note('让旧样本限制更新',flat?'前两条都答了左灯，优势都是 0。即使把左灯的概率从一半降到四分之一，这一项也无法奖励这种变化。':'前两条分别回答右和左。假设旧策略各给一半概率，试着把正确的“右”提高到 75%。横轴是新旧概率比。','样本 · 比值 · 未裁剪 · 取小值',rows,
      '正优势向右遇到平台，负优势向左遇到平台。裁剪消除继续推高收益的动力，不保证概率比一定落在区间内。'),
    '以 PPO 和部分 GRPO 实现使用的裁剪项为例，最大化 min(rA, clip(r, 0.8, 1.2) × A)。A 来自刚才的组内标准化。此处只算一个词，忽略 KL 惩罚及其他损失。')
}
