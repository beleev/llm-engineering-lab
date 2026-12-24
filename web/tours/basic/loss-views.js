import { first,round,fmt,percent } from './figures.js'
import { forward,lossOf,softmax,targets,rate } from './model.js'
import { ink,blue,gray,sea,amber,violet,white } from '../story/art.js'
import { stage,range } from './volume.js'

const gold='#f49514',red='#dc4c44'
const {f,w,b}=first

// 三种截面都固定其余变量。第二种把同一参数在两个位置的使用暂时分开。
export function scoreLoss(x,z) {
  const row=f.logits[3].slice()
  row[3]+=x
  row[5]+=z
  return first.loss+(Math.log(f.probs[3][3])-Math.log(softmax(row)[3]))/4
}
export function sharedLoss(x,z) {
  const pos=w.pos.map(row=>row.slice())
  pos[2][0]+=x
  pos[3][0]+=z
  return lossOf(forward({...w,pos}))
}
export function pairLoss(step,x,z) {
  const params=round(step-1).w
  const tok=params.tok.map(row=>row.slice())
  tok[2][0]+=x
  tok[2][1]+=z
  return lossOf(forward({...params,tok}))
}
export function pairUpdate(step) {
  const start=round(step-1),after=round(step)
  const [x,z]=start.w.tok[2].map((v,i)=>after.w.tok[2][i]-v)
  return {x,z,before:start.loss,pair:pairLoss(step,x,z),all:after.loss}
}

// 只缓存固定截面的网格，转动或移动滑杆不必重新跑上千次前向计算。
const cuts=new Map()
function landscape(name,extent,loss,yaw,tilt) {
  const s=stage(name,yaw,tilt,[35,23,389,249])
  const n=16
  if(!cuts.has(name)) {
    const values=Array.from({length:(n+1)**2},(_,k)=>
      loss((2*(k%(n+1))/n-1)*extent,(2*Math.floor(k/(n+1))/n-1)*extent))
    const lo=Math.min(...values),hi=Math.max(...values)
    const grid=values.map((v,k)=>[120*(2*(k%(n+1))/n-1),105*(v-lo)/(hi-lo),120*(2*Math.floor(k/(n+1))/n-1)])
    cuts.set(name,{grid,lo,hi})
  }
  const {grid,lo,hi}=cuts.get(name)
  const at=(x,z,rise=0)=>[120*x/extent,105*(loss(x,z)-lo)/(hi-lo)+rise,120*z/extent]
  s.nodes.push({id:'surface',kind:'surface',grid,p:grid[(grid.length-1)/2],color:white,size:[1]})
  for(let i=0;i<=n;i+=2)range(n,j=>{
    const idx=i*(n+1)+j,other=j*(n+1)+i
    s.rod('gx'+idx,grid[idx],grid[idx+1],white,.67,false,.48)
    s.rod('gz'+idx,grid[other],grid[other+n+1],white,.67,false,.48)
  })
  return {s,at}
}

export function scoreView(score) {
  const {s,at}=landscape('score',2,scoreLoss,.45,.65)
  range(16,i=>{
    const x=i/4-2
    s.rod('x'+i,at(x,0,1),at(x+.25,0,1),blue,2.55)
    s.rod('z'+i,at(0,x,1),at(0,x+.25,1),violet,1.35)
  })
  s.ball('point',at(score.delta,0,5),8,gold)
  s.tag('x15','提高 o',blue,11,29,81)
  s.tag('z15','提高 s',violet,22,-12,77)
  s.tag('point',score.delta?'移动后':'从这里出发',amber,-25,-33,115,true)
  s.describe(score.delta>0?'提高正确答案的分数，损失下降':score.delta<0?'降低正确答案的分数，损失上升':'沿蓝线往低处走，o 的分数会提高',
    score.delta?'平均损失　'+fmt(first.loss,4)+' → '+fmt(score.loss,4):'梯度　('+fmt(score.p,4)+' − 1) ÷ 4 ≈ '+fmt(score.grad,4))
  s.panel('只动 o 的分数',[['改变量',fmt(score.delta,1)],['猜中 o',percent(score.p),sea],['平均损失',fmt(score.loss,4)]],
    '斜率  '+fmt(score.grad,4),blue)
  return s.view()
}

export function sharedView() {
  const {s,at}=landscape('shared',.18,sharedLoss,.62,.83)
  range(16,i=>{
    const a=.18*(i/8-1),c=a+.18/8
    s.rod('x'+i,at(a,0,2),at(c,0,2),violet,2)
    s.rod('z'+i,at(0,a,2),at(0,c,2),blue,2)
    s.rod('joint'+i,at(a,a,2),at(c,c,2),gold,3.4)
  })
  s.ball('point',at(0,0,5),8,ink)
  s.tag('x15','只改 l₃',violet,20,15,81)
  s.tag('z15','只改 l₄',blue,-20,18,81)
  s.tag('joint15','两个位置一起改',amber,0,30,152,true)
  s.describe('两个位置查了同一行，梯度也要相加',
    fmt(b.dx[2][0],4)+' + '+fmt(b.dx[3][0],4)+' ≈ '+fmt(b.grads.tok[2][0],4),amber)
  s.panel('同一个参数',[['经 l₃',fmt(b.dx[2][0],4),violet],['经 l₄',fmt(b.dx[3][0],4),blue]],
    '相加  '+fmt(b.grads.tok[2][0],4),amber)
  return s.view()
}

export function adamView(update,before,delta) {
  const {step}=update
  const {s,at}=landscape('adam'+step,.075,(x,z)=>pairLoss(step,x,z),.38,.81)
  const g=round(step-1).b.grads.tok[2], k=-.05/Math.hypot(g[0],g[1])
  const current=at(0,0,5)
  s.ball('start',current,6,ink)
  s.rod('steep',current,at(k*g[0],k*g[1],5),blue,2.4,true)
  s.tag('steep','此刻最陡下坡',blue,26,31,134)
  if(!before) {
    s.rod('update',current,at(delta.x,delta.z,5),gold,3.45,true)
    s.tag('update','Adam 实际走法',amber,-47,-26,142,true)
  }
  s.describe(before?'蓝箭头只用这一步的梯度找下坡':'步长乘梯度均值，再除以均方根取反',
    before?'第一项的梯度　'+fmt(update.gradient,4):'−'+rate+' × '+fmt(update.m,4)+' ÷ '+fmt(update.rms,4)+' ≈ '+fmt(update.end-update.start,4),before?blue:amber)
  s.panel('第 '+step+' 次更新',[['原损失',fmt(delta.before,4)],['改两项',fmt(before?delta.before:delta.pair,4),amber],
    ['改全部',fmt(before?delta.before:delta.all,4),sea]],before?'等待更新':'首项 '+fmt(delta.x,4),amber)
  return s.view()
}

export function questionLoss() {
  const s=stage('questions',-.44,.41,[34,19,389,254])
  const after=round(1)
  s.deck('tasks',0,0,0,331,130,2)
  targets.forEach((id,i)=>{
    const x=80*(i-1.5)
    ;[f,after.f].forEach((run,j)=>{
      const h=-Math.log(run.probs[i][id])*67
      s.tile('loss'+i+j,[x,h/2,j?32:-32],[56,h,44],j?i===3?red:sea:'#afc6ed')
    })
    s.tag('loss'+i+'1','ello'[i],i===3?red:sea,0,24,39)
  })
  s.tag('loss31','最后一题更高了',red,14,-33,150,true)
  s.describe('柱子越低，正确答案的概率就越高',
    '最后一题　'+percent(f.probs[3][3])+' → '+percent(after.f.probs[3][3]),red)
  s.panel('四题平均损失',[['更新前',fmt(first.loss,4),gray],['更新后',fmt(after.loss,4),sea]],
    '末题  '+percent(after.f.probs[3][3]),red)
  return s.view()
}

export function checkpoints(count) {
  const s=stage('training',-.61,.45,[38,24,392,249])
  s.deck('training',0,0,0,279,243,7)
  // 由近及远是训练步。固定同一道题，避免把生成途中改掉的前缀混进来。
  range(21,t=>{
    const z=(10-t)*11
    const snap=round(t)
    snap.f.probs[3].forEach((p,j)=>{
      const c=j===3?sea:t===count?blue:'#aec5e6'
      const h=p*169
      s.tile('token'+t+'_'+j,[(j-2.5)*45,h/2,z],[38,h,9],c,j===3||t===count?1:.54)
    })
    if(t===count) {
      s.ball('selected',[22.5,snap.f.probs[3][3]*169+4,z],6,gold)
      s.tag('selected','第 '+count+' 次',amber,5,-26,83)
    }
  })
  s.tag('token0_0','起点',gray,-20,21,61)
  if(count!==20) s.tag('token20_5','20 次',gray,15,-22,69)
  const snap=round(count)
  s.describe('沿绿色这一列，看模型有多想选 o',
    '从没练过到第 '+count+' 次　'+percent(f.probs[3][3])+' → '+percent(snap.f.probs[3][3]),sea)
  s.panel('给定 hell',[['平均损失',fmt(snap.loss)],['读 e₂',percent(snap.f.attn[3][1]),blue],['猜 o',percent(snap.f.probs[3][3]),sea]],
    '第 '+count+' 次练习',sea)
  return s.view()
}
