import { first,fmt } from './figures.js'
import { dot,vocab } from './model.js'
import { sharedView } from './loss-views.js'
import { stage } from './volume.js'
import { blue,sea,violet,amber,ink } from '../story/art.js'
import { note } from '../story/frames.js'

const {w,b,f}=first
const fixed=v=>fmt(v,4)
const gradient=b.ds[3]
const head=dot(gradient,w.head[0])
const contribution=gradient[3]*w.head[0][3]
const direct=b.dBlock[3][0], mlp=b.mlp[3][0], hidden=b.dh[3][0]
const branch=b.branch[3][0], last=b.dx[3][0]
const tones=[blue,violet,sea]

// 回程与前向的左右方向相反。所有箭头都朝向需要累加梯度的输入。
function output() {
  const s=stage('reverse-head',.33,.32,[101,49,333,258])
  const end=[-140,0,0]
  s.ball('total',end,12,blue)
  gradient.forEach((v,j)=>{
    const y=(2.5-j)*30,c=j===3?amber:blue
    const result=v*w.head[0][j]
    const p=[145,y,0], mid=[16,y,0]
    s.tile('score'+j,p,[19,18,30],c,j===3?1:.47)
    s.rod('weight'+j,[135,y,0],[29,y,0],c,j===3?3:1.2,true)
    s.tile('product'+j,mid,[17,16,12+Math.abs(result)*590],c)
    const z=y/14
    s.rod('part'+j,[7,y,0],[-125,z,0],c,j===3?3:1.3,true)
    s.grow([7,y,0],.25,.85)
  })
  s.tag('score3','从 o 回传',amber,71,-5,99,true)
  s.tag('product0','各乘一个权重',ink,-24,-30,141)
  s.tag('total','加回第一项',blue,-51,-44,117,true)
  s.describe('橙色这一路，把分数的梯度乘回权重',
    fixed(gradient[3])+' × ('+fixed(w.head[0][3])+') ≈ '+fixed(contribution),amber)
  s.panel('回到输出表输入',[['来自 o',fixed(contribution),amber],['其余五项',fixed(head-contribution),blue]],
    '合计 '+fixed(head))
  return s.view()
}

// 前向时三项共用一个尺度。回传时，改动第一项也会通过尺度影响另两项。
function throughNorm() {
  const rms=f.final.rms[3], plain=head*w.final[0][0]/rms, extra=direct-plain
  const s=stage('reverse-norm',-.2,.3,[36,24,398,256])
  const hub=[-8,-32,0],out=[-151,0,0]
  for(let i=0;i<3;i++) {
    const p=[139,8,(i-1)*76]
    s.tile('end'+i,p,[31,32,36],tones[i])
    s.cable('scale'+i,p,hub,tones[i],2.8,-14)
  }
  s.ball('scale',hub,13,violet)
  s.ball('total',out,10,ink)
  s.cable('direct',[139,8,-76],[-119,3,0],blue,3.7,98)
  s.rod('directTip',[-119,3,0],[-139,0,0],blue,3.5,true)
  s.rod('extra',hub,[-139,-6,0],violet,3.4,true)
  s.tag('end0','第一项',blue,9,-32,83)
  s.tag('total','相加',ink,0,-36,65)
  s.tag('scale','三项共用的除数',violet,0,34,157,true)
  s.describe('先按原来的尺度折算，再补上尺度的变化',
    fixed(plain)+' + '+fixed(extra)+' ≈ '+fixed(direct),violet)
  s.panel('从归一化返回',[['收到',fixed(head),blue],['除以',fixed(rms)],['先得到',fixed(plain),blue],['再补上',fixed(extra),violet]],'合计 '+fixed(direct))
  return {
    title:'三个数用同一个除数，会互相影响吗？',
    why:'看上面的蓝线。先把除数当成固定的，算出第一份。下面三条线提醒我们，第一项变了，除数也会变。',
    world:s.view(),step:2.1,
    result:'只算蓝线会漏掉 '+fixed(extra)+'。三项都参与计算除数，所以另外两项也会影响这里的梯度。',
    proof:'末层三个增益都是 1，记输入为 x，均方根为 r，传回的梯度为 g。第一项的梯度为 g₁ / r − x₁ × (x · g) / (3r³)。前半是蓝线，后半是共用除数带来的修正。',
    note:note('分母也会变化','前向时，三个数各自除以相同的均方根。改动第一个数，分子和分母都会变。只沿分子回传，会漏掉通过分母对三项造成的影响。','反向穿过最后一次归一化',
      [['先按原尺度折算',fixed(head)+' ÷ '+fixed(rms)],['共用除数的修正',fixed(extra)],['传给前馈层',fixed(direct)]],
      '现在拿着相加后的结果回到前馈层末尾，那里还有两条路要走。')
  }
}

// 与残差连接对应的两条回传路径。弧线绕过子层，另一条经过子层的局部导数。
function junction(attention) {
  const s=stage('reverse-add',-.23,.35,[26,28,399,240])
  const start=[162,0,0],end=[-160,0,0]
  const c=attention?sea:violet
  s.ball('right',start,10,blue)
  s.ball('left',end,12,amber)
  s.cable('skip',[153,0,0],[-126,0,0],amber,3.8,133)
  s.rod('skip-tip',[-126,0,0],[-147,0,0],amber,3.5,true)
  const n=attention?3:6
  for(let i=0;i<n;i++) {
    const p=[0,-37,(i-(n-1)/2)*33]
    const hue=attention?tones[i]:c
    s.cable('out'+i,start,p,hue,2.3,-15)
    s.tile('unit'+i,p,[24,33,22],hue)
    s.cable('back'+i,p,[-122,-17,0],hue,2.3,-15)
  }
  s.rod('end',[-122,-17,0],[-147,-6,0],c,3.5,true)
  s.tag('right','梯度进来',blue,0,-31,97)
  s.tag('left','两路相加',amber,0,-34,100,true)
  s.tag('unit'+(n-1),attention?'经 Q、K、V':'经过前馈层',c,0,25,127)
  s.ball('top',[13.5,99.75,0],4,amber)
  s.tag('top','原样返回',amber,0,-24,100)
  const x=attention?hidden:direct, y=attention?branch:mlp, total=attention?last:hidden
  s.describe(attention?'注意力也有一条绕行的路':'加法分两路回传，回到同一输入再加',
    fixed(x)+(y<0?' − ':' + ')+fixed(Math.abs(y))+' ≈ '+fixed(total),amber)
  s.panel(attention?'回到第 4 格输入':'回到前馈层输入',
    [['直达',fixed(x),amber],[attention?'注意力':'前馈层',fixed(y),c]],'合计 '+fixed(total),blue)
  return s.view()
}

export function backtrack(index,mergeNote) {
  if(index===0)return {
    title:'猜错 o，怎么知道前面哪一项该改？',
    why:'恢复原分数，从右往左读。先跟橙色的 o 走，再把另外五个字母传回的影响加进来。',
    world:output(), step:2.1,
    result:'o 的梯度和权重都是负数，乘起来变正了。六项相加，得到输出表输入的第一个梯度。',
    proof:'每个候选分数都用到了这一个输入。按链式法则，沿每条边乘当时的权重，把六条边的贡献相加。这里只追踪第 4 格的第一项。',
    trace:[['候选','分数梯度','权重','乘积'],...vocab.map((v,j)=>[v,fixed(gradient[j]),fixed(w.head[0][j]),fixed(gradient[j]*w.head[0][j])])],
    note:note('一份输入影响六个分数','前向时，一个输入乘六个权重，分别参与六个字母的打分。倒过来时，也要算上全部六个分数对它的影响。','追踪输出表输入的第一项',
      [['从 o 传回',fixed(contribution)],['其余五项',fixed(head-contribution)],['相加',fixed(head)]],
      '另两项也这样算。再把三个梯度一起穿过最后的归一化，回到前馈层输出。')
  }
  if(index===1)return throughNorm()
  if(index<4) {
    const attention=index===3
    const name=attention?'注意力':'前馈层'
    const x=attention?hidden:direct,y=attention?branch:mlp,total=attention?last:hidden
    return {
      title:attention?'读前文的三条路，怎么传回来？':'前面做了一次加法，倒着该怎么走？',
      why:attention?'上方橙线把刚算出的梯度原样带回。下方经过注意力层，三种颜色对应查询、键和值。':'从右边的蓝点开始。刚才向前做加法的地方，倒过来要沿两条路各走一次。',
      world:junction(attention), step:attention?4:2.2,
      result:attention?'注意力这一路传回负数，抵消了直达的一小部分。得到的 '+fixed(last)+' 只算了第 4 格。':'直达的一份没有变，前馈层另传回 '+fixed(mlp)+'。相加得到 '+fixed(hidden)+'，继续往前传。',
      proof:attention?'Q、K、V 都用过同一行归一化输入。把三路梯度相加，穿过最初的归一化，再加上直达梯度。下表只列第 4 格。':'对于 y = h + F(h)，加号把收到的梯度分别送给 h 和 F(h)。经过 F 的分支还要穿过两张权重表、激活函数和归一化，回到 h 时再和直达分支相加。',
      trace:attention?[['归一化后','第一项','第二项','第三项'],...b.paths.map((path,i)=>['QKV'[i],...path[3].map(fixed)]),['三路合计',...b.combined[3].map(fixed)]]:
        [['路径','第一项','第二项','第三项'],['直达',...b.dBlock[3].map(fixed)],['经前馈层',...b.mlp[3].map(fixed)],['合计',...b.dh[3].map(fixed)]],
      note:note('倒着走过'+name,attention?'同一个输入在注意力层分成三份。把三路梯度合起来，再穿过归一化，才是下路传回的结果。':'前向时保留原输入的那条线，反向也能原样传回梯度。另一条线经过前馈层，它的影响要单独计算。',
        '追踪第 4 格的第一项',[['直达',fixed(x)],['经'+name,fixed(y)],['相加',fixed(total)]],
        attention?'现在到达第 4 格。还有第 3 格的 l 也查过同一行参数。':'前馈层内部的负值经过 ReLU 时归零，对应的反向梯度也被挡住。把剩余的梯度带回输入处，再加上直达的一份。')
    }
  }
  return {
    title:'两个 l 共用一行参数，听哪一个？',
    why:'紫线只动第 3 格，蓝线只动第 4 格。改共享的字母向量时，两个位置沿橙线一起动。',
    world:sharedView(),step:5,note:mergeNote,
    result:'两处加起来是正数。把这个参数调小一点，平均损失就有望降低。',
    proof:'第 3 格传回 '+fixed(b.dx[2][0])+'，第 4 格传回 '+fixed(last)+'，合计 '+fixed(b.grads.tok[2][0])+'。两个位置都从同一行字母表读数，更新前要把它们的贡献相加。'
  }
}
