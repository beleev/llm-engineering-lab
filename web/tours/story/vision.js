import { stage,range } from '../basic/volume.js'
import { fix,pct } from '../course/ink.js'
import { blue,sea,violet,amber,ink } from './art.js'
import { note } from './frames.js'
import { closeup } from './teaching.js'

const pale='#aec4dd', tones=[blue,sea,violet]

// 只计算左上角这一块的示例投影。四块共享一张表。
export function projectPatch() {
  const s=stage('vision-projection',-.38,.51,[43,30,376,246])
  const x=[2,1], w=[[1,0,1],[0,1,-1]]
  const y=w[0].map((_,j)=>x[0]*w[0][j]+x[1]*w[1][j])
  range(2,i=>{
    const z=i*78-39
    s.tile('in'+i,[-158,0,z],[46,16*x[i],55],blue)
    s.tag('in'+i,'输入 '+x[i],blue,-33,i?28:-28,77)
    range(3,j=>{
      const k=i+'-'+j,p=[(j-1)*50,2,z]
      s.tile('cell'+k,p,[44,10+16*Math.abs(w[i][j]),59],j===2?sea:pale)
      if(j===2) {
        s.cable('read'+i,[-131,0,z],p,blue,2.1,50)
        s.cable('add'+i,p,[174,0,56],sea,2.4,44)
      }
    })
  })
  range(3,i=>s.tile('out'+i,[174,0,(i-1)*56],[41,15*y[i],49],i===2?sea:pale))
  s.tag('cell0-2','同一列',ink,0,-42,86)
  s.tag('out2','第三项 '+y[2],sea,14,28,94,true)
  s.describe('每一列把两个输入合成一个数','第 3 列　2 × 1 + 1 × (−1) = '+y[2],sea)
  s.panel('一块图的变化',[['原特征','['+x+']',blue],['投影表','2 × 3'],['新特征','['+y+']',sea]],'宽度变成 3',sea)
  return closeup('算一个图块','两个特征，怎样放进三格宽的文字输入？',
    '看左上图块的两项特征。跟随蓝线走到绿色一列，两个数各乘一个权重，再相加。',s.view(),
    '同一张表用四次，四块图就变成四行，每行三个数。现在可以和问题拼在一起。',
    note('投影只改变每行宽度','取一个教学图块，假设视觉编码器给出 [2, 1]。下表每一列都与这对数相乘，再把两项相加。','同一块图的三次点积',
      [['第一列','[1, 0]','2'],['第二列','[0, 1]','1'],['第三列','[1, −1]','1']],
      '特征是演算用的假设值。真实模型通过训练学到这张投影表。'),
    '用行向量计算 [2, 1] × [[1, 0, 1], [0, 1, −1]]，结果是 [2, 1, 1]。与图块数无关的两个维度决定了投影表的形状。')
}

export function matchClues(m,k) {
  const s=stage('clues',-.34,.46,[65,24,382,251])
  const names=['窗外','字条','杯壁'], total=m.scores.reduce((a,x)=>a+Math.exp(x),0)
  const score=m.scores[k], weight=m.weights[k], key=m.keys[k],q=m.query
  s.ball('query',[-157,9,0],15,blue)
  s.tag('query',k?'问时间':'问带什么',blue,-9,-34,106,true)
  range(3,i=>{
    const z=(i-1)*94, h=140*m.weights[i],c=i===k?sea:pale
    s.tile('key'+i,[-33,0,z],[36,30,48],i===k?violet:pale)
    s.cable('line'+i,[-151,0,0],[-42,0,z],i===k?violet:pale,i===k?3:1.3)
    s.rod('to'+i,[-13,0,z],[94,0,z],c,i===k?3:1.4,true)
    s.tile('part'+i,[125,h/2,z],[52,h,56],c)
    s.tag('part'+i,names[i],i===k?sea:ink,44,-9,61,i===k)
  })
  s.tag('key'+k,'匹配 '+fix(score),violet,0,-42,117)
  s.describe('查询的两项分别乘键，再加起来',
    '('+q[0]+' × '+key[0]+' + '+q[1]+' × '+key[1]+') ÷ √2 ≈ '+fix(score),violet)
  s.panel(names[k]+' 的份额',[['分数',fix(score),violet],['取指数',fix(Math.exp(score))],['三项和',fix(total)]],pct(weight),sea)
  return closeup('算线索的份额','为什么'+names[k]+'分到 '+pct(weight)+'？','蓝球带着问题，紫块是这条线索的键。看右边三根柱，越高表示读回的比例越大。',s.view(),
    score?'这条线索的分数更高。另两处虽然得 0 分，取指数后仍各占一份。':'三个匹配分都是 0，取指数后都是 1。平均分到三分之一，也读不到不存在的雨信号。',
    note('同一张图，问题改变了分配','这里用两维教学向量。第一项与雨有关，第二项与时间有关。只改变问题，三个键和值都不动。',
      '沿着'+names[k]+'算一遍',[['查询 Q','['+q+']'],['键 K','['+key+']'],['份额',fix(Math.exp(score))+' ÷ '+fix(total)+' ≈ '+pct(weight)]],
      '份额还要乘这条线索提供的内容。这里只看对应分量，得到 '+pct(weight)+' × '+m.values[k][k]+' ≈ '+fix(m.output[k])+'。'),
    '缩放点积后，三项分数是 '+m.scores.map(fix).join('、')+'。对它们取指数并除以总和，得到 '+m.weights.map(pct).join('、')+'。再按份额混合三个值向量。')
}

export function pickAnswer(m) {
  const s=stage('choose-answer',.33,.38,[36,28,393,250])
  const scores=[...m.features.map(x=>x*4),0],names=['带伞','时间','看不出雨']
  const best=m.probs.indexOf(Math.max(...m.probs))
  const rows=scores.map((v,i)=>{
    const x=(i-1)*114,h=m.probs[i]*155
    s.tile('stand'+i,[x,-6,0],[96,10,86],pale)
    s.tile('prob'+i,[x,h/2,0],[69,h,60],i===best?sea:tones[i],i===best?1:.55)
    s.tag('prob'+i,m.probs[i]<.001?'不到 0.1%':pct(m.probs[i]),i===best?sea:ink,0,-25,82,i===best)
    return [names[i],fix(v),i===best?sea:ink]
  })
  s.describe('前两项乘 4，第三个候选固定为 0 分',best===2?'两个负分都输给了 0 分':fix(m.features[best])+' × 4 ≈ '+fix(scores[best]),sea)
  s.panel('三个候选的得分',rows,names[best]+'胜出',sea)
  return closeup('比较三个候选','模型为什么选「'+m.answer+'」？','从左到右依次是带伞、时间和看不出下雨。右边是原始得分，柱高是换算后的概率。',s.view(),
    '最高一项占 '+pct(m.probs[best])+'。回答从三个候选里选出，时间来自原来的字条。',
    note('回答还要经过一次选择','线索与问题相加后，把正的部分再加一次。为了看清结果，这里只给出三种候选。','把得分变成概率',
      rows.map(([name,v],i)=>[name,v,pct(m.probs[i])]),'分数有正有负。把分数取指数，分别除以总和就得到三根柱的高度。'),
    '这是一个两维的示意读出层，前两项分别放大四倍，保留 0 分给第三个候选。在这三个分数上做 softmax，再选概率最高的答案。')
}
