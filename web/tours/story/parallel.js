import { stage,range } from '../basic/volume.js'
import { blue,violet,sea,amber,ink } from './art.js'
import { closeup } from './teaching.js'
import { note } from './frames.js'
import { sum } from '../course/ink.js'

const colors=[blue,sea,violet],red='#cf3948'

// 锁定镜头和容量线，让新分片与上一步按同一把尺子比较。
export function memoryBank(sizes,level,single) {
  const s=stage('card-memory',.38,.36,[24,16,385,238])
  const count=single?1:4, total=sum(sizes), room=40-total
  const x=i=>single?0:(i-1.5)*97
  range(count,i=>{
    s.tile('base'+i,[x(i),-5,0],[93,8,90],'#799bc7')
    let low=0
    sizes.forEach((v,j)=>{
      const h=1.7*v
      s.tile('slice'+i+j,[x(i),low+h/2,0],[78,h,71],colors[j])
      low+=h
    })
    s.rod('limit'+i,[x(i)-45,68,42],[x(i)+45,68,42],red,2.3)
    if(!single)s.tag('base'+i,'卡 '+(i+1),ink,(i-1.5)*8,29,46)
  })
  const span=single?48:194
  s.tile('ceiling',[0,68,0],[span*2,1.4,90],red,.22)
  s.tag('limit'+(count-1),'40 GB 上限',red,single?-119:22,-34,110,true)
  s.tag('slice0'+(level?3-level:2),['更新记录','分更新记录','再分梯度','再分权重'][level],colors[level?3-level:2],single?90:-53,-34,118)
  const why=['先看一张卡，三类数据都要放进去','紫色分四份，蓝色和绿色仍各存一份','再把梯度分四份，刚好降到红线下','权重也分开，留出临时计算空间']
  s.describe(!single&&!level?'四张卡复制四套，每张仍然超限':why[level],sizes.join(' + ')+' = '+total+' GB',room<0?amber:sea)
  s.panel('每张卡的常驻量',['权重','梯度','更新记录'].map((name,j)=>[name,sizes[j]+' GB',colors[j]]),
    (room<0?'超出 ':'还剩 ')+Math.abs(room)+' GB',room<0?red:sea)
  return {...s.view(),reference:[{p:[0,95,0],size:[single?255:389,207,96]}]}
}

// 拼在同一行后，后半篇对前半篇的注意力必须被屏蔽。
export function packedMask() {
  const s=stage('packing-mask',-.4,.88,[34,17,384,246])
  const n=8,split=6
  let visible=0,blocked=0
  range(n,i=>range(n,j=>{
    const future=j>i,cross=i>=split&&j<split
    if(cross)blocked++
    if(!cross&&!future)visible++
    const color=future?'#d8e4f4':cross?'#f0a775':i<split?blue:sea
    const h=future||cross?2:17
    s.tile(i+'-'+j,[(j-3.5)*35,h/2,(i-3.5)*29],[30,h,24],color)
  }))
  s.tag('2-1','第一篇内可读',blue,-16,-32,137,true)
  s.tag('7-2','跨篇要挡住',amber,0,26,118)
  s.tag('7-7','只读本篇',sea,21,23,100)
  s.describe('第 2 篇有两行，都不能偷看前六格','挡住 2 × 6 = '+blocked+' 对跨篇连接',amber)
  s.panel('能读到哪些格',[['原来',visible+blocked,blue],['跨篇',blocked,amber],['保留',visible,sea]],'21 + 3 = '+visible,sea)
  return closeup('拆开跨篇连线','挨在一起的两篇文档，怎么互不提示？',
    '每一行在读前文，每一列代表可读的位置。浅灰是未来，橙色是同一行里另一篇文章。',s.view(),
    '第二篇开头只能读自己。训练时还要忽略跨篇预测目标，避免让前一篇的末字去猜后一篇的首字。',
    note('一行存放两篇文章','只看 6 格和 2 格拼成的这一行。按普通因果规则，第 7 格本来能看见前 7 格。加上文章边界后，只能读自己的第 1 格。','数一数可见的格子',
      [['第一篇','1 + … + 6 = 21'],['第二篇','1 + 2 = 3'],['合计',visible+' 对']],
      '这些格子是允许读取的位置对。实际能省多少运算，还取决于实现能否跳过被挡住的区域。'),
    '因果遮罩允许 j ≤ i，分段后还要求两者属于同一篇。原三角形有 8 × 9 ÷ 2 = 36 对，去掉 '+blocked+' 对跨篇读取后剩 '+visible+' 对。')
}

export function votes(counts,means,byCard) {
  const s=stage('gradient-votes',.53,.5,[29,12,384,245])
  const weights=counts.map(n=>byCard?1:n)
  const amounts=means.map((v,j)=>v*weights[j])
  const count=sum(weights),total=sum(amounts)
  const rows=counts.map((n,i)=>{
    const x=91*(i-1.5),c=i%2?sea:blue
    range(n,j=>{
      const z=(j-(n-1)/2)*23
      s.tile('spot'+i+j,[x,-5,z],[71,6,21],'#a9bfdf')
      const h=means[i]*21
      s.tile('vote'+i+j,[x,h/2,z],[63,h,17],c,byCard&&j>0?.12:1)
    })
    s.tag('vote'+i+'0',weights[i]+' 票',c,0,-32,65)
    return ['卡 '+(i+1),means[i]+' × '+weights[i],c]
  })
  s.describe(byCard?'每卡只算一票，大批次的权重被压低':'每个位置一票，六格就算六票',
    amounts.join(' + ')+' = '+total,byCard?amber:sea)
  s.panel('均值乘票数',rows,total+' ÷ '+count+' = '+total/count,byCard?amber:sea)
  return closeup('数每张卡的票','第二张卡应该有几票？','一列代表一张卡。柱高是本卡的平均梯度，亮起的柱数是它在合并时的票数。',s.view(),
    byCard?'卡 1 和卡 2 现在各占四分之一。两格数据和六格数据的影响一样大。':'卡 2 有六个有效位置，占 6/16。它的权重正好是卡 1 的三倍。',
    note('把均值还原成总和','只看同一个参数。先用每卡均值乘票数，四张卡相加，再除以总票数。','四张卡投出的总量',
      [['各卡贡献',amounts.join('、')],['总票数',count],['合并梯度',total/count]],'要和整批逐位置平均一致，每个位置都要获得同样的权重。'),
    '局部平均梯度为 '+means.join('、')+'。这里用亮柱表示本卡均值被计入的次数，合并结果为 '+total+' ÷ '+count+' = '+total/count+'。')
}

export function costView(periods,selected) {
  const s=stage('checkpoint-cost',.32,.39,[23,25,396,242])
  const rows=periods.map(({interval,saved,lost,cost},i)=>{
    const x=100*(i-1)
    range(cost,j=>s.tile('bar'+i+j,[x,11+j*22,0],[77,19,72],j<saved/interval?blue:amber,i===selected?1:.38))
    s.tag('bar'+i+'0',interval+' 步存',ink,0,35,81,i===selected)
    return [interval+' 步',cost+' 格',i===selected?amber:ink]
  })
  const {interval,saved,lost,cost}=periods[selected]
  s.describe('蓝色是存档耗时，橙色是补算耗时',saved/interval+' 次存档 + '+lost+' 步补算 = '+cost+' 格',amber)
  s.panel('同在第 11 步掉线',rows,'本次 '+cost+' 格',amber)
  return closeup('比较总耗时','存得最勤，恢复总成本就最低吗？','三摞柱子都在第 11 步断线。看两种颜色的总高度，越低表示付出的额外时间越少。',s.view(),
    '本例每四步存一次最省。故障时刻或存档代价变了，最合适的间隔也会变。',
    note('固定故障时刻再比较','一格时间够写一份完整存档，也够完成一步训练。缩短间隔可以少补算，但写入的次数更多。','每 '+interval+' 步存一次',
      [['写入成本',saved/interval],['补算成本',lost],['合计',cost+' 格']],'这里只比较额外耗时。读回存档及重启的时间假定相同。'),
    '存档次数向下取整为 floor(11 ÷ '+interval+')。最近存到第 '+saved+' 步，还要重算 '+lost+' 步。')
}

// 一次交换发送“和、计数”这一对，不发送已经除过的均值。
// 下标异或 1、2 对应两轮不同的通信伙伴。
export function reduceRounds(counts,means,byCard) {
  const local=counts.map((n,i)=>{
    const weight=byCard?1:n
    return [means[i]*weight,weight]
  })
  const add=(prev,bit)=>prev.map((row,i)=>row.map((v,j)=>v+prev[i^bit][j]))
  const pairs=add(local,1)
  return [local,pairs,add(pairs,2)]
}

export function exchange(counts,means,byCard,round) {
  const s=stage('gradient-exchange',round===1?.075:-.075,.68,[50,41,560,155],660)
  const rounds=reduceRounds(counts,means,byCard)
  const from=rounds[round-1],to=rounds[round],axis=round===1?0:2
  const ports=i=>[(i%2-.5)*430,0,(Math.floor(i/2)-.5)*164]
  const unit=byCard?'卡':'格'
  const tuple=([a,b])=>a+' / '+b
  const rows=to.map((pair,i)=>{
    const p=ports(i),peer=i^round,q=ports(peer)
    const c=round===2?sea:i<2?blue:violet
    s.tile('board'+i,p,[120,9,66],c)
    range(4,j=>s.tile('chip'+i+j,[p[0]+(j-1.5)*24,9,p[2]],[21,9,34],ink))
    s.tag('board'+i,'卡'+(i+1)+' · '+tuple(pair),c,0,i<2?-42:37,131,true)
    // 双向线错开，包从伙伴板边出发，终点停在本卡入口前。
    const edge=(v,d)=>{
      const out=v.slice(),sign=p[axis]>0?1:-1
      out[axis]-=Math.sign(v[axis])*d
      out[2-axis]+=sign*16
      out[1]=16
      return out
    }
    const a=edge(q,axis?34:62),b=edge(p,axis?34:62)
    s.rod('receive'+round+i,a,b,c,2.1,true)
    s.ball('packet'+round+i,b.map((x,j)=>x*.7+a[j]*.3),8,amber)
    s.grow(a,.08,.85)
    return ['卡 '+(i+1),tuple(from[i]),tuple(from[peer]),tuple(pair)]
  })
  const [num,den]=to[0],mean=num/den
  s.flow(['卡 1 收卡 '+(round+1),'两项分别相加',round===1?'每卡有一半数据':num+' ÷ '+den+' = '+mean],round===1?blue:sea)
  return closeup(round===1?'相邻两卡交换':'上下两组交换',round===1?'四张卡没读过彼此的数据，怎样求和？':'同组的值已经相同，下一包该发给谁？',
    '卡上两数分别是梯度和、'+(byCard?'卡数':'有效位置数')+'。'+(round===1?'先左右交换。橙色小球带着两项，收到后各自相加。':'再上下交换。每张卡现在都能算出相同的平均值。'),s.view(),
    round===1?'卡 1 把 '+from[0][0]+' + '+from[1][0]+' 合为 '+num+'，计数相加得 '+den+'。另两张卡的数据还没合进来。':
      '两轮后每张卡都得到 '+mean+'。'+(byCard?'通信成功了，按卡平均却偏了。':'和单卡处理整批的结果相同。'),
    note('第 '+round+' 轮 · 每张卡都保留结果','从卡 1 看，收到卡 '+(round+1)+' 的两个数。沿同一列相加，分母也要跟着走。','卡号 · 原有 · 收到 · 合并（和 / '+unit+'）',rows,
      '用递归倍增演示 All-Reduce。第一轮覆盖两卡，下一轮翻倍到四卡。这里追踪一个参数，实际可以成组交换。'),
    '把各卡编号从 0 起算，伙伴编号等于本卡编号异或 '+round+'。本轮发送交换前的部分和，各输入恰好计一次。若按卡等权，通信再准确也不能消除样本数不等带来的偏差。')
}
