import {
  ink, paper, blue, saffron, violet, gray, muted, tile, face, row,
  device, pill, target, pulse, stand, mix, wire, shade
} from '../draw.js'
import {
  samples, partition, mean, aggregate, update, ring
} from '../calculations.js'

const green='#00796c'
const colors=[blue,green,violet,'#ce571d']
const cards=[1,2,4], equal=partition(4), uneven=partition(4,true)
const rows = equal.map(({avg})=>[avg,avg+1,avg+2,avg+3])
const frames=ring(rows)
const sums=frames.at(-1).rows[0]
const blockNames=['A','B','C','D']
const avgs=equal.map(p=>p.avg)
const rounds=['开始','第 1 轮','第 2 轮','第 3 轮']
const sum=n=>samples.slice(0,2*n).reduce((a,b)=>a+b,0)
const weighted=i=>aggregate(uneven,!!i)

function gpu(x,y,z,id,gradient,color=colors[id]) {
  for (let j=-3;j<=3;j++) {
    stand(x+29*j,y,z-14,14,146,34,'#d29543',4)
  }
  tile(x,y,z,231,126,color,'',30,ink,33)
  stand(x,y,z+21,203,101,15,ink,12)
  face('GPU '+id,x,y+25,z+31,23,'#bddaf5',false)
  face(gradient,x,y-18,z+31,42,paper,false)
}
function distribute({i,t,u,from}) {
  const parts=partition(cards[i])
  const xs=row(cards[i],1260/cards[i])
  const old=row(cards[from],1260/cards[from])
  const dots=row(8,153)
  for(const [n,x] of dots.entries()) {
    const j=Math.floor(n*cards[i]/8), value=samples[n]
    const dest=mix(old[Math.floor(n*cards[from]/8)],xs[j],u)
    const col=colors[j]
    pulse([x,385,0],[dest+(x-dest)*.18,286,0],0,col,t*.65+n*.12,6)
    tile(x,436,0,115,87,paper,value.toString(),48,col)
  }
  for(const [j,p] of parts.entries()){
    const x=xs[j]
    pulse([x,155,0],[x*.14,63,35],-11,colors[j],t*.49,6)
    gpu(x,219,0,j,p.avg)
    target(x,230,0,255,190,(i+1)%cards.length)
  }
  pill('全局平均梯度　'+mean(samples),0,41,56,green,40)
}
function micro({i,t}) {
  for(const [j,x] of row(4,230,-210).entries()){
    const col=j<=i?colors[j]:gray
    tile(x,385,0,204,99,col,equal[j].data.join(' + '),39,j<=i?paper:muted)
    target(x,385,0,228,118,j)
    if(j===i) pulse([x,327,0],[-210,210,0],12,col,t*.62)
  }
  gpu(-209,135,0,0,'× '+(i+1),green)
  pulse([-73,131,0],[270,131,0],0,green,t*.64)
  device(473,218,0,359,363,ink,'累加梯度和',sum(i+1),'已读 '+(i+1)*2+' / 8 份')
  pill(i===3?'除以 8 再更新':'参数保持不动',-497,113,0,ink,30)
  target(458,242,0,365,430,(i+1)%4)
}
function copies({i,t},mode) {
  const weightedCase=mode==='weight', sync=mode==='sync', last=mode==='review'
  const parts=weightedCase || (last && i>0) ? uneven:equal
  const xs=row(4,330)
  for(const [j,x] of xs.entries()){
    const p=parts[j], local=p.avg
    let g=local
    if (sync) g=i===0?sums[0]:mean(avgs)
    if (weightedCase || last) g=aggregate(parts,last?i===2:i===1)
    const ok=g===4
    const value = sync && i===0 ? 'Σ '+g : 'g '+g
    const label = mode==='diverge' && !i ? 'w = 10' : 'w = '+update(g)
    const color=mode==='diverge'&&!i?ink:ok?green:'#be481d'
    tile(x,430,0,282,92,paper,p.data.join('   '),40,colors[j])
    pulse([x,374,0],[x,320,0],0,colors[j],t*.64)
    gpu(x,250,0,j,value)
    pulse([x,179,0],[x,116,0],0,color,t*.74)
    tile(x,69,0,286,90,color,label,37,paper)
    target(x,222,0,296,455,(i+1)%(last?3:2))
  }
}

// 环上四块的位置固定。每次先传本轮的增量，再把新值落到收件方的同一列。
const layout=[[-397,387],[397,387],[397,105],[-397,105]]
function transfers(f, gather) {
  const {i,u,from}=f, k=(gather?3:0)+i
  const current=frames[k]
  const moving=i>0 && from===i-1 && u<.83
  const state=moving ? frames[k-1] : current
  const msgs=i===0?[]:current.messages
  for(const [id,[x,y]] of layout.entries()){
    const [x2,y2]=layout[(id+1)%4]
    const a=[x+Math.sign(x2-x)*270,y+Math.sign(y2-y)*84,0]
    const b=[x2-Math.sign(x2-x)*270,y2-Math.sign(y2-y)*84,0]
    const msg=msgs[id], color=msg?colors[msg.k]:gray
    wire(a,b,0,shade(color,.28),9,null,true)
    if(msg) {
      const pos=moving ? u/.83 : .5
      const sx=mix(a[0],b[0],pos), sy=mix(a[1],b[1],pos)
      pill(blockNames[msg.k]+' '+msg.value,sx,sy,38,color,25)
    }
  }
  for(const [id,[x,y]] of layout.entries()){
    tile(x,y,0,512,166,ink)
    face('GPU '+id,x,y+53,23,28,paper,false)
    for(const [j,X] of row(4,120,x).entries()){
      const n=state.rows[id][j], full=n===sums[j]
      const received=!moving && msgs.some(m=>m.dst===id && m.k===j)
      const col=full?colors[j]:received?saffron:paper
      stand(X,y-21,36,109,90,19,col,13)
      face(blockNames[j],X,y+1,47,22,full?paper:colors[j],false)
      face(n,X,y-36,47,39,full?paper:ink,false)
    }
    target(x,y,0,520,182,(i+1)%4)
  }
  pill(gather?'复制':'相加',0,245,0,green,32)
  target(0,244,0,193,125,(i+1)%4)
}
function reductionResult(i) {
  if (!i) return '四张卡各有 A、B、C、D 四块。每一轮只向下一张卡传一块。'
  const msg=frames[i].messages.find(m=>m.k===0)
  return 'A 块到 GPU '+msg.dst+'，'+frames[i-1].rows[msg.dst][0]+' + '+msg.value+' = '+frames[i].rows[msg.dst][0]+(i===3?'。每张卡各有一块完整的和。':'。')
}
export default {
  batch:{
    hint:'八个数字代表八份样本的梯度。换一种切分，看看各卡的平均值。',
    options:['单卡整批','两张卡','四张卡'],track:[0,1,2],
    result:i=>'每张卡算 '+(8/cards[i])+' 份。局部平均为 '+partition(cards[i]).map(p=>p.avg).join('、')+'，全局平均始终是 4。',
    note:'DDP 在每张卡上放一份相同起点的模型，把不同样本分给不同副本。先只看一个参数的梯度。八个样本总和为 32，平均为 4。每卡样本数相等时，局部平均再平均就能复现它。',
    draw:distribute,
  },
  micro:{
    hint:'每次只装两份。点选微批次，累加期间先别更新参数。',
    options:['第 1 批','第 2 批','第 3 批','第 4 批'],
    result:i=>i===3?'四批都算完了。32 ÷ 8 = 4，与一次装下整批相同。':'已累加到 '+sum(i+1)+'。所有批次都要在同一组参数上求梯度。',
    note:'图中累加的是每个微批次的梯度之和，最后按样本总数除一次。如果损失已取均值，就先按批次所占样本比例缩放。梯度累积让一张卡沿时间分批，DDP 让多张卡并行处理。',
    draw:micro,
  },
  diverge:{
    hint:'权重从 10 出发，学习率为 0.5。让各卡直接减去自己的半个梯度。',
    options:['更新前','各自更新'],
    result:i=>i?'四份权重分别变成 '+avgs.map(update).join('、')+'。副本分叉了。':'每个副本的权重都相同，但手里的局部梯度 g 不同。',
    note:'权重更新采用最简单的 SGD。仅切分数据不够，必须在更新之前汇总梯度。下一幕把单个梯度扩展为四个参数，跟着第一块 A 看求和过程。',
    draw:f=>copies(f,'diverge'),
  },
  reduce:{
    hint:'四块梯度沿 GPU 0 → 1 → 2 → 3 → 0 传递。收到同名块就相加。',
    options:rounds,transition:1.12,result:reductionResult,
    detail:'横排的 A、B、C、D 代表四个参数。黄色标出本轮收到的部分和。',
    note:'Reduce-Scatter 每轮从上轮的结果读数，所有卡同时发送。第一轮 A 从 0 到 1，第二轮部分和从 1 到 2，第三轮从 2 到 3。A 的总和是 16，B、C、D 的总和分别为 20、24、28。只有归约完成的彩色块进入下一阶段。',
    draw:f=>transfers(f,false),
  },
  gather:{
    hint:'All-Gather 传的是已求好的和。点下一轮，只复制，不再相加。',
    options:rounds,transition:1.12,
    result:i=>i===3?'四张卡都有 [16, 20, 24, 28]。这六轮合起来就是一次环形 All-Reduce。':'每张卡已拿到 '+(i+1)+' 块完整结果，彩色格子标出这些块。',
    note:'每张卡将刚收到的完整块再传给下一张卡。四张卡各传三轮，每次发出四分之一的梯度。算上前一幕，每卡发送总量为一份完整梯度的 1.5 倍，接收量相同。实际通信库也可能选择其他算法。',
    draw:f=>transfers(f,true),
  },
  update:{
    hint:'只看 A 块。四张卡已经拿到相同的和，还要把它换算成平均梯度。',
    options:['直接用和','先除以 4'],
    result:i=>i?'16 ÷ 4 = 4。四张卡都更新到 10 − 0.5 × 4 = 8。':'直接用 16 会更新到 2，步子是目标的四倍。',
    note:'这里显式拆开求和与取平均，目的是说明数学关系。常规 PyTorch DDP 已负责平均梯度，使用时需要核对框架语义，不能再除一次。此处各卡样本数相同。',
    draw:f=>copies(f,'sync'),
  },
  weight:{
    hint:'改成每卡 4、2、1、1 份样本。局部平均分别为 2、5、6、8。',
    options:['各卡等权','按样本数加权'],
    result:i=>i?'(2×4 + 5×2 + 6 + 8) ÷ 8 = 4。每份样本的权重重新相等。':'(2 + 5 + 6 + 8) ÷ 4 = '+weighted(0)+'。样本少的卡影响过大。',
    detail:'比较最后一排权重 w，正确结果是 8。',
    note:'目标是按样本平均。每卡先求样本梯度和，跨卡求总和后再除以全局有效样本数即可。如果训练目标是按有效词元平均，就要使用相应的有效词元数作为分母。',
    draw:f=>copies(f,'weight'),
  },
  review:{
    hint:'保持八份样本不变。哪两种策略能复现单卡训练后的权重 8？',
    options:['均分等权','不均等权','不均加权'],
    result:i=>i===1?'各卡结果一致，但都偏离单卡基准。再检查平均时的分母。':'复现成功。先把每份样本按相同权重汇总，再统一更新一次。',
    note:'本例让梯度可以逐样本相加，忽略随机性、跨样本统计量和浮点累加顺序差异。检验分布式实现时，既要横向检查各副本一致性，也要纵向对照单卡基准。',
    draw:f=>copies(f,'review'),
  },
}
