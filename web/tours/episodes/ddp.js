import {
  ink, paper, blue, saffron, violet, gray, muted, tile, face, row,
  device, pill, target, pulse, stand, mix, wire, shade, front, box, line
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
  face((id+1)+' 号卡',x,y+25,z+31,23,'#bddaf5',false)
  face(gradient,x,y-18,z+31,String(gradient).length>5?32:40,paper,false)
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
  pill('8 份建议的平均值　'+mean(samples),0,41,56,green,40)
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
  device(473,218,0,359,363,ink,'目前总和',sum(i+1),'已读 '+(i+1)*2+' / 8 份')
  pill(i===3?'最后除以 8':'先别改配方',-497,113,0,ink,30)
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
    const value = sync && i===0 ? '总和 '+g : '建议 '+g
    const label = mode==='diverge' && !i ? '起点 10' : '改成 '+update(g)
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
    face((id+1)+' 号卡',x,y+53,23,28,paper,false)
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
// 初看只跟一组数。实际四组数据同时传递，可原地展开同一轮的完整状态。
function follow({i,from,u},gather) {
  const k = (gather?3:0)+i
  const msg = i ? frames[k].messages.find(m=>m.k===0) : null
  const moving = msg && from !== i && u < .84
  const rows = frames[moving?k-1:k].rows
  const spots = [[-367,386],[367,386],[367,106],[-367,106]]
  for (const [id,[x,y]] of spots.entries()) {
    const [nextX,nextY] = spots[(id+1)%4]
    const dx=Math.sign(nextX-x), dy=Math.sign(nextY-y)
    const a=[x+dx*193,y+dy*82,0], b=[nextX-dx*193,nextY-dy*82,0]
    const lit = msg?.src===id
    const color=gather?green:blue
    wire(a,b,0,lit?color:gray,lit?14:7)
    if (lit) {
      const t=moving?u/.84:.5
      const value=msg.value
      pill((gather?'送':'传')+' '+value,mix(a[0],b[0],t),mix(a[1],b[1],t),35,color,36)
    }
    const full=rows[id][0]===sums[0]
    const active=msg?.dst===id && !moving
    const col = full ? green : active ? blue : paper
    const fg = col===paper ? ink : paper
    tile(x,y,0,357,152,col)
    face((id+1)+' 号卡',x-77,y,24,43,fg)
    face(rows[id][0],x+77,y,24,74,fg)
    target(x,y,0,380,174,(i+1)%4)
  }
  const label = !msg ? (gather?'传给大家':'从 1 号卡开始') : gather ? '复制 '+msg.value :
    msg.value+' + '+frames[k-1].rows[msg.dst][0]+' = '+frames[k].rows[msg.dst][0]
  pill(label,0,240,10,gather?green:ink,43)
}
function transferResult(i,gather) {
  if (!i) return gather?'4 号卡已经有了总和 16，另外三张卡还没拿到。':'四张卡手里是 1、3、5、7。先把 1 号卡的数传给 2 号卡。'
  const k=(gather?3:0)+i
  const msg=frames[k].messages.find(m=>m.k===0)
  const sent=(msg.src+1)+' 号卡把 '+msg.value+' 传给 '+(msg.dst+1)+' 号卡。'
  if (gather) return sent+(i===3?'现在四张卡都有 16 了。':'收到后直接记下 16。')
  return sent+(i===3?'四个数加完了，总和是 16。':'加上原来的 '+frames[k-1].rows[msg.dst][0]+'，得到 '+frames[k].rows[msg.dst][0]+'。')
}

// 每个方糖代表建议多加的一份糖。比较分开改和先商量再一起改。
function recipe({ i, from, u }) {
  const suggestions=[1,3], common=mean(suggestions)
  const count = (step, j) => step === 0 ? 0 : step === 1 ? suggestions[j] : common
  for(const [j,x] of [-421,421].entries()){
    const color=colors[j]
    const portion=count(i,j)
    const old=count(from,j)
    const visible=mix(old,portion,u)
    tile(x,440,0,443,100,paper,(j?'乙店':'甲店')+' 想加 '+suggestions[j]+' 块',45,ink)
    front(x,230,0,()=>{
      // 杯中横线和方糖数对应，颜色越深表示多放了糖。
      box(-126,-121,252,246,46,paper)
      box(-106,-96,212,201,32,'#cfecfb')
      const fill=94+visible*29
      box(-106,105-fill,212,fill,27,shade('#c77525',.52-visible*.13))
      for (let k=0;k<3;k++) line(-101,11-29*k,-72,11-29*k,paper,6)
      box(-143,-136,286,35,16,'#f6fbff')
      line(-85,-108,-85,-54,'#ffffff99',11)
    },true)
    for(let k=0;k<3;k++){
      const a = Math.max(0,Math.min(1,visible-k))
      if (a) tile(x+41,171+k*55+(1-a)*124,34,52*a,49*a,paper,'',0,ink,28)
    }
    pill(portion?'加 '+portion+' 块':'原配方',x,34,18,i===2?green:color,45)
    target(x,252,0,470,481,(i+1)%3)
  }
  if(i===2) {
    pulse([0,220,0],[-262,220,0],0,green,u*.93,9)
    pulse([0,220,0],[262,220,0],0,green,u*.93,9)
  }
  pill(['各提建议','甜度不同','一起加 2 块'][i],0,225,13,i===1?'#b5451c':ink,42)
}


export default {
  recipe:{
    hint:i=>[
      '两家店用同一份奶茶配方。各问一位顾客，得到两条加糖建议。',
      '看杯里的白色方糖。两店各听各的，糖就放得不一样多。',
      '一共建议多加 4 块。两家店平分后，杯子里的方糖一样多了。'
    ][i],
    options:['听建议','各自改','商量后改'],
    result:i=>[
      '甲店想多加 1 块糖，乙店想多加 3 块。各自改会怎样？',
      '左边加 1 块，右边加 3 块。同款奶茶做出了两种甜度。',
      '两条建议取平均，每店都加 2 块。两家店又用上同一份配方。'
    ][i],
    detail:'一杯代表一家店。杯里白色的小方块是新加的糖。',
    note:'把配方想成模型，每家店都拿着一份相同的副本。各看一部分样本，再按共同的调整意见更新，这种分工叫数据并行。后面会看到，让所有副本都拿到汇总结果的通信操作叫 All-Reduce。这里两家店的顾客人数相同。',
    transition:1.9,
    draw:recipe,
  },
  batch:{
    hint:'换成 AI 训练。每张显卡像一家店，负责算出自己那组建议的平均值。',
    options:['一张卡','两张卡','四张卡'],
    result:i=>'每张卡看 '+(8/cards[i])+' 份，算出 '+partition(cards[i]).map(p=>p.avg).join('、')+'。'+(i?'再取平均，仍然是 4。':'总和 32 除以 8，得到 4。'),
    note:'每个数字表示一份样本给出的调整信号，术语叫梯度。用多张卡分头处理数据、再同步更新的做法叫分布式数据并行（DDP）。DDP 在每张卡上放一份相同起点的模型，把不同样本分给不同副本。先只看一个参数的梯度。八个样本总和为 32，平均为 4。每卡样本数相等时，局部平均再平均就能复现它。',
    draw:distribute,
  },
  micro:{
    hint:'每次拿两份，先把数字加起来，等 8 份都看完再除。',
    options:['第 1 批','第 2 批','第 3 批','第 4 批'],
    result:i=>i===3?'四批都算完了。32 ÷ 8 = 4，与一次装下整批相同。':'上次共 '+sum(i)+'，这次加上 '+equal[i].data.join(' 和 ')+'，总共是 '+sum(i+1)+'。',
    note:'图中累加的是每个微批次的梯度之和，最后按样本总数除一次。如果损失已取均值，就先按批次所占样本比例缩放。梯度累积让一张卡沿时间分批，DDP 让多张卡并行处理。',
    draw:micro,
  },
  diverge:{
    hint:'四份配方起点都是 10。这里规定，每张卡减去自己建议值的一半。',
    options:['更新前','各自更新'],
    result:i=>i?'四份配方变成 '+avgs.map(update).join('、')+'。得先商量，再一起改。':'从上往下看，每两份建议取平均。底下是还没动过的配方。',
    note:'权重更新采用最简单的 SGD。仅切分数据不够，必须在更新之前汇总梯度。下一幕把单个梯度扩展为四个参数，跟着第一块 A 看求和过程。',
    draw:f=>copies(f,'diverge'),
  },
  reduce:{
    hint:i=>i?'沿蓝色箭头传一次。收到数字的卡把两个数加在一起。':'先跟一组数走。点下一步，把左上角的 1 传给右边。',
    options:rounds,transition:2.1,result:i=>transferResult(i,false),
    detail:'大字是这张卡现在的数，中间是这一步的算式。',
    note:'大图只追踪 A 这一组数。展开四组能看到 A、B、C、D 同时沿环传递，每一轮同名的数相加。三轮后，每张卡各拿到一组的总和，分别是 16、20、24、28。这段过程叫 Reduce-Scatter。',
    draw:f=>follow(f,false), drawAll:f=>transfers(f,false),
  },
  gather:{
    hint:'总和已经算好了。顺着绿色箭头，把 16 原样交给下一张卡。',
    options:rounds,transition:2.1,result:i=>transferResult(i,true),
    detail:'绿色卡片表示已经拿到最后的结果。',
    note:'只把已完成的和传给下一张卡，叫 All-Gather。展开四组后能看到，三轮过后每张卡都有 16、20、24、28。这一幕和上一幕合在一起，就是环形 All-Reduce。',
    draw:f=>follow(f,true), drawAll:f=>transfers(f,true),
  },
  update:{
    hint:'先试着按总和 16 来改，再试试取平均。每次都从 10 减去建议值的一半。',
    options:['直接用和','先除以 4'],
    result:i=>i?'16 除以 4 得到 4。每张卡都从 10 减去 2，变成 8。':'直接用 16，配方会从 10 减到 2。改得太多了。',
    note:'这里显式拆开求和与取平均，目的是说明数学关系。常规 PyTorch DDP 已负责平均梯度，使用时需要核对框架语义，不能再除一次。此处各卡样本数相同。',
    draw:f=>copies(f,'sync'),
  },
  weight:{
    hint:'左边的卡看了 4 份，最右边只看了 1 份。它们的意见应该一样重吗？',
    options:['每卡一票','每份一票'],
    result:i=>i?'让每份建议都算一票。8 份合计 32，平均值回到了 4。':'把四张卡的意见直接平均，得到 '+weighted(0)+'。最右边那一份影响太大了。',
    detail:'每张卡先算本地平均值，分别得到 2、5、6、8。',
    note:'目标是按样本平均。每卡先求样本梯度和，跨卡求总和后再除以全局有效样本数即可。如果训练目标是按有效词元平均，就要使用相应的有效词元数作为分母。',
    draw:f=>copies(f,'weight'),
  },
  review:{
    hint:'同样 8 份建议，只用一张卡会把 10 改成 8。哪种分法也能做到？',
    options:['均分任务','每卡一票','每份一票'],
    result:i=>i===1?'任务分得不均。四张卡结果一样，却都没得到 8。':'得到了 8。先让每份建议一样重要，再一起改配方。',
    note:'本例让梯度可以逐样本相加，忽略随机性、跨样本统计量和浮点累加顺序差异。检验分布式实现时，既要横向检查各副本一致性，也要纵向对照单卡基准。',
    draw:f=>copies(f,'review'),
  },
}

// 每台电脑处理同样多的例子，只展示一次更新里的一个数。
const suggestions = [1,3]
const agreed = mean(suggestions)
const initial = 10
export const example = {
  results: ['两边各练一半，都要改模型里的同一个数。','加 1 和加 3，平均下来两边都加 '+agreed+'。'],
  actions: ['让两边取平均', '再看各自的建议'],
  art: `<div class="pair">
    ${suggestions.map(value=>`<div class="computer">
      <div class="screen">
        <span class="before">建议加 ${value}</span><span class="after">都加 ${agreed}</span>
        <strong><span class="before">${initial} → ${initial+value}</span><span class="after">${initial} → ${initial+agreed}</span></strong>
      </div>
    </div>`).join('')}
    <div class="agreement">
      <svg viewBox="0 0 100 44" class="before"><path d="M32 14h36m-36 16h36M60 5 40 39"/></svg>
      <svg viewBox="0 0 100 44" class="after"><path d="M32 17h36m-36 11h36"/></svg>
    </div>
  </div>`,
}
