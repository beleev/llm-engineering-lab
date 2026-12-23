import {frame as f,choose} from './frames.js'
import book from '../course/train.js'
import { N,M,S,P,A,F,U,L,C,W,V, box,ln,tag,label,times,many,wire,title,foot,
  rows,colors,tints,mint,pale,gold,ice,sky,pct,sum } from './art.js'

// 复用技术章里的排程和校验例子，点开实验时仍停在同一个条件。
const diagram=(id,i)=>book.lessons['train-'+id].runs[0].draw(i)[0]
function copies() {
  return times(8,j=>{
    const x=54+43*j,y=30+7*j
    return box(x,y,165,166,ice,11,sky,2)+box(x+14,y+16,15,26,sky,4)+
      times(4,k=>ln(x+17,y+69+k*23,x+139,y+69+k*23,pale,4))
  })+label(442,108,'西湖游记',pale,115,24)+tag(592,154,99,'× 8',gold,ice,64,32)+
    label(330,265,'八个网址　·　同一段文字',mint)
}
function packing(done) {
  const lines=done?['AAAAAADD','BBBBBCCC']:['AAAAAA','BBBBB','CCC','DD']
  return title('每行 8 格　·　不同颜色代表不同文章')+
    many(lines,(word,i)=>{
      const y=done?98+i*86:73+i*44
      return label(71,y,'第 '+(i+1)+' 行',M,104,22)+
        times(8,j=>{
          const k='ABCD'.indexOf(word[j])
          return box(131+j*62,y-18,57,36,k<0?L:colors[k],6)
        })+(done?ln(129+(6-i)*62,y-28,129+(6-i)*62,y+28,N,3):'')
    })+foot('16 个有效位置 ÷ '+8*lines.length+' 个计算位置 = '+pct(2/lines.length))
}
const states=[14,14,84]
function memory(n) {
  const sizes=states.map((size,j)=>j>=3-n?size/4:size)
  const total=sum(sizes)
  return many(['权重','梯度','主权重与动量'],(name,i)=>tag(106+222*i,31,205,name+' '+sizes[i],colors[i],tints[i],45,21))+
    times(4,i=>{
      let x=103
      const y=73+i*42
      return label(47,y+15,'卡 '+(i+1),M,80,20)+box(x,y,405,30,L,6)+
        many(sizes,(v,j)=>{
          const width=v*3.6
          x+=width
          return box(x-width,y,width,30,colors[j],4)
        })+label(580,y+14,total+' GB',total>40?A:S,133,23)
    })+ln(247,62,247,236,N,2.5,'4 5')+foot('虚线是每卡 40 GB 的容量　·　'+(total>40?'超出 '+(total-40):'还剩 '+(40-total))+' GB')
}
const counts=[2,6,2,6],grads=[1,3,1,3]
export const combine=weighted=>weighted ? sum(grads.map((v,i)=>v*counts[i]))/sum(counts) : sum(grads)/4
function reduction(weighted) {
  return title('四张卡处理的有效位置不一样多')+
    many(counts,(count,i)=>{
      const y=68+i*48
      return label(54,y,'卡 '+(i+1),M,88,20)+times(count,j=>tag(118+44*j,y,38,grads[i],colors[i],tints[i],36,21))+
        wire(389,y,501,144,colors[i],weighted?count*1.6:5)
    })+tag(568,143,121,combine(weighted),W,weighted?S:A,64,32)+
    foot(weighted?'每个有效位置算一票':'每张卡只报自己的均值，四张卡各算一票')
}
export function restore(every) {
  const saved=Math.floor(11/every)*every
  return {saved,lost:11-saved,cost:saved/every+11-saved}
}
function recovery(every) {
  const {saved,lost,cost}=restore(every)
  return title('卡 3 掉线　·　第 11 步刚结束')+
    times(11,i=>{
      const x=45+i*57,checkpoint=(i+1)%every===0
      return tag(x,104,50,i+1,i<saved?S:A,i<saved?P:F,54,23)+
        (checkpoint?ln(x,135,x,158,U,3)+tag(x,181,49,'存',W,U,40,20):'')
    })+foot('存了 '+saved/every+' 次　＋　重做 '+lost+' 步　＝　额外 '+cost+' 格时间')
}
function check(leak) {
  const n=leak?8:0
  return title('原来 10 道新题里答对 6 道')+
    times(10,i=>{
      const x=65+i*59
      return tag(x,96,50,i<6?'✓':'×',i<6?S:A,i<6?P:F)+
        tag(x,172,50,i<n?'✓':'·',i<n?V:C,i<n?tints[2]:L)
    })+foot('加进 '+n+' 道做过的原题　·　表面正确率 '+pct((6+n)/(10+n)))
}

export default function train({vote=0,order=0,save=0,leak=0}={}) {
  const every=[4,2,6][save],{saved,lost,cost}=restore(every)
  const value=combine(!vote)
  const merge='按每个有效位置等权，四张卡的和为 2 + 18 + 2 + 18 = 40，除以 16 得 2.5。按卡平均是 (1 + 3 + 1 + 3) ÷ 4 = 2。默认按卡平均时，可先按各卡有效位置数调整本地损失。'
  const restored='用第 '+saved+' 步的存档，补算 '+lost+' 步。'
  return [
    [f('收集杭州游记','一张显卡装不下，四张怎么一起训？','先清点训练材料。光是这篇西湖游记，就从不同网站收了八遍。',copies(),
      '如果全部保留，模型会把同一段话练八遍。我们先去重。','对规范化后完全一致的文本只留一份。近似转载可以先按片段相似度筛出候选，再核对，避免误删不同的行程。',{night:true})],
    [f('只留一份游记','加上另外三篇，为什么有一半是空的？','四篇长度分别是 6、5、3、2。每篇单独占一行，灰格也要参与这一批的计算。',packing(false),
      '四篇合起来只有 16 格，却占了 32 格的位置。','这是按固定长度补齐、没有跳过填充计算的例子。有效率为 (6+5+3+2) ÷ 32 = 50%。'),
     f('让短文补空位','把长短游记拼成两行','6 格配 2 格，5 格配 3 格。深色竖线把两篇文章隔开。',packing(true),
      '16 格全部用上了。行内相邻的两篇文章仍然不能互相提示。','这里保持文档独立。用分块因果遮罩隔开注意力，忽略跨边界的预测目标，按需重置位置。接下来用 16 个有效位置演示资源分配。',{step:3})],
    [f('装进一张显卡','14 GB 的模型，开训怎么要 112 GB？','就算数据收拾好了，40 GB 的卡也装不下整套训练状态。紫色这笔开销最大。',diagram('memory',0),
      '训练还要存梯度、精度更高的主权重，以及 Adam 用来记住更新方向和大小的两份记录。','70 亿参数，每个参数用 2 字节半精度权重、2 字节梯度、4 字节主权重、两份各 4 字节的 Adam 状态。合计 16 字节，按十进制是 112 GB。')],
    [f('先拆最大的那份','每张卡只管四分之一的更新记录','蓝色权重和绿色梯度暂时都保留完整副本，只分紫色部分。',memory(1),
      '84 GB 分成四份，每卡放 21 GB。加回其他两份，每卡还有 49 GB，依然装不下。','这种做法对应 ZeRO-1。进一步分梯度时，每卡常驻 14 + 3.5 + 21 = 38.5 GB。运行还需要额外空间。',{step:2}),
     f('再分梯度和权重','四张卡，合存一套训练状态','连蓝色和绿色也各自分成四份。看每张卡的色条有没有跨过虚线。',memory(3),
      '每卡常驻 28 GB，留下 12 GB 给临时数据。真正计算某一层时，还得把这一层拼回来。','这对应 ZeRO-3。112 ÷ 4 = 28 GB，只算常驻训练状态。还须检查暂时聚合的层、通信缓冲和前向中间结果占用的峰值。',{step:4})],
    [f('分发同一批数据','四张卡各读一批，更新时听谁的？','四张卡分别读 2、6、2、6 个位置。每格里的数是对同一个参数的修改建议。',reduction(!vote),
      '合并得到 '+value+'。下一步把四张卡还原成一批，看看能不能对上。',merge,{trace:[['显卡','有效位置','局部均值','合并权重'],...counts.map((n,i)=>['卡 '+(i+1),n,grads[i],vote?'1/4':n+'/16'])],choice:choose('vote','各算一票的单位','按有效位置','按显卡')}),
     f('用整批复算','合并后，和单卡结果一致吗？','现在不分卡，把 16 份建议全部加起来，再除以 16。',rows('同一批样本，同一个参数',[['四卡合并',[value],()=>vote?3:1],['整批计算',[combine(true)],()=>1]],vote?'差了 0.5　·　改用总和除以总数':'两边都是 2.5'),
      vote?'直接平均让小批次的影响过大。把各卡总和相加后除以 16 就能修正。':'合并正确。各卡用一致的全局梯度更新自己负责的那部分参数。',merge,{step:3})],
    [f('沿时间看两段计算','把模型分成前后两段，为什么还有卡在等？','换个分工试验。只看相邻两段，蓝格做前向，绿格做反向，点是空等。',diagram('pipeline-schedules',1-order),
      order?'先积攒四份结果，之后才按相反顺序释放。':'前后向穿插，第一段最多只留两份结果。两段依然各有两格空等。','这里单独比较流水线并行。每段 10 个时间槽，8 个工作、2 个空等。前后向交替（1F1B）让在途激活峰值从 4 降到 2，气泡率仍是 20%。',
      {choice:choose('order','计算顺序','前后穿插','先做完前向'),step:2-order})],
    [f('跑到第 11 步','训练到半夜，第三张卡掉线了','最后一次存好的状态还在。改变存档间隔，看看有多少橙格要重做。',recovery(every),
      restored+'每次存档也占一格时间。','假设每次都成功把所有分片写入同一份完整快照。恢复模型、优化器、调度器、随机状态和数据位置。额外时间 = 存档次数 + 未保存步数。这里固定了故障时刻。',
      {choice:choose('save','多久存一次','每 4 步','每 2 步','每 6 步'),step:[2,1,3][save]})],
    [f('从存档恢复','换一批没见过的行程，它学会了多少？',restored+'额外花了 '+cost+' 格时间。训练结束后，先用新题验收。',check(leak),
      leak?'分数提高了，可它在新题上仍只答对六道。开头清理过的转载也可能污染评测。':'新题正确率是 60%。它学会续写了一些行程，可它知道怎样直接回答旅客吗？','示意评测固定 10 道新题的结果。加入 8 道见过且全答对的题后，14 ÷ 18 ≈ 77.8%。评测前要检查训练与测试之间的重叠。',{choice:choose('leak','评测资料','只看新题','混入原题')})]
  ]
}
