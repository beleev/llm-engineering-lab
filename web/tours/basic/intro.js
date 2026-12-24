import { first,fmt,percent,maxIndex } from './figures.js'
import { vocab } from './model.js'
import { note } from '../story/frames.js'
import { notes } from './notes.js'

const {f}=first
const share=f.attn[3][1], contribution=share*f.v[1][0]
const probs=f.probs[3], best=maxIndex(probs)
const kept=f.active[3].filter(v=>v>0).length

// 每次只解释整层图中的一段。滑杆自由拖动和底部前进都使用这些分界。
const tour=[
  {
    start:0,value:0,label:'输入',
    question:'给它 hell，它会接上 o 吗？',
    look:'左边四块是 h、e、l、l。先看最前面的橙色块，它是第 4 个字母 l。',
    flow:['已经读到 hell','预测下一格','正确答案 o'],
    result:'最后一格负责猜下一个字母。沿着这条路，看看它从前三格读到了什么。',
    note:notes.alphabet,
  },
  {
    start:120,value:230,label:'拆成三路',
    question:'一个 l 怎么走出了三条路？',
    look:'看左侧的分叉。蓝线发出问题，紫线给别人辨认，绿线提供别人可以取走的内容。',
    flow:['同一行输入','分别乘三张表','Q、K、V 三份结果'],
    result:'每个字母都要提问，也要能被找到，还要有内容可传。三条路各做一件事。',
    note:note('为什么分成三份','假设最后的 l 想读取 e。先算它们是否匹配，再决定带走 e 的多少内容。',
      '沿三种颜色读图',[['蓝色 Q','我想找什么'],['紫色 K','我能否对上'],['绿色 V','我能提供什么']],
      '同一行输入分别乘三张不同的权重表。后面会抽出其中一列，算出一个具体的数。'),
  },
  {
    start:290,value:475,label:'比较四格',
    question:'最后一个 l 最关注谁？',
    look:'看中间最前面的一排。四根柱从左到右对应 h、e、l、l，越高表示分到的份额越大。',
    flow:['最后的 l 发问','和四个位置比','e 分到 '+percent(share)],
    result:'e 的柱子最高，分到 '+percent(share)+'。这个比例说明读多少，内容还在绿色那条路上。',
    note:note('把一个问题问四遍','用最后一个 l 发出的查询，逐一比较四个位置的键。匹配分越高，分到的比例越大。',
      '最后一个 l 怎样分配注意力',[...['h₁','e₂','l₃','l₄'].map((id,i)=>[id,percent(f.attn[3][i])]),['合计','100%']],
      '四个比例加起来恰好是 100%。显示时四舍五入，所以末位可能差一点。下一步只追踪 e 的这一份。'),
  },
  {
    start:550,value:665,label:'取回内容',
    question:'拿到份额以后，究竟带回了什么？',
    look:'看从下层汇到橙色节点的四条线。沿绿色的 e 追踪一个数，先乘份额，再与另外三份相加。',
    flow:['e 的第一项 '+fmt(f.v[1][0]),'乘 '+percent(share),'带回 '+fmt(contribution)],
    result:'e 的第一项是负数。虽然它占比最大，这一项却把总和往下拉。',
    note:note('分量也有正负','同一位置的三个数都乘同一个份额。以第一个数为例，四格带回的结果有正有负。',
      '四份贡献的第一项',[...['h₁','e₂','l₃','l₄'].map((id,i)=>[id,fmt(f.attn[3][i]*f.v[i][0])]),['合计',fmt(f.ctx[3][0])]],
      '四项相加得到 '+fmt(f.ctx[3][0])+'。其他两列用相同的份额，分别算一次。'),
  },
  {
    start:740,value:865,label:'加工这一行',
    question:'有了上下文，原来的 l 还在吗？',
    look:'橙色弧线把原输入直接送到汇合处。右边的小圆点再加工相加后的这一行。',
    flow:['原值 '+fmt(f.x[3][0]),'加上 '+fmt(f.projected[3][0]),'得到 '+fmt(f.h[3][0])],
    result:'保留原输入，再加一份修正。右边 6 个单元里，有 '+kept+' 个传出正数。',
    note:note('为什么要留一条直达的路','读来的内容经过一次变换，变回和输入一样宽的三个数，刚好可以逐项相加。',
      '看第一个数',[['原输入',fmt(f.x[3][0])],['读完后补入',fmt(f.projected[3][0])],['相加后',fmt(f.h[3][0])]],
      '这种相加叫残差连接。跟着右侧的连线看，下一次加工已经不需要再读其他字母。'),
  },
  {
    start:930,value:1000,label:'猜字母',
    question:'第一次预测，猜对了吗？',
    look:'看最右端。模型把最后一行变成六个候选字母的分数，再换成概率。最高的那个胜出。',
    flow:['输入 hell','选中 '+vocab[best]+'  '+percent(probs[best]),'应该选 o  '+percent(probs[3])],
    result:'模型猜成了 hell'+vocab[best]+'。要让它学会 hello，先得知道哪些位置猜错了。',
    note:note('模型还没有练过','这里使用训练前的初始参数。最高概率对应的字母，可能和原文不同。',
      '最后一格的候选',[['首选 '+vocab[best],percent(probs[best])],['正确答案 o',percent(probs[3])]],
      '接下来把 hello 拆成四道题，走一遍刚才每条路上的计算，再看训练能改变什么。'),
  },
]

const stops=tour.map(({value,label})=>({value,label}))
export function intro(pass) {
  const index=tour.findLastIndex(p=>pass>=p.start)
  const item=tour[index]
  return {...item,index,dial:{key:'pass',label:'追踪 l₄',value:pass,text:item.label,index,stops}}
}
