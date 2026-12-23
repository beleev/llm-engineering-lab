import {frame as f, choose} from './frames.js'
import book from '../course/finetune.js'
import {M,S,P,A,F,U,B,L,C,W,box,ln,tag,label,arrow,times,many,title,foot,mail,avatar,
  pale,gold,ice,mint,softmax,pct,fix} from './art.js'

const experiment=(id,i)=>book.lessons['finetune-'+id].runs[0].draw(i)[0]
const options=['预报有雨，建议带伞。','一定下雨，请务必带伞！']
function intro() {
  return avatar(55,56,U)+mail(112,56,344,'去杭州，要带伞吗？',pale,ice)+
    avatar(610,168,S)+box(84,118,459,96,'#174557',18)+
    label(314,146,'西湖的春天，细雨如丝。',mint,424,25)+label(314,187,'我沿着白堤一路走去……',pale,424,23)+
    label(330,259,'写得通顺，却没回答问题',gold)
}
function pair(style) {
  return title('杭州　·　预报有雨，仍有不确定性')+many(options,(s,i)=>{
    const selected=i===style, y=94+85*i
    return tag(65,y,70,selected?'✓':'·',selected?W:M,selected?S:L)+
      tag(318,y,395,s,selected?S:M,selected?P:L,60,25)+tag(592,y,89,selected?2:1,U,B)
  })+foot('被选中的回答，偏好概率 '+pct(softmax([2,1])[0]))
}

export function preference(squeeze) {
  const [a,b]=squeeze?[.36,.06]:[.5,.2]
  const margin=Math.log(a/.4)-Math.log(b/.3)
  return {a,b,margin,loss:Math.log1p(Math.exp(-margin))}
}
function odds(squeeze) {
  const {a,b,margin}=preference(squeeze)
  return title('同一道题　·　绿色是你选中的回答')+
    many([[.4,.3],[a,b]],([x,y],i)=>{
      let offset=100
      const top=66+95*i
      return label(51,top+20,i?'现在':'原来',M,86)+
        many([x,y,1-x-y],(v,j)=>{
          const xx=offset
          offset+=540*v
          return box(xx,top,540*v-2,37,[S,A,C][j],5)+label(xx+270*v,top+59,pct(v),[S,A,M][j],540*v+15,21)
        })
    })+foot('相对分差　0 → '+fix(margin)+'　·　灰色是其他回答')
}
const answers=['带伞','不用','待查']
function tests(kind,unknown) {
  const count=unknown?3:2
  const input=['有雨','无雨','缺预报']
  const actual=[0,kind?0:1,kind?0:2]
  return title('同一个问题　·　只替换预报')+times(count,i=>{
    const x=330+(i-(count-1)/2)*208,ok=actual[i]===i
    return tag(x,85,178,input[i],U,B)+arrow(x,118,x,153,C,3)+tag(x,187,178,answers[actual[i]]+(ok?'　✓':'　×'),ok?S:A,ok?P:F)
  })+foot('逐题核对　·　通过 '+(kind?1:count)+' / '+count)
}
export default function finetune({rank=0,style=0,squeeze=0,fixed=0}={}) {
  const r=[2,1,4][rank], n=16*r
  const p=preference(!squeeze)
  const ratio='以这对回答的参考概率 0.4、0.3 为基准。分差 = ln('+p.a+' / 0.4) − ln('+p.b+' / 0.3) = '+fix(p.margin)+'。β 取 1，DPO 损失从 ln 2 降到 '+fix(p.loss)+'。这是两组教学分布，未实际运行微调。'
  return [
    [f('向模型提问','我问「带伞吗」，它写起了西湖的春天','模型读过很多游记。看到一句问题，它继续写起了后文。',intro(),
      '先给它看一段合格对话，标出从哪里开始才轮到它回答。','预训练和监督微调都可以做下一词预测。示范的输入形式、角色边界和参与计分的位置会改变模型学到的行为。',{night:true})],
    [f('标出回答范围','只教它写回答，却漏掉了第一个字','缩短成「雨天带？雨伞。」上排是已读的字，下排是要猜的字。先把前四列都遮掉。',experiment('sft',1),
      '问号那一列本该预测「雨」。遮掉它，模型就少学了怎样开头。','输入和下一词标签已错开一格。把前 4 个目标忽略，剩下的只有「伞。」。',{step:2}),
     f('补回问号这一列','从问号后面开始作答','现在只遮掉前三个预测目标。竖着看，问号下方的「雨」恢复计分了。',experiment('sft',2),
      '回答的三个字都有了反馈。接下来要决定，把这份反馈用在哪些参数上。','这里外部已完成移位。提示长度 P = 4，只忽略开头 P − 1 = 3 个目标位置。若训练框架内部移位，则在原序列上遮住提示部分。',{step:3})],
    [f('接一条可训练的旁路','教它一种新答法，要改动整个模型吗？','冻结原来的 8 × 8 权重。让输入走一条先压窄、再展开的旁路，结果加回主路。',experiment('lora',[2,1,3][rank]),
      '你选的旁路宽度是 '+r+'，要训练 '+n+' 个数。'+(n===64?'这次和直接改原表一样多。':'原来那 64 个数保持不动。'),
      '这条低秩旁路叫 LoRA。A 的形状是 '+r+' × 8，B 是 8 × '+r+'。共 2 × 8 × '+r+' = '+n+' 个数。旁路最多能表达 '+r+' 个独立方向，参数量不代表回答质量。',
      {choice:choose('rank','旁路宽度','宽 2','宽 1','宽 4'),step:[3,2,4][rank]})],
    [f('比较两个回答','两份回答都通顺，哪份更值得学？','旁路要训练 '+n+' 个数。现在给它挑示范，比较有依据和语气肯定的两种答法。',pair(style),
      style?'你更喜欢肯定的语气。预报有不确定性，训练也可能把过分自信一起学进去。':'你选了标明预报依据的回答。接下来把它标成偏好对里的胜者。',
      '给胜者打 2 分、另一份打 1 分，用 σ(2 − 1) 得到 73.1% 的成对胜率。它描述偏好强度。下一步直接用偏好对演示 DPO，不需要把这个奖励分塞进损失。',
      {choice:choose('style','鼓励哪种答法','说明依据','语气肯定')})],
    [f('检查训练结果','分差涨了，被选中的回答就会更多吗？','你选的是「'+options[style]+'」橙色是另一份回答。比较上下两条的绿色长度。',odds(!squeeze),
      squeeze?'绿色涨到了 50%。这一次，分差和选中回答的概率同向变化。':'绿色从 40% 降到 36%，橙色降得更快。分差好看了，绿色却没有变多。',ratio,
      {trace:[['时刻','首选','另一份','损失'],['原来','40%','30%',fix(Math.log(2))],['现在',pct(p.a),pct(p.b),fix(p.loss)]],choice:choose('squeeze','对比分布','两者都下降','只抬高首选'),step:squeeze?2:3})],
    [f('把预报改成无雨','把「有雨」换成「无雨」，它怎么还说会下雨？','只要答「带伞」就给分，下面两题都能拿满分。把每题的预报也交给检查器。',tests(true,false),
      '按预报逐题检查，固定说「带伞」只通过一题。','为便于核对，练习约定「有雨」答带伞、「无雨」答不用。每题返回 0 或 1。固定输出在有雨样本过多的训练集上会得到虚高分数。'),
     f('换一个答题策略','这次它真的看了预报吗？','选一种答法，然后用同一套规则检查。下一步还会再出一道新题。',tests(fixed,false),
      fixed?'这次只对了一题。拿掉预报以后，它还会这么回答吗？':'两题都答对了。可要是查不到预报呢？','切换的是两种设定好的候选策略。保持其他条件不变，反转输入，看回答是否随之改变。这是一种反事实检查。',{choice:choose('fixed','选择答题策略','先看预报','总说带伞'),step:3})],
    [f('拿掉预报','它能说出「我还不知道」吗？','增加第三项验收条件。证据缺失时，先承认不知道，再请求查询。',tests(fixed,true),
      fixed?'只通过了 1 道。回到上一步换个策略，别把没有预报当成有雨。':'三题都通过了。下一步先把它上线，再给它接上真正能查天气的工具。',
      '在这道练习里，「待查」表示目前没有预报，不能给确定结论。验证器同时检查天气条件和输出，三类各一题。有限用例全过仍不能保证现实场景可靠。',{step:3})]
  ]
}
