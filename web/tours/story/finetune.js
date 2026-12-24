import {choose, note} from './frames.js'
import { lesson as f,diagram } from './teaching.js'
import { feedback,adapterView,preferenceView } from './alignment.js'
import {dpoPair} from '../calculations.js'
import {pct,fix} from '../course/ink.js'
import {ink,gray,blue,sea,amber,violet,white,ceramic,glass,part,tap,
  key,deck,robot,weather,parasol,cable,slab,box,dot,ln,label,times,many,caption} from './art.js'

const options=['预报有雨，建议带伞。','一定下雨，请务必带伞！']
function board(x,y,w,h) {
  return part('board',slab(x,y,w,h,'#c98249',13,8)+box(x+9,y+9,w-18,h-18,'#115052',7,'#f6bf78',2)+
    ln(x+25,y+h-6,x+68,y+h-6,white,5)+ln(x+84,y+h-6,x+102,y+h-6,'#ffcf76',5))
}
function intro() {
  return deck(amber)+board(37,16,451,202)+
    label(258,60,'去杭州，要带伞吗？',white,403,26)+ln(72,90,448,90,'#ffffff80',2,'5 5')+
    label(260,126,'西湖的春天，细雨如丝。','#ffda8b',403,25)+
    label(260,168,'我沿着白堤一路走去……',white,404,22)+
    robot(560,156,.86,true)+label(561,44,'答偏了',amber,134,22)
}
function grading(fixed) {
  return board(12,15,636,211)+
    many(['雨天带？雨伞','天带？雨伞。'],(s,j)=>{
      const y=72+j*94
      return label(83,y,j?'要猜':'已读',white,91,22)+many([...s],(ch,i)=>{
        const x=179+i*77,hit=j&&i>=(fixed?3:4)
        return (j?label(x,120,hit?'✓':'×',hit?'#82ffd6':'#ffbd82',40,24):'')+
          key(x,y,ch,60,50,hit?sea:ceramic,hit?white:j?gray:ink,25)
      })
    })+part('mask',ln(fixed?372:449,44,fixed?372:449,201,'#ffc566',4,'6 6'))+
    caption(fixed?'「雨」「伞」「。」都收到了反馈':'问号下的「雨」没有计分，开头没有反馈',fixed?sea:amber)
}
function adapter(rank) {
  const c=violet
  return label(330,22,'冻结原表　·　8 × 8',ink,352,21)+
    cable(94,122,224,72,gray,4,false)+cable(435,72,555,121,gray,4,false)+
    part('board',slab(232,44,195,55,glass,10)+times(8,i=>times(8,j=>box(246+i*21,52+j*5,17,4,'#a3c3ec',1))))+
    cable(94,148,188,186,c)+cable(472,186,555,150,c)+
    key(50,135,'输入',72,52,blue,white,21)+key(603,135,'相加',77,54,sea,white,21)+
    tap(rank===2?2:rank===4?1:0,
      many(['A','B'],(ch,i)=>{
        const x=233+194*i
        return label(x,129,ch+(i?' 展开':' 压缩'),ink,143,19)+
          slab(x-37,148,74,76,ceramic,11)+
          times(8,j=>times(rank,k=>box(x-30+(i?k*60/rank:j*7.6),156+(i?j*7.6:k*60/rank),
            i?60/rank-2:6,i?6:60/rank-2,c,1)))
      })+
      times(rank,i=>part('lane'+i,cable(276,186+(i-(rank-1)/2)*16,383,186+(i-(rank-1)/2)*16,c,6))))+
    caption('只训练紫色旁路　·　8 × '+rank+' + '+rank+' × 8 = '+rank*16+' 个参数',c)
}
function pair(style) {
  return deck(amber)+weather(105,103,1.1)+label(112,191,'预报有雨',blue,170,21)+
    label(399,28,'选一个你想鼓励的回答',ink,436,21)+many(options,(s,i)=>{
      const selected=i===style,y=90+87*i
      return tap(i,part('answer'+i,key(390,y,s,355,62,selected?sea:ceramic,selected?white:ink,23))+
        key(606,y,selected?'✓':'·',56,49,selected?sea:ceramic,selected?white:gray))
    })
}
export function preference(mode) {
  const [a,b]=[[.36,.06],[.5,.2],[.20,.15]][mode]
  return dpoPair(a,b,.4,.3)
}
function odds({a,b,margin,loss},style) {
  return part('answer'+style,key(330,35,options[style],336,50,sea,white,22))+
    many([[.4,.3],[a,b]],([x,y],i)=>{
      let offset=107
      const top=83+84*i
      return label(55,top+16,i?'现在':'原来',gray,86,21)+
        many([x,y,1-x-y],(v,j)=>{
          const left=offset
          offset+=529*v
          return part('ratio'+i+j,slab(left,top,529*v-2,31,[sea,amber,'#93a6c1'][j],5,4),true)+
            label(left+264.5*v,top+56,pct(v),[sea,amber,gray][j],529*v+10,20)
        })
    })+caption('对数分差　'+fix(margin)+'　·　损失　0.693 → '+fix(loss))
}
const answers=['带伞','不用','待查']
function tests(kind,unknown) {
  const count=unknown?3:2
  const input=['有雨','无雨','缺预报'],actual=[0,kind?0:1,kind?0:2]
  return deck(amber)+times(count,i=>{
    const x=330+(i-(count-1)/2)*208,ok=actual[i]===i,c=ok?sea:amber
    return part('quiz'+i,slab(x-90,10,180,208,ceramic,19)+
      label(x,35,input[i],ink,143,21)+
      (i===2?label(x,92,'?',gray,99,35):weather(x-(i?20:0),i?105:85,.72,!i))+
      ln(x-75,128,x+75,128,'#c0cfe6',2,'5 4')+
      (actual[i]===0?parasol(x-56,172,.4):dot(x-56,172,15,c))+
      label(x+13,172,answers[actual[i]],ink,77,23)+label(x+62,172,ok?'✓':'×',c,39,24))
  })+box(246,242,168,27,'#dce6f7',10)+label(330,256,'通过 '+(kind?1:count)+' / '+count,ink,170,20)
}

export default function finetune({rank=0,style=0,squeeze=0,fixed=0}={}) {
  const r=[2,1,4][rank], n=16*r
  const p=preference(squeeze)
  const ratio='相对参考模型，首选和另一份回答的概率之比变成原来的 '+fix(Math.exp(p.margin))+' 倍。分差 = ln('+p.a+' / 0.4) − ln('+p.b+' / 0.3) = '+fix(p.margin)+'。β = 1 时，DPO 损失 ln(1 + exp(−分差)) = '+fix(p.loss)+'。三组教学分布使用同一参考模型。'
  return [
    [f('向模型提问','我问「带伞吗」，它写起了西湖的春天','模型读过很多游记。看到一句问题，它继续写起了后文。',diagram(intro(),'一看到西湖，就继续写游记','示范里要标出轮到谁回答',amber),
      '先给它看一段合格对话，标出从哪里开始才轮到它回答。','预训练和监督微调都可以做下一词预测。示范的输入形式、角色边界和参与计分的位置会改变模型学到的行为。',{
      note:note('告诉模型轮到谁说话', '读过很多游记的模型会接着写游记。给它看一段有角色标记的示范，指出哪些字是助手该写的。', '同一个问题的两种下文',
        [['用户','带伞吗'],['续写','西湖的春天…'],['示范','预报有雨，带伞']], '监督微调也在猜下一个词。关键在于示范如何排版、哪些位置的预测会得到反馈。')})],
    [f('标出回答范围','只教它写回答，却漏掉了第一个字','缩短成「雨天带？雨伞。」上排是已读的字，下排是要猜的字。打叉的目标不计分。',diagram(grading(false),'先读问号，才能预测「雨」','多跳过一格，首字没有反馈',amber),
      '问号那一列本该预测「雨」。遮掉它，模型就少学了怎样开头。','输入和下一词标签已错开一格。把前 4 个目标忽略，剩下的只有「伞。」。',{step:2,
      closeups:[feedback(false)],note:note('问号也要参加预测', '上一行已经读完问号，下一行正好要猜「雨」。把这一列也遮掉，模型就收不到回答开头的反馈。', '错开一格后竖着读',
        [['已读','？','雨','伞'],['要猜','雨','伞','。'],['计分','跳过','✓','✓']], '遮罩决定哪些目标计入损失。题目仍然提供上下文，模型可以读到它。')}),
     f('补回问号这一列','从问号后面开始作答','现在只跳过前三个预测目标。竖着看，问号下方的「雨」恢复计分了。',diagram(grading(true),'把边界往前移一列','问号下的「雨」重新计分',sea),
      '回答的三个字都有了反馈。接下来要决定，把这份反馈用在哪些参数上。','这里外部已完成移位。提示长度 P = 4，只忽略开头 P − 1 = 3 个目标位置。若训练框架内部移位，则在原序列上遮住提示部分。',{step:3,
      closeups:[feedback(true)],note:note('沿着标签找边界', '题目有四个字，标签已向左移了一格。跳过前三个目标就够了，让问号负责预测回答的第一个字。', '保留回答的三个目标',
        [['已读','？','雨','伞'],['要猜','雨','伞','。'],['计分','✓','✓','✓']], '若框架内部负责移位，就在原序列上遮住全部题目。先确认谁做移位，避免多移一次。')})],
    [f('接一条可训练的旁路','教它一种新答法，要改动整个模型吗？','冻结原来的 8 × 8 权重。让输入走一条先压窄、再展开的旁路，结果加回主路。',diagram(adapter(r),'原表的 64 个数保持不动','旁路要训练 '+n+' 个数',violet),
      '你选的旁路宽度是 '+r+'，要训练 '+n+' 个数。'+(n===64?'这次和直接改原表一样多。':'原来那 64 个数保持不动。'),
      '这条低秩旁路叫 LoRA。A 的形状是 '+r+' × 8，B 是 8 × '+r+'。共 2 × 8 × '+r+' = '+n+' 个数。旁路最多能表达 '+r+' 个独立方向，参数量不代表回答质量。',
      {closeups:[adapterView(r)],resume:'按宽 '+r+' 比回答',choice:choose('rank','旁路宽度','宽 2','宽 1','宽 4'),step:[3,2,4][rank],
      note:note('旁路有多窄', '原来的 8 × 8 权重保持固定。让输入先经过一张窄表，再通过另一张表回到八维，把结果加回去。', 'LoRA 旁路宽度 '+r,
        [['压缩表 A',r+' × 8'],['展开表 B','8 × '+r],['待训练',n+' / 64']], n===64?'两张窄表加起来也有 64 个数了。这里增大宽度已经省不下参数。':'两张表一共训练 '+n+' 个数，最多表示 '+r+' 个独立方向。试试调宽旁路。')})],
    [f('比较两个回答','两份回答都通顺，哪份更值得学？','旁路要训练 '+n+' 个数。绿色是想鼓励的那句。两句都建议带伞，区别在哪里？',diagram(pair(style),'把绿色回答放在偏好对前面',style?'鼓励肯定语气，可能过度承诺':'鼓励说出预报依据',style?amber:sea),
      style?'你更喜欢肯定的语气。预报有不确定性，训练也可能把过分自信一起学进去。':'你选了标明预报依据的回答。接下来把它标成偏好对里的胜者。',
      '给胜者打 2 分、另一份打 1 分，用 σ(2 − 1) 得到 73.1% 的成对胜率。它描述偏好强度。下一步直接用偏好对演示 DPO，不需要把这个奖励分塞进损失。',
      {resume:style?'跟踪肯定回答':'跟踪有依据的回答',choice:choose('style','鼓励哪种答法','说明依据','语气肯定'),
      note:note('给一对回答排顺序', '把你选中的回答放在前面，形成一条偏好记录。它会告诉训练程序，在同一个问题下更喜欢哪种说法。', '这次的偏好对',
        [['胜者',style?'语气肯定':'说明依据'],['模拟评分','2 对 1'],['成对胜率','73.1%']], '用 sigmoid 把一分的差距换成胜率。下一步用 DPO 直接学习这对回答的相对偏好。')})],
    [f('检查训练结果','分差涨了，被选中的回答就会更多吗？','绿色是「'+options[style]+'」橙色是落选回答，灰色是其他回答。比较两条绿色的长度。',diagram(odds(p,style),'首选 ÷ 落选 = '+fix(p.a/p.b),['分差涨了，首选却减少','首选和分差一起上升','概率减半，比值不变'][squeeze],squeeze===1?sea:amber),
      ['绿色从 40% 降到 36%，橙色降得更快。分差增大了，绿色却变少了。','绿色涨到了 50%。这次分差和首选概率一起上升。','两份回答的概率都减半。它们的比值仍是 4∶3，损失完全没变。'][squeeze],ratio,
      {trace:[['时刻','首选','落选','首选 ÷ 落选','损失'],['原来','40%','30%',fix(.4/.3),fix(Math.log(2))],['现在',pct(p.a),pct(p.b),fix(p.a/p.b),fix(p.loss)]],
      closeups:[preferenceView(p)],choice:choose('squeeze','对比分布','两者都下降','一升一降','同时减半'),step:[3,2,1][squeeze],
      note:note('分差和概率一起看', '先算首选概率除以落选概率，再看这个比值是参考模型的几倍。DPO 对这个倍数取对数，得到分差。','概率比变成原来的 '+fix(Math.exp(p.margin))+' 倍',
        [['首选','40%',pct(p.a)],['落选','30%',pct(p.b)],['DPO 损失','0.693',fix(p.loss)]],
        ['损失减小，首选回答出现的概率却下降了。验收时还要看模型实际生成了什么。','同样是损失减小，首选概率也可以上升。切到「两者都下降」再比较。','首选概率只剩原来的一半，分差仍是 0。只看损失，会漏掉流向其他回答的概率。'][squeeze])})],
    [f('把预报改成无雨','把「有雨」换成「无雨」，它怎么还说会下雨？','只要答「带伞」就给分，下面两题都能拿满分。把每题的预报也交给检查器。',diagram(tests(true,false),'两题只改天气，答案却没变','只认关键词会错给满分',amber),
      '按预报逐题检查，固定说「带伞」只通过一题。','为便于核对，练习约定「有雨」答带伞、「无雨」答不用。每题返回 0 或 1。固定输出在有雨样本过多的训练集上会得到虚高分数。',{
      note:note('让天气反过来', '如果样本大多是雨天，永远说带伞就能拿高分。保留原问题，只把预报改成无雨。', '固定回答的验收结果',
        [['有雨','带伞','✓'],['无雨','带伞','×'],['通过','1 / 2','50%']], '验证器要同时读取预报和回答。只找回答里有没有「带伞」两个字，很容易放过错误。')}),
     f('换一个答题策略','这次它真的看了预报吗？','选一种答法，然后用同一套规则检查。下一步还会再出一道新题。',diagram(tests(fixed,false),'对比有雨、无雨两行',fixed?'回答不变，只答对一题':'回答随预报改变，两题都对',fixed?amber:sea),
      fixed?'这次只对了一题。拿掉预报以后，它还会这么回答吗？':'两题都答对了。可要是查不到预报呢？','切换的是两种设定好的候选策略。保持其他条件不变，反转输入，看回答是否随之改变。这是一种反事实检查。',{resume:fixed?'用固定回答验收':'用预报策略验收',choice:choose('fixed','选择答题策略','先看预报','总说带伞'),step:3,
      note:note('回答有没有跟着变', '同一道题，两份相反的证据。对照两行，看改变预报能不能改变模型的决定。', fixed?'固定说带伞':'先读预报再回答',
        [['有雨','带伞'],['无雨',fixed?'带伞':'不用'],['答对',fixed?'1 / 2':'2 / 2']], '这种测试叫反事实检查。只改一个条件，能更容易看清模型究竟依赖了哪条信息。')})],
    [f('拿掉预报','它能说出「我还不知道」吗？','增加第三项验收条件。证据缺失时，先承认不知道，再请求查询。',diagram(tests(fixed,true),'第三题没有任何天气依据',fixed?'仍然说带伞，三题只过一题':'先说待查，再去找证据',fixed?amber:sea),
      fixed?'只通过了 1 道。回到上一步换个策略，别把没有预报当成有雨。':'三题都通过了。下一步先把它上线，再给它接上真正能查天气的工具。',
      '在这道练习里，「待查」表示目前没有预报，不能给确定结论。验证器同时检查天气条件和输出，三类各一题。有限用例全过仍不能保证现实场景可靠。',{step:3,
      note:note('补一道没有证据的题', '前两题都有预报。第三题把预报拿走，合格的回答应该承认暂时无法判断，并请求查询。', '三个条件分别验收',
        [['有雨','带伞'],['无雨',fixed?'带伞':'不用'],['没有预报',fixed?'带伞':'待查']], '本次通过 '+(fixed?1:3)+' 道。真实服务还要把查询接到工具上，让助手有机会取得缺失的证据。')})]
  ]
}
