// 数值细节仅在读者展开时生成。每一项都使用当前模型的中间结果。
import { vocab,text,dot,sum,rate,targets,difference,distribution } from './model.js'
import { input,first,round,maxIndex,fmt,percent } from './figures.js'
import { overwrittenUpdate } from './experiments.js'
import {grid,flow,tile,word,math,indices,short,precise,column,products,addition,normalized,percentages} from './equations.js'

const {w,f,b}=first
const last=3, goal=targets[last], key=1
const x=f.x[last], q=f.q[last], attn=f.attn[last]
const allScores=f.scores[last], votes=f.probs[last]
const square=x.map(v=>v*v)
const scale=f.first.rms[last]
const context=f.ctx[last], projected=f.projected[last], h=f.h[last]
const up=f.up[last], active=f.active[last], down=f.down[last]
const block=f.block[last], logits=f.logits[last]

const {numeric}=difference(w,'tok',2,0)
const after=round(1)
const gradient=b.grads.tok[2][0]
const errors=column(b.ds,goal)
const returned=b.da[last]
const mean=dot(attn,returned)

// 每次都用模型自己的选择续写。后一个输入依赖前一步实际产生的字母。
export function greedySteps(weights) {
  const frames=[]
  let prefix=input[0]
  for (let i=0;i<input.length;i++) {
    const probs=distribution(weights,prefix)
    const best=maxIndex(probs)
    const next=vocab[best]
    frames.push({prefix,probs,best,next})
    prefix+=next
  }
  return frames
}

export const mathFor={
  'data/1':()=>grid([['字典',vocab,'names'],['编号',vocab.map((_,j)=>String(j))]],2)+
      math('↓　按字母查表')+grid([['原文',[...text],'names'],['编号',[...f.ids,goal].map(String),'out']]),
  'data/2':()=>grid([['输入',[...input],'letters-row'],['要猜',Array(4).fill('↓'),'arrows-row'],
      ['答案',[...text.slice(1)],'letters-row out']],last),
  'data/3':()=>grid([...input].map((_,i)=>[`猜 ${text[i+1]}`,[...input].map((c,j)=>j<=i?c:'·'),i===last?'out letters-row':'letters-row'])),
  'forward/1':()=>word(input,last)+flow(tile('第 4 个字母','l'),tile('字符编号','2'))+
      grid([['查到的数',w.tok[2],'out']]),
  'forward/1.1':()=>addition(w.tok[2],w.pos[last],x,'字符 l','位置 4','输入 x'),
  'forward/2':()=>grid([['输入 x',x],['各自平方',square,'warm',precise]])+
      math(`平方和 ${precise(sum(square))} ÷ 3 ≈ ${precise(sum(square)/3)}`)+
      math(`√(${precise(sum(square)/3)} + 0.00001) ≈ <em>${short(scale)}</em>`),
  'forward/2.1':()=>normalized(x,f.first,'输入 x'),
  'forward/4.1':()=>grid([['被查看',indices,'names'],['乘积之和',f.k.map(k=>dot(q,k))],
      ['÷ √3',allScores,'',precise],['取指数',allScores.map(Math.exp),'out',precise]],key),
  'forward/5':()=>grid([['看谁',indices,'names'],...f.masked.map((row,i)=>[indices[i],row,i===last?'out':'',short])]),
  'forward/6':()=>percentages(allScores,attn,indices,key),
  'forward/7.1':()=>grid([...attn.map((a,j)=>[`${indices[j]} × ${percent(a)}`,f.v[j].map(v=>v*a),'',short]),
      ['合并内容',context,'out']],0),
  'forward/8':()=>addition(x,projected,h,'保留的 x','注意力','新表示 h'),
  'forward/8.1':()=>normalized(h,f.second,'新表示 h'),
  'forward/9.1':()=>grid([['输入',up],['保留下来',active,'out']],2),
  'forward/9.3':()=>addition(h,down,block,'保留的 h','前馈输出','块输出'),
  'forward/10':()=>normalized(block,f.final,'块输出'),
  'forward/10.2':()=>percentages(logits,votes,vocab,goal),
  'forward/12':()=>grid([['位置',indices,'names'],['已经用完',allScores],['留下权重',attn,'out',percent]])+
      math('前向保存　→　cache　→　反向取回'),
  'backward/2':()=>grid([['候选',vocab,'names'],['概率',votes],['减去',vocab.map((_,j)=>j===goal?'1':'0'),'warm'],
      ['再除以 4',b.ds[last],'out']],goal)+math(`o　(${short(votes[goal])} − 1) ÷ 4 ≈ <em>${precise(errors[last])}</em>`),
  'backward/2.1':()=>grid([['位置',indices,'names'],['存下的输入',column(f.final.out)],['× o 的梯度',errors,'warm'],
      ['每题贡献',products(column(f.final.out),errors),'out',precise]],last)+
      math(`四项相加 ≈ <em>${precise(b.grads.head[0][goal])}</em>`),
  'backward/2.2':()=>addition(b.dBlock[last],b.mlp[last],b.dh[last],'直达 h','前馈分支','传回 h'),
  'backward/3':()=>grid([['位置',indices,'names'],['保存的权重',attn,'',percent],['回传量',returned,'warm',precise],
      ['分数梯度',b.dScore[last],'out',precise]],key)+
      math(`e　${short(attn[key])} × (${precise(returned[key])} − (${precise(mean)})) ≈ <em>${precise(b.dScore[last][key])}</em>`),
  'backward/3.1':()=>grid([...b.paths.map((p,j)=>[`来自 ${['Q','K','V'][j]}`,p[last],'',precise]),
      ['三路相加',b.combined[last],'out',precise]]),
  'backward/4':()=>addition(b.dh[last],b.branch[last],b.dx[last],'直达 x','注意力','传回 x'),
  'backward/5':()=>grid([['第 3 个位置',b.dx[2]],['第 4 个位置',b.dx[3],'warm'],['写回 l',b.grads.tok[2],'out']],0)+
      math(`${precise(b.dx[2][0])} + ${precise(b.dx[3][0])} ≈ <em>${precise(gradient)}</em>`),
  'backward/6':()=>math(`差分得到的斜率 ≈ <em>${fmt(numeric,6)}</em>`)+
      grid([['写回方式',['只留最后一次','两次相加'],'names'],
        ['手算梯度',[b.dx[3][0],gradient],'',precise],
        ['更新后损失',[overwrittenUpdate().loss,after.loss],'warm'],
        ['对照斜率',['不吻合','吻合 ✓'],'out']],1),
  'optim/1':()=>math(`${precise(gradient)} ÷ (${precise(Math.abs(gradient))} + 10⁻⁸) ≈ +1`)+
      flow(tile('原参数',precise(w.tok[2][0])),tile('减去学习率',fmt(rate,2)),tile('新参数',precise(after.w.tok[2][0]),'answer')),
  'optim/2':()=>grid([['',['训练前','更新 1 次'],'names'],['平均损失',[first.loss,after.loss],'out'],
      ['猜 o 的概率',[votes[goal],after.f.probs[last][goal]],'warm',percent]]),
}
