import { bench,locateBook,lampNames } from './workbench.js'
import { readClues } from './attention.js'
import { projectPatch,tokens,focusView,residual,projections,normalize,scoreView,decisionView,rotation,reencode } from './vision.js'
import { choose } from './frames.js'
import { detail,experiment as f } from './experiment.js'
import { stage } from '../basic/volume.js'
import { blue,sea,amber } from './art.js'
import { pct,fix,sum } from '../course/ink.js'

const logs=name=>[name+'·旧','音量','扫地','插座','时钟','音响',name+'·新']
export function selectLogs(mode) {
  const scores=[[6,4,1,2,0,3,8],[8,3,4,2,1,0,6],[1,8,7,2,3,0,5]][mode]
  const top=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]).slice(0,2)
  const hit=top.find(i=>i===0||i===6)
  return {scores,top,hit,answer:hit===6?'亮度 80%':hit===0?'过期的 40%':'缺少依据'}
}
function shortlist({scores,top,answer},records) {
  const s=stage('rank',.24,.41,[25,25,390,233])
  scores.forEach((v,i)=>{
    const x=(i-3)*44,h=4+v*14,k=top.includes(i)
    s.tile('score'+i,[x,h/2,0],[39,h,52],k?blue:'#c0d3e4')
    if(k||i===6)s.tag('score'+i,records[i],i===6?sea:blue,0,-h*.4-27,87,k)
  })
  s.describe('先按索引分数选两条，再读原始记录','只读记录 '+top.map(i=>i+1).join('、'))
  s.panel('检索结果',top.map(i=>[records[i],scores[i]+' 分',blue]),answer,top[0]===6?sea:amber)
  return s.view()
}

export default function models({book=0,query=0,edit=0,record=0}={}) {
  const {distances,target}=locateBook(book)
  const m=readClues(book,query),probe=readClues(book,query,edit)
  const names=[...lampNames,'背景'],k=m.focus,w=m.weights[k]
  const split=projections(m)
  const readout=decisionView(probe)
  const match=names.map((v,i)=>[v,'['+m.keys[i]+']',fix(m.scores[i])])
  const chosen=selectLogs(record)
  const logTarget=probe.answer==='先确认'?'左灯':probe.answer
  const records=logs(logTarget)
  const scene=place=>bench({place,legend:'视觉接入',rows:[['设备','2 盏灯'],['图像','未接入'],['文字','书旁的灯']],caption:'移动书本，文字输入仍然相同',output:'缺少位置'})
  return [
    [f('观察工作台','“书旁边是哪盏灯？”','记住绿色书的位置。先只把问题交给助手，遮住它的相机输入。',scene(0),
      '你看见书在左边，模型只收到“书旁的灯”。把书挪到另一边，再看模型收到了什么。','相同的文字前缀、权重和解码设置给出相同的输出分布。要区分两个场景，必须把观测送进模型。',
      ['一句话，两种桌面','把两次输入并排比较。第一次少了图像，第二次也没有图像，模型怎么区分它们？','当前输入',[['相机','未接入'],['书的位置','左侧'],['模型可用','只有文字']]]),
     f('把书移到右边','书换位置了，它能知道吗？','只挪动书。比较送进模型的两次输入，文字里没有左右位置。',scene(1),
       '两次文字相同，缺少能区分左右的线索。下一步接入图像。','图像编码器先把像素转换成特征，投影层负责对齐输入宽度。后面使用可手算的教学特征。',
       ['先找到缺失的信息','给同一个输入贴上两个相反的标签会产生冲突。先找能消除冲突的观测。','换书前后',[['文字','完全相同'],['书的位置','左 → 右'],['可用图块','0']]])],
    [f('接入相机','一张图，怎样成为模型能读的几行数？','把桌面分成四个教学图块。前后左右的次序留在图块上。',tokens(0),
      '每块先用两个数表示。下一步把这两个数投到文字输入的宽度。','示意图将观察简化成两个灯位、书和背景。实际图块按像素区域划分，图块和物体不一定一一对应。',
      ['把观察变成特征','把像素组压成向量可以减少输入长度。图块越粗，越容易丢掉物体边缘的细节。','简化图像编码器',[['位置','2 × 2'],['每块','2 个特征'],['形状','4 × 2']]],{closeups:[projectPatch()]}),
     f('接到问题前','图片和文字可以一起读了吗？','前四个色块是图像，后三个灰蓝格是问题。每个位置的向量有四个分量。',tokens(1),
      '行数从 4 变成 7，每一行的宽度保持 4。','此处采用前缀拼接。另一种做法保留独立的视觉序列，让文字查询通过交叉注意力读取。',
      ['沿位置拼接','沿行方向拼接，位置总数相加。宽度不同的两组输入必须先投到同一个维度。','每行四个数',[['图像','4 × 4'],['问题','3 × 4'],['合并','7 × 4']]],{step:2,closeups:[0,1,2].map(rotation)})],
    [f('比较位置','书从左移到右，谁离它近？','回到第一张照片。拖动绿书，看哪个灯位的“近”会从 0 变成 1。',bench({place:book,top:true,look:book?1:-1,target,movable:true,tap:1-book,
      legend:'书到灯座的距离',rows:[['左灯',distances[0]],['右灯',distances[1]]],caption:'坐标随场景变化，转动相机不改距离',output:'最近 · '+lampNames[target]}),
      '接下来把距离关系写成近、远两个标记，供注意力头读取。','按横向距离比较两个灯座。下面直接提供几何关系作为特征，真实视觉模型要从图像中学到这种表示。',
      ['同样物体，不同位置','两只灯座的横坐标是 −156 和 156，书在 −98 或 98。相减后取绝对值就能算出下表。','横向距离',[['左灯',distances[0]],['右灯',distances[1]],['最近的是',lampNames[target]]]],
      {choice:choose('book','书的位置','书在左边','书在右边'),closeups:[reencode(m,distances)],resume:'用'+lampNames[target]+'旁的书提问'})],
    [{...split,action:'分出查询、键和值',trace:split.note.rows,
      why:'问“离书'+(query?'远':'近')+'的灯”。蓝色 Q 写下要找的关系，紫色 K 供它匹配，绿色 V 留着回答左右。',
      result:'问题取前两项乘 2 得 Q = ['+m.query+']。两盏灯各有自己的 K 和 V，先比较 K。',
      choice:choose('query','查哪盏灯','离书近的','离书远的'),resume:'读出'+names[k]+'的内容',closeups:[
        detail('比较两把键','哪一把键与问题同向？','两幅图用相同的蓝色查询。把每把紫色的键与查询逐项相乘，再把两项加起来。',scoreView(m),
          names[k]+'的点积是 4，另一盏和背景都是 0。分数还没有变成份额。',
          'Q · K = '+m.query[0]+' × '+m.keys[k][0]+' + '+m.query[1]+' × '+m.keys[k][1]+' = 4。每个头宽 2，分数除以 √2 得 '+fix(m.scores[k])+'。一般除以键宽的平方根，控制宽度增加带来的点积尺度变化。',
          ['为什么两盏灯得分不同','两把键的长度相同。方向相同时，两个非零分量相乘。方向垂直时，每一项都有一个零。','位置 · K · 缩放得分',match]),
        detail('换成份额','零分的背景也能分到一份吗？','把三个分数取指数，再除以总和。看前排色带，三段加起来刚好是 100%。',normalize(m),
          names[k]+'分到 '+pct(w)+'。另外两处各占 '+pct(m.weights[2])+'，因为 exp(0) 等于 1。','softmax(s)ᵢ = exp(sᵢ) / Σ exp(sⱼ)。实际计算可先减掉这一行的最大值。',
          ['分数还要归一化','试着在分母里再加一个零分背景。左灯的分数没变，份额还会一样吗？','三项一起分配',[['缩放点积',fix(m.scores[k])],['指数',fix(Math.exp(m.scores[k]))],['指数总和',fix(sum(m.scores.map(Math.exp)))]]]) ]}],
    [f('按份额取值','最粗的线，还能什么都没带回来吗？','紫线表示匹配份额，绿柱显示加权读数。清空选中位置的 V，再与只清空 K 对照。',focusView(probe),
      ['从'+names[k]+'读回 '+fix(probe.out[k])+'。现在只改内容。','线宽没变，原来的内容分量却降到 0。','内容保留，三个分数都变成 0，各分到三分之一。'][edit],
      'V 是左、右两个内容分量。输出为 Σ softmax(QKᵀ/√2)ᵢ Vᵢ。这里直接干预中间量，示例只在某一分量超过 0.5 时选择灯。份额并非回答正确率。',
      ['分开检验匹配和内容','读数是各个值向量的加权和。要判断读回了什么，既要看线宽，也要看对应的值。','位置 · 份额 · V',names.map((n,i)=>[n,pct(probe.weights[i]),'['+probe.values[i]+']'])],
      {resume:'接着写「'+probe.answer+'」',choice:choose('edit','干预中间量','原始计算','只清空 V','只清空 K'),closeups:[
        detail('加回原输入','这一行怎样留下刚读到的线索？','绿色是取回的内容，蓝线让输入沿原路直达输出。',residual(probe),
        '现在左右分量分别是 '+fix(probe.after[2])+' 和 '+fix(probe.after[3])+'。下一步，用它们做决定。','问题行原来是 ['+probe.question+']。本例只有一个头，输出投影的两行是 [0,0,1,0] 和 [0,0,0,1]。先将二维读数投回四维，再逐项相加。多头时先拼接所有头。',
        ['把内容写回当前位置','将输出投影后的向量与原向量相加。检查前两项有没有被此次读取意外改变。','残差相加',['近','远','左','右'].map((n,i)=>[n,probe.question[i]+' + '+fix(probe.delta[i]),fix(probe.after[i])])]),{...readout,trace:readout.note.rows} ]})],
    [f('接着生成','再写一个词，需要重看整张图吗？','把“'+probe.answer+'”当作一个新词放进第八格。前七格没有变，哪些计算可以省下来？',tokens(2),
      '旧 K、V 能复用，新问题仍要读历史。如果设备日志很长，每次都要读完吗？','固定模型、位置和因果前缀。第一次处理整段叫 prefill，后续 decode 只追加新的位置。若移动了书，图像前缀也会改变。',
      ['缓存的复用边界','旧位置受因果遮罩保护，看不到刚生成的词。下一步仍要计算新位置自己的查询。','同一层',[['旧记录','7 对 K、V'],['追加','1 对'],['新查询可见','8 格']]])],
    [f('筛选设备日志','只读两条记录，会漏掉最新状态吗？',(probe.answer==='先确认'?'用户确认要查左灯。':'继续查'+logTarget+'的亮度。')+'只读最高的两条，再取第一条相关记录。',shortlist(chosen,records),
      '结果是“'+chosen.answer+'”。漏选和选中后读错，需要分别检查。','快速索引给每条记录打分。'+logTarget+'的旧状态是 40%，新状态是 80%。只有新记录进入候选，再按时间核对，才能答对。现在的打分是手写的，下一阶段要让模型从数据中学习。',
      ['先筛选，再读取','漏选时要检查候选集合。两条都在、旧记录排在前面时，应该检查如何判断时效。','按分数进入候选',[['第一条',records[chosen.top[0]]],['第二条',records[chosen.top[1]]],['读到',chosen.answer]]],
      {choice:choose('record','筛选质量','命中最新','旧记录在前','漏掉'+logTarget)})],
  ]
}
