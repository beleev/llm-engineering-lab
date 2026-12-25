import { stage,range } from '../basic/volume.js'
import { fix,pct } from '../course/ink.js'
import { blue,sea,violet,amber,ink } from './art.js'
import { note } from './frames.js'
import { lampPatch } from './attention.js'
import { closeup } from './teaching.js'

const pale='#aec4dd'

// 此时书在右边，选左灯算一遍，再在位置实验中重新编码。
export function projectPatch() {
  const {x,y,w,bias}=lampPatch(1,0)
  const s=stage('project-image',-.23,.51,[27,19,392,230])
  x.forEach((v,i)=>{
    const z=(i-.5)*82
    s.tile('in'+i,[-160,0,z],[47,8+26*v,62],blue)
    s.tag('in'+i,(i?'左 ':'近 ')+v,blue,-16,i?34:-32,65)
    range(4,j=>{
      const p=[(j-1.5)*44,0,z],weight=w[i][j]
      s.tile('weight'+i+j,p,[40,4+Math.abs(weight)*23,60],weight<0?amber:weight?sea:pale)
      if(weight)s.cable('path'+i+j,[-135,0,z],p,weight<0?amber:blue,1.7,39)
    })
  })
  y.forEach((v,i)=>s.tile('out'+i,[158,0,(i-1.5)*43],[53,6+v*34,38],v?sea:pale))
  s.tag('weight01','权重 −1',amber,0,-42,91)
  s.tag('out1','远 = 1',sea,28,-45,82,true)
  s.describe('绿格乘 1，橙格乘 −1，浅色格权重为 0','远 = 1 − 近，右 = 1 − 左',sea)
  s.panel('左灯 · 书在右',[['近、左',x.join(' · '),blue],['偏置',bias.join(' '),amber],['投影后',y.join(' '),sea]],'远、左',sea)
  return closeup('算一个图块','位置怎样变成四个特征？','先看左灯。书已挪到右边，“近”为 0，“左”为 1。每个数各走两条路径。',s.view(),
    '第一、二列写出近和远，第三、四列写出左和右。接下来的 K 与 V 会分别使用这两对数。',
    note('沿一列做乘加','教学编码器直接提供位置关系。左灯的两个输入是 ['+x+']，右灯也使用同一张投影表。','每列乘加后再加偏置',
      y.map((v,j)=>[['近','远','左','右'][j],'['+w[0][j]+', '+w[1][j]+']','偏置 '+bias[j],v]),
      '这四个分量刻意分开，方便下面分别改变匹配和内容。'),
    '用行向量计算 xW + b。以第二列为例，0 × (−1) + 1 × 0 + 1 = 1。实际特征由图像编码器学习，通常没有这样清晰的单维含义。')
}

export function tokens(mode) {
  const split=mode===0, cache=mode>1
  const s=stage('image-stream',-.32,split?.67:.48,[38,27,396,239])
  const colors=[blue,sea,violet,amber]
  const parts=['左灯','右灯','桌面','书']
  range(cache?8:split?4:7,i=>{
    const x=split?(i%2-.5)*107:(i-3)*45
    const z=split?(i<2?-48:49):0
    const color=i<4?colors[i]:i===7?amber:'#607d9b'
    s.tile('patch'+i,[x,0,z],split?[99,9,87]:[39,12,72],color)
    if(split) {
      if(i<2){
        s.rod('post'+i,[x,0,z],[x,41,z],ink,3)
        s.nodes.push({id:'bulb'+i,kind:'shade',p:[x,44,z],size:[35,21,35],color:'#fdb84b'})
      }else if(i===3)s.tile('book',[x,12,z],[48,13,44],'#54dbcc')
      s.tag('patch'+i,parts[i],color,i%2?57:-57,0,61)
    } else {
      if(i===0||i===3||i===5||i===7)s.tag('patch'+i,i===5?'问题':i===7?'新词':parts[i],color,0,32,63)
      if(cache)range(2,k=>s.tile('keep'+i+k,[x,27+k*24,z],[34,16,58],i===7?amber:k?sea:violet,i===7?1:.72))
    }
  })
  if(cache) {
    s.tag('keep21','历史 V',sea,0,-34,88)
    s.tag('keep60','历史 K',violet,23,-39,90)
  }
  s.describe(...(split?['一张图分成四块，位置跟着图块走','先保留 4 个图像位置']:cache?
    ['每层保留 K 和 V，只有新词需要追加','旧的 7 格继续读 · 新算 1 格']:
    ['图块和文字的行宽相同，颜色保留来源','4 个图块 + 3 个文字位置 = 7 格']))
  s.panel(cache?'一轮续写':split?'视觉编码':'投影后拼接',cache?
    [['旧位置','7',violet],['新增','1',amber],['读键值','8',sea]]:split?
    [['横向','2 块',blue],['纵向','2 块',sea],['每块','2 个数',violet]]:
    [['图像','4 × 4',sea],['文字','3 × 4',blue],['拼接','7 × 4',violet]],
    cache?'仅追加一对':split?'4 × 2':'7 行 · 4 列')
  return s.view()
}

export function focusView(m) {
  const f=m.focus
  const s=stage('read-lights',-.24,.53,[34,35,398,235])
  const names=['左灯','右灯','背景']
  s.ball('query',[-147,18,0],19,blue)
  s.tag('query','Q '+m.query.join(' · '),blue,-10,-40,88,true)
  range(3,i=>{
    const z=(i-1)*96,w=m.weights[i]
    const v=m.values[i]
    const c=i===f?violet:pale
    s.cable('weight'+i,[-137,18,0],[-36,14,z],c,1+w*7,15)
    s.tile('key'+i,[-19,12,z],[33,23,53],c)
    s.tag('key'+i,names[i],i===f?violet:ink,-14,i===0?-33:30,59)
    const target=m.contributions[i].reduce((a,b)=>a+b)
    const h=2+target*100
    s.tile('floor'+i,[106,-1,z],[71,3,66],pale)
    s.tile('out'+i,[106,h/2,z],[50,h,45],sea)
    s.tile('value'+i,[33,11,z],[34,21,49],v[0]+v[1]?sea:'#b7c7d9')
    if(v[0]+v[1])s.rod('return'+i,[51,12,z],[78,12,z],sea,1+w*2,true)
  })
  const w=m.weights[f]
  s.tag('value'+f,'V '+m.values[f],sea,10,-36,82,true)
  s.describe('紫色线宽是份额，绿柱是取回的分量',names[f]+'  '+pct(w)+' × '+m.values[f][f]+' ≈ '+fix(m.out[f]),sea)
  s.panel('加权取回',[['最大份额',pct(Math.max(...m.weights)),violet],['左分量',fix(m.out[0]),sea],['右分量',fix(m.out[1]),sea]],'读回两个分量',sea)
  return s.view()
}

export function residual(m) {
  const s=stage('output-lights',-.3,.52,[35,28,382,248])
  const x=m.question.slice(2),y=m.after.slice(2)
  range(2,i=>{
    const z=i?58:-58
    s.tile('x'+i,[-135,5,z],[36,10,49],blue)
    s.cable('res'+i,[-124,5,z],[126,5,z],blue,2,126)
    const h=1+m.out[i]*78
    s.tile('v'+i,[0,h/2,z],[57,h,52],sea)
    s.tile('old'+i,[135,5,z],[48,10,52],blue)
    s.tile('add'+i,[135,h/2+10,z],[48,h,52],sea)
    s.rod('proj'+i,[32,12,z],[99,12,z],sea,2,true)
  })
  s.tag('x0','原输入',blue,0,-27,75)
  s.tag('v1','读回量',sea,0,32,82)
  s.tag('add0','相加',ink,31,-22,67)
  s.describe('蓝色保留旧值，绿色只补进后两项','输出投影把两项读数补成 [0, 0, 左, 右]')
  s.panel('残差相加',[['原后两项',x.join(' / '),blue],['左分量',fix(y[0]),sea],['右分量',fix(y[1]),sea]],'保留原输入',sea)
  return s.view()
}

// 同一盏灯的两对特征分别流向 K 与 V，问题只提供这一行查询 Q。
export function projections({question,inputs,query,focus,keys,values}) {
  const s=stage('qkv-split',.24,.51,[19,24,399,228])
  const x=inputs[focus],rows=[query,keys[focus],values[focus]]
  const colors=[blue,violet,sea],name=focus?'右灯':'左灯'
  ;[question,x].forEach((input,i)=>input.forEach((v,j)=>{
    const p=[-136,v*15,(i-.5)*124+(j-1.5)*26]
    s.tile('input'+i+j,p,[63,6+30*v,22],v?colors[i?j<2?1:2:0]:pale)
    if(!v||(!i&&j>=2))return
    const k=!i?0:j<2?1:2
    s.cable('project'+k,[-104,p[1],p[2]],[99,rows[k][j%2]*16,(k-1)*106+(j%2-.5)*35],colors[k],3,32)
  }))
  s.tag('input01','问题',blue,-16,-38,68)
  s.tag('input12',name,violet,-19,35,68)
  rows.forEach((row,i)=>{
    row.forEach((v,j)=>s.tile('result'+i+j,[132,16*v,(i-1)*106+(j-.5)*35],[62,5+v*32,31],v?colors[i]:pale))
    s.tag('result'+i+'0','QKV'[i],colors[i],55,0,37,true)
  })
  s.describe('紫线把近远变成 K，绿线把左右变成 V','本例 Q、K 取前两项乘 2，V 取后两项')
  s.panel('三个投影',rows.map((v,i)=>[['查询 Q','键 K','值 V'][i],'['+v+']',colors[i]]),name+' · '+x.join(' '))
  return closeup('拆开三个投影','同一盏灯，为什么需要 K 和 V 两条路？',
    '蓝线代表问题。灯的前两项决定匹配程度，后两项说明该带回什么。',s.view(),
    '改问远处，Q 改变。两盏灯的 K、V 保持不变，只是读到的比例不同。',
    note('追踪同一行数据','每个灯位都用相同的两张表。本图只放大匹配到的'+name+'。','近、远、左、右',
      [['问题',question.join(' '),'Q = '+query],['位置',x.join(' '),'K = '+keys[focus]],['内容',x.join(' '),'V = '+values[focus]]],
      '这是易核对的稀疏权重示例。每个位置都可以做三个投影，这里只追一次读取用到的分量。'),
    '使用行向量。WQ 和 WK 的四行在此例都取 [2,0]、[0,2]、[0,0]、[0,0]。WV 取 [0,0]、[0,0]、[1,0]、[0,1]。真实模型通常分别学习三张矩阵。')
}

export function normalize({weights,scores,focus}) {
  const s=stage('normalize-scores',.22,.44,[24,27,392,234])
  const exps=scores.map(Math.exp),total=exps.reduce((a,b)=>a+b)
  let start=-130
  exps.forEach((v,i)=>{
    const x=(i-1)*95,h=7*v,w=260*weights[i],c=i===focus?blue:i===2?amber:violet
    s.tile('exp'+i,[x,h/2,-47],[70,h,60],c)
    s.tile('portion'+i,[start+w/2,0,74],[w-1,18,48],c)
    s.cable('join'+i,[x,h*.6,-17],[start+w/2,10,52],c,1.7,12)
    s.tag('exp'+i,fix(v),c,0,-h*.45-28,78,i===focus)
    start+=w
  })
  s.tag('portion'+focus,pct(weights[focus]),blue,0,37,92,true)
  s.describe('后排是指数，前排把总宽度固定为 100%',fix(exps[focus])+' ÷ '+fix(total)+' ≈ '+pct(weights[focus]))
  s.panel('指数与总和',[['左灯',fix(exps[0])],['右灯',fix(exps[1])],['背景',fix(exps[2])]],'总和 '+fix(total))
  return s.view()
}

// 同一问题与左右两把键放在同一坐标系里。重合的箭头分层绘制，避免遮挡。
export function scoreView({query,keys,focus,scores}) {
  const s=stage('two-keys',.08,.19,[42,21,574,192],660)
  range(2,i=>{
    const x=i?135:-135, p=[x-42,-48,0], color=i===focus?sea:amber
    const end=(v,z)=>[p[0]+v[0]*56,p[1]+v[1]*56,z]
    s.rod('x'+i,p,end([2.5,0],0),pale,1.3)
    s.rod('y'+i,p,end([0,2.5],0),pale,1.3)
    s.rod('key'+i,p,end(keys[i],0),violet,6,true)
    s.rod('q'+i,[p[0],p[1],38],end(query,38),blue,2.8,true)
    s.ball('base'+i,p,7,color)
    s.tag('base'+i,(i?'右':'左')+'灯 · '+fix(scores[i]),color,-12,41,118,true)
    s.tag('key'+i,'K '+keys[i],violet,16,-30,78)
    s.tag('q'+i,'Q '+query,blue,25,31,78)
  })
  s.flow(['同向点积 4','垂直点积 0','再各除以 √2'],violet)
  return s.view()
}

// 在 residual 输出上接一个可逐项核对的两神经元分类头。
export function decisionView(m) {
  const s=stage('answer-gate',-.17,.26,[49,32,562,166],660)
  const {gate,after,answer}=m
  range(2,i=>{
    const y=i?-53:53, color=gate[i]>0?sea:amber
    const id=i?'右':'左'
    s.ball('in'+i,[-224,y,0],14,blue)
    s.tag('in'+i,id+' '+fix(after[i+2]),blue,0,-32,99,true)
    s.rod('feed'+i,[-207,y,0],[-85,y,0],blue,2.3,true)
    // 每个门的横轴是输入，纵轴是超过阈值的部分。
    s.rod('axis'+i,[-68,y-24,0],[75,y-24,0],pale,1)
    s.rod('stop'+i,[0,y-31,0],[0,y+38,0],pale,1)
    s.rod('off'+i,[-68,y-24,0],[0,y-24,0],amber,2.8)
    s.rod('on'+i,[0,y-24,0],[62,y+38,0],sea,2.8)
    const point=[102*(after[i+2]-.6),y-24+102*gate[i],0]
    s.ball('signal'+i,point,8,color)
    s.tag('signal'+i,gate[i]?'通过':'归零',color,-35,-32,69)
    s.rod('read'+i,[83,y,0],[198,y,0],color,gate[i]?4:1.4,true)
    s.ball('choice'+i,[218,y,0],9+28*gate[i],color)
    s.tag('choice'+i,id+' '+fix(gate[i]),color,0,-37,104,!!gate[i])
  })
  s.flow(['取残差的后两项','各减 0.6，负数归零','回答「'+answer+'」'],gate.some(Boolean)?sea:amber)
  return closeup('读出答案','读到了两盏灯，怎样只选一盏？',
    '沿两条折线找圆点。每路先减去 0.6，越过拐点的部分才留下。两边都为零就追问。',s.view(),
    '左路 '+fix(gate[0])+'，右路 '+fix(gate[1])+'。这次助手会说“'+answer+'”。',
    note('把读数变成一个决定','原来的左右分量都是 0.1。现在把门槛设为 0.6，等价于要求读回的分量超过 0.5。','两个 ReLU 单元',
      gate.map((v,i)=>[i?'右灯':'左灯',fix(after[i+2])+' − 0.6',fix(v)]),
      '这是为演示手写的分类头。若清空 V，份额再大也过不了门槛。若清空 K，读回的两路又都太小。'),
    '取 h 的最后两维，计算 ReLU(h − 0.6)，再比较两个激活值。两项为零时选“先确认”。真实语言模型还会经过多层前馈、归一化和词表投影。')
}

// 位置只取序列下标，绝不把桌上的几何距离偷换成 RoPE 的旋转角。
export function rotation(step) {
  const [key,query]=[[1,3],[3,5],[3,6]][step]
  const s=stage('rotary',-.14,.25,[30,20,590,183],660)
  const pos=i=>[37*i-298,0,0]
  const pivot=[185,-38,0]
  const ray=i=>[pivot[0]+102*Math.cos(i*Math.PI/6),pivot[1]+102*Math.sin(i*Math.PI/6),0]
  range(7,i=>{
    const c=i===key?violet:i===query?blue:pale
    s.tile('position'+i,pos(i),[32,9,63],c)
  })
  const angle=(query-key)*30,score=fix(Math.cos(angle*Math.PI/180))
  const kind=['K','Q']
  ;[key,query].forEach((v,i)=>{
    const color=i?blue:violet
    const id=kind[i]
    s.ball(id+'-mark',[pos(v)[0],19,0],10,color)
    s.tag(id+'-mark',id+' 位置 '+v,color,0,i?59:-49,95,true)
    s.rod(id+'-arm',pivot,ray(v),color,3.4,true)
    s.tag(id+'-arm',id+' '+v*30+'°',color,i?-17:34,-29,88,true)
  })
  s.rod('axis',[pivot[0]-114,pivot[1],0],[pivot[0]+114,pivot[1],0],pale,1)
  s.ball('hinge',pivot,6,ink)
  range(24,i=>s.rod('arc'+i,ray(i/4),ray((i+1)/4),pale,1))
  range(12,i=>s.face('sector'+i,pivot,ray(key+(query-key)*i/12),ray(key+(query-key)*(i+1)/12),sea,.23))
  s.flow(['相隔 '+(query-key)+' 格','夹角 '+angle+'°','点积 '+score],sea)
  return closeup(['把位置转为角度','两端一起平移','只移动查询'][step],
    ['拼成七行，怎样让顺序参与计算？','两端一起挪，匹配会变吗？','只移动一个位置会怎样？'][step],
    '单看一对最初同向的单位向量。紫色 K 代表被查位置，蓝色 Q 代表查询位置。每格转 30°。',s.view(),
    ['两支箭头夹角 60°。先记住点积 0.5，再把两端都往后挪两格。','方向都变了，夹角仍为 60°。接着只把蓝色 Q 向后移一格。','夹角变为 90°，点积降到 0。至于哪盏灯离书近，还要看图像提供的位置关系。'][step],
    note('旋转位置编码 RoPE','只看序列中的先后顺序，用一组单位向量把位置信号单独拿出来。实际还会叠加向量原来的方向。','下标从 0 开始',
      [['键 K',key+' × 30°',key*30+'°'],['查询 Q',query+' × 30°',query*30+'°'],['相似度','cos '+angle+'°',score]],
      '同一个频率下，共同平移保持相对角度。模型在多对维度上使用不同频率，区分不同的距离。'),
    '这里把初始方向设成一致，点积就是 cos((查询下标 − 键下标) × 每格转角)。后面的注意力算例只算内容项，方便单独核对。')
}

export function reencode(m,distances) {
  const s=stage('lamp-features',-.04,.88,[57,43,560,151],660)
  const rows=m.inputs.slice(0,2).map((row,i)=>{
    const z=i?55:-55,c=i?blue:sea
    s.tile('lamp'+i,[-213,14,z],[61,25,52],c)
    s.tag('lamp'+i,(i?'右':'左')+'灯 · '+distances[i],c,-44,0,109,true)
    s.rod('into'+i,[-175,15,z],[-135,15,z],c,2,true)
    row.forEach((v,j)=>{
      const x=j*99-85,shade=j<2?violet:sea
      s.tile('unit'+i+j,[x,v*16,z],[78,v?32:6,54],v?shade:pale)
      s.tag('unit'+i+j,'近远左右'[j]+' '+v,v?shade:ink,0,i?51:-49,55,!!v)
    })
    return [i?'右灯':'左灯',distances[i],row.slice(0,2).join(' '),row.slice(2).join(' ')]
  })
  s.flow(['比较两个距离','紫色记录近远','绿色记录左右'],sea)
  return closeup('重算两个灯位','移动的是书，灯位里哪些数要变？',
    '每行代表一盏灯。把较小的距离标为近，较大的标为远。亮起的两格就能说清它在哪里。',s.view(),
    '移动书会对调紫色的近远标记。绿色标记跟着灯走，两盏灯都没动。',
    note('把距离还原成输入','每个位置先得到“是否近、是否在左边”两个数，再沿用刚才的投影补出互补项。','灯位 · 距离 · 近远 · 左右',rows,
      '将关系与方向分开，就能用关系找到位置，再从匹配的那一行读回方向。'),
    '本演示手工提取距离关系，用来复核注意力计算。真实视觉系统需要学习这些特征，序列下标本身没有包含物理距离。')
}
