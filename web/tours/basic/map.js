// 从结构图直接进入相应的计算。学习反向时同一条路径反过来读。
const routes = {
  input:['data',1], embed:['forward',1], norm:['forward',2], attn:['forward',3],
  skip:['forward',8], mlp:['forward',9], head:['forward',10], stack:['forward',11],
  cache:['forward',12], loss:['backward',1], grad:['backward',2],
  update:['optim',1], write:['optim',5],
}
const reverse = {embed:5,norm:4,attn:3,skip:4,mlp:2,head:2}
const stages = {
  overview:['all'],
  data:['input','input','input','input'],
  forward:['embed','norm','attn','attn','attn','attn','attn','skip','mlp','head','stack','cache'],
  backward:['loss','head','attn','skip','embed','grad'],
  optim:['update','update','update','write','write'],
}
const forwardInfo=[
  ['字符与位置','[1,4] → [1,4,3]','字符编号和位置编号'],
  ['第一次归一化','[1,4,3]','输入、增益、均方根'],
  ['自注意力 · 三次投影','3 份 [1,4,3]','输入与 Q、K、V'],
  ['自注意力 · 两两匹配','[1,4,3] → [1,4,4]','Q、K，匹配分可丢弃'],
  ['自注意力 · 遮挡','[1,4,4]','遮挡后的权重'],
  ['自注意力 · 分配权重','[1,4,4]','注意力权重 attn'],
  ['自注意力 · 合并内容','[1,4,4] → [1,4,3]','权重和内容 V'],
  ['第一次残差相加','[1,4,3]','两路相加无需另存输入'],
  ['前馈网络与第二次相加','3 → 6 → 3','两层输入与激活前的值'],
  ['末尾归一化与词表投影','[1,4,3] → [1,4,6]','投影前的输入向量'],
  ['逐层堆叠','[1,4,3] → [1,4,3]','每层各有一份缓存'],
  ['前向交给反向','[1,4,4]','Q、K、V 和 attn'],
]
const backwardInfo=[
  ['交叉熵','四题 → 一个平均值','分数和正确编号'],
  ['损失传回词表','[1,4,6] → [1,4,3]','投影输入与权重'],
  ['传回自注意力','[1,4,4]','权重 attn、Q、K、V'],
  ['两路汇合','[1,4,3]','输入、增益、均方根'],
  ['传回字符表','[1,4,3] → [6,3]','字符编号'],
  ['独立核验','一个参数','仅差分时无需反向缓存'],
]
export function location(scene,n,state) {
  const id=stages[scene][n-1]
  if (scene==='forward') return [id,...forwardInfo[n-1]]
  if (scene==='backward') {
    if (n===3 && state.detail===1) return ['attn','三路汇合','3 份 [1,4,3] → 1 份','Q、K、V 的投影输入']
    if (n===2 && state.detail===2) return ['mlp','逆向拆开前馈网络','3 ← 6 ← 3','线性层输入与激活前的值']
    if (n===4 && state.detail===1) return ['norm','均方根的导数','单行 3 个数','输入、增益、均方根']
    return [id,...backwardInfo[n-1]]
  }
  if (scene==='overview') return [id,'单层 · 单头','138 个参数']
  if (scene==='data') return [id,['词表','错位切片','四个目标','分词对照'][n-1],n===4?'独立实验':'一条样本']
  if (n===5 && state.parallel) return ['input','四题同时算','训练']
  return [id,['更新参数','重新预测','重复训练','筛选候选','逐字生成'][n-1],n<4?'训练':'采样']
}

export function diagram(scene,step,state) {
  const [current,,,cache]=location(scene,step,state)
  const back=scene==='backward'
  function node(id,name,sub='') {
    const goBack=back && reverse[id]
    const [dest,n]=goBack?['backward',reverse[id]]:routes[id]
    const detail=goBack && id==='mlp'?2:goBack && id==='norm'?1:0
    return `<button data-node="${id}" data-dest="${dest}" data-at="${n}" data-detail="${detail}"
       ${current===id?'aria-current="step"':''}>${name}${sub?`<small>${sub}</small>`:''}</button>`
  }
  const active=scene==='forward' && step===11 && state.layers===2
  const arrow=`<i class="down">${back?'↑':'↓'}</i>`
  const label=back?'反向求梯度 ↑':'前向计算 ↓'
  return `<div class="map-heading"><b>Transformer</b><small>${label}</small></div>
    ${node('input','切出训练题','hell → ello')}${back?'<i class="stop">梯度止于嵌入表</i>':arrow}
    ${node('embed','字符 + 位置','4 × 3')}${arrow}
    <div class="block">
      ${node('stack','Transformer Block',active?'× 2':'× 1')}
      <div class="fork">
        ${node('norm','RMSNorm')}
        ${node('attn','自注意力','Q K V')}
        ${node('skip','⊕ 加回输入')}
      </div>
      <div class="fork">
        ${node('mlp','RMSNorm → MLP')}
        ${node('mlp','⊕ 加回输入')}
      </div>
    </div>
    ${arrow}${node('head','归一化 → 词表打分','4 × 6')}
    <div class="map-end">
      ${node('loss','损失')}${node('grad','梯度')}${node('update','更新')}${node('write','生成')}
    </div>
    ${node('cache',current==='grad'?'中心差分只跑前向':cache ? `${back?'反向读取':'前向保存'} · ${cache}` : '前向要为反向保存什么？')}
  `
}
