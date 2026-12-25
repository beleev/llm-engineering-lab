<template>
  <div class="stage-overview">
    <StageTour stage="train">
      <h1 class="page-title"><span>3.0</span>规模化训练 · 把单机训练循环拆解为分布式系统</h1>
      <ChapterIntro class="lesson-intro"
        summary="训练助手需要存下权重、梯度和更新记录。把它们分到四张卡上，再用同一批数据核对合并结果。"
        tldr="单张显卡的显存容量和算力吞吐都不足以独立训完大模型, 规模化训练把单步任务沿四个维度拆到多张卡上协同执行:
          - 切分 batch: 多卡并行处理不同样本分片, 同步归约平均梯度。
          - 切分模型参数: 按层内矩阵行列 (TP) 或层间阶段 (PP) 拆分权重, 分摊模型与激活显存。
          - 切分模型状态: 把参数、梯度和优化器状态分片存到不同卡上 (ZeRO), 消除重复副本。
          - 切分序列长度: 把长上下文沿序列维拆到多张卡上协同计算注意力。
          本阶段每种切分方案都通过 assert 校验, 确保算出的梯度与参数更新同单卡基线严格等价。"
        question="遇到显存不足或训练吞吐太慢时, 该怎么选切分 batch、切分权重矩阵、切分模型层还是切分模型状态?"
        :goals="[
          '理清数据并行 (DDP) 切 batch、张量并行 (TP) 切矩阵、流水线并行 (PP) 切层与 ZeRO 切模型状态各自解决的硬件瓶颈',
          '说明混合精度训练为什么需要配合 loss scaling、fp32 主权重 (master weights) 与梯度裁剪 (grad clip)',
          `把 ${moduleSpan} 各子模块定位到 full_loop 单步训练流程的具体环节`,
        ]"
        :codes="[
          { path: 'llm_train/core/' },
          { path: 'llm_train/full_loop/' },
          { path: 'llm_train/m01_gradient_accumulation/' },
          { path: 'llm_train/m05_zero_fsdp/' },
        ]"
        :prereq="prevChapter"
        :next-step="nextChapter"
      >
        <div class="page-subtitle lead-group">
          <p>
            <RepoLink path="llm_train/" label="llm_train/" tiny /> 用 numpy 小张量复现分布式训练框架的核心机制。
            代码里用 Python 列表的每个元素模拟一个 rank (即分布式训练中的单个计算进程与设备), 让跨卡通信与张量分片的每一步都在内存里直接可见。
          </p>
          <p>
            每个演示脚本末尾都用 <code class="inline">assert</code> 做数值对齐校验: 无论怎样切分 batch、网络层、模型状态或降低计算精度, 算出的 <code class="inline">loss</code>、<code class="inline">grad</code> 和参数更新都必须与单卡基线一致。
          </p>
        </div>
      </ChapterIntro>
    </StageTour>

    <StageContents stage-id="train" />

    <section class="section">
      <h2>1. 训练技术的依赖链</h2>
      <div class="lead-group">
        <p>分布式训练技术按硬件瓶颈出现的先后顺序逐层叠加, 前一层的手段不够用时才引入下一层切分:</p>
        <ul class="pts">
          <li>大 batch 的中间激活撑满单卡显存时, 先用梯度累积拆成多个 micro-batch 串行累加, 再用数据并行 (DDP) 扩到多张卡提升吞吐。</li>
          <li>单张卡连模型权重本身都放不下时, 再沿层内矩阵宽度做张量并行 (TP), 或沿层间深度做流水线并行 (PP)。</li>
          <li>数据并行下每张卡重复保存的参数、梯度和优化器状态占满显存时, 引入 ZeRO 按卡分片存储。</li>
        </ul>
        <p>混合精度计算、激活重算、断点续训 (checkpoint) 与数值稳定性防护则正交叠加在上述并行维度之上。</p>
      </div>
      <EvolutionChain
        title="从单机循环到 full_loop"
        subtitle="根问题: 单卡显存装不下模型与激活、单机算力跑不完海量语料, 如何在多卡切分与低精度加速下保持与单机训练相同的数学结果。"
        :steps="trainChain"
      />
    </section>

    <section class="section">
      <h2>2. {{ axes.length }} 个切分维度</h2>
      <div class="lead-group">
        <p>阅读分布式训练代码时, 最快的方法是先确认每个模块「切分了什么张量」以及「调用了哪个集合通信原语」(如 all-reduce、reduce-scatter、all-gather)。</p>
        <p>下表汇总了八个维度各自解决的工程瓶颈与数值等价关系。</p>
      </div>
      <div class="card" style="padding: 0; overflow-x: auto;">
        <table class="train-table">
          <thead>
            <tr>
              <th>维度</th>
              <th>解决的问题</th>
              <th>核心等价关系</th>
              <th>原始代码</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="a in axes" :key="a.name">
              <td class="axis">{{ a.name }}</td>
              <td>{{ a.problem }}</td>
              <td>{{ a.equiv }}</td>
              <td class="mono small"><RepoLink :path="`llm_train/${a.file}`" :label="a.file" tiny /></td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <h2>3. 四个关键等价 · 对照原始代码</h2>
      <div class="lead-group">
        <p>本阶段的并行演示脚本都采用统一的三步验证结构:</p>
        <ol class="pts">
          <li>先在单卡完整张量上跑一遍前向和反向传播, 记录参考基线。</li>
          <li>再按目标并行方案切分数据、权重或模型状态, 运行带集合通信的分布式版本。</li>
          <li>最后用 <code class="inline">assert</code> 逐元素比对两者的输出、梯度与更新后的权重。</li>
        </ol>
        <p>数值等价是分布式并行实现的首要验收标准。只要切分或缩放引入了偏差, 后续的训练轨迹就会偏离单机基线。</p>
      </div>

      <div class="grid grid-2" style="gap: 16px;">
        <div v-for="c in codeCards" :key="c.title" class="card">
          <h3>{{ c.title }} <span class="tag">{{ c.tag }}</span></h3>
          <p class="desc">{{ c.desc }}</p>
          <pre class="code">{{ c.code }}</pre>
          <p class="hint"><strong>代码位置:</strong> <CodeRef :value="c.file" base="llm_train/" tiny /></p>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>4. 从 llm_basic 到 full_loop</h2>
      <div class="lead-group">
        <p>
          <RepoLink path="llm_basic/train.py" label="llm_basic/train.py" tiny /> 的单机主循环只有 <code class="inline">get_batch</code>、<code class="inline">forward</code>、<code class="inline">loss</code>、<code class="inline">backward</code> 和 <code class="inline">adam_step</code> 五步。
        </p>
        <p>
          <RepoLink path="llm_train/full_loop/demo.py" label="llm_train/full_loop/demo.py" tiny /> 保留了完全相同的优化语义, 只是把每个单机步骤展开成多卡数据切分、梯度缩放、集合通信和状态保存等工程环节。
        </p>
      </div>
      <div class="grid grid-2" style="gap: 16px;">
        <div class="card">
          <h3>单机最小循环 <span class="tag">llm_basic</span></h3>
          <pre class="code">{{ basicLoop }}</pre>
        </div>
        <div class="card">
          <h3>分布式训练一步 <span class="tag">full_loop</span></h3>
          <pre class="code">{{ distributedLoop }}</pre>
        </div>
      </div>
      <div class="card compare-card">
        <table class="train-table">
          <thead>
            <tr>
              <th>单机动作</th>
              <th>full_loop 中的展开</th>
              <th>工程必要性</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in loopMap" :key="r.simple">
              <td class="axis">{{ r.simple }}</td>
              <td>{{ r.full }}</td>
              <td>{{ r.why }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <h2>5. 模块索引 · 运行与核对指南</h2>
      <div class="lead-group">
        <p>每个模块的演示脚本都会依次输出实验现象、量化指标与验证结论。推荐按以下顺序执行:</p>
        <ol class="pts">
          <li>单独运行目标子模块, 观察对应切分维度或稳定性机制的前后对比数据。</li>
          <li>
            执行 <code class="inline">python -m llm_train.run_all</code> 按依赖顺序串联运行全部模块
            (<RepoLink path="llm_train/run_all.py" label="llm_train/run_all.py" tiny />)。
          </li>
        </ol>
      </div>
      <div class="card" style="padding: 0; overflow-x: auto;">
        <table class="train-table">
          <thead>
            <tr>
              <th>模块</th>
              <th>要点</th>
              <th>与前置章节的衔接</th>
              <th>原始代码</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="m in trainModules" :key="m.id">
              <td class="axis">{{ m.name }}</td>
              <td>{{ m.concept }}</td>
              <td>{{ m.link }}</td>
              <td class="mono small"><RepoLink :path="m.file" tiny /></td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- 本章挂载的实验台 (data/labmap/*.js) 与章末自测 (data/quiz/*.js), 没配置时不渲染 -->

    <LabMount />

    <QuizCard />


    <ChapterNav
      :prev="{ ...prevChapter, hint: '模型架构组件已拆解完毕, 下一步是将训练扩展到多卡规模' }"
      :next="{ ...nextChapter, hint: '先拆分 micro-batch 控制峰值显存, 再同步多卡梯度' }"
    />
  </div>
</template>

<script setup>
import StageTour from '@/components/StageTour.vue'
import StageContents from '@/components/StageContents.vue'
import LabMount from '@/components/LabMount.vue'
import QuizCard from '@/components/QuizCard.vue'
import ChapterIntro from '@/components/ChapterIntro.vue'
import ChapterNav from '@/components/ChapterNav.vue'
import EvolutionChain from '@/components/EvolutionChain.vue'
import CodeRef from '@/components/CodeRef.vue'
import RepoLink from '@/components/RepoLink.vue'
import { learningPath } from '@/data/models.js'
import { trainModules } from '@/data/modules.js'

// 上一章 / 下一章从 learningPath 取, 不手写章名和编号 (与 Infer.vue 同一写法)
const at = learningPath.findIndex((x) => x.route === 'train')
const prevChapter = { name: learningPath[at - 1].route, label: `上一章 · ${learningPath[at - 1].label}` }
const nextChapter = { name: learningPath[at + 1].route, label: `下一章 · ${learningPath[at + 1].label}` }

// 模块范围从数据里数, 不写死 (trainModules 里除了 mNN 还有一行 full)
const moduleCount = trainModules.filter((m) => /^m\d+$/.test(m.id)).length
const moduleSpan = `m01..m${String(moduleCount).padStart(2, '0')}`

const trainChain = [
  {
    name: 'Accum',
    year: 'm01',
    pain: '调大全局 batch size 时, 前向传播为反向求导保存的中间激活会率先占满单卡显存。',
    fix: '把全局 batch 拆成 K 个 micro-batch 串行跑前向和反向, 按样本数占比加权累加梯度, 激活显存峰值降到 1/K 且梯度与整批计算一致。',
    color: 'var(--left)',
  },
  {
    name: 'DDP',
    year: 'm02',
    pain: '单张卡算力吞吐有限, 串行累加多个 micro-batch 并不能缩短海量语料的总训练时间。',
    fix: '各 rank 独立计算本地样本分片的梯度, 再经 all-reduce 求平均得到相同的全局梯度并同步更新, 各卡权重全程逐位对齐。',
    color: 'var(--accent)',
  },
  {
    name: 'TP / PP',
    year: 'm03-m04',
    pain: '单层矩阵太宽或网络层数太深时, 单张显卡连完整的模型权重都放不下。',
    fix: '张量并行 (TP) 沿矩阵行列切分单层权重并在层内同步, 流水线并行 (PP) 按连续层划分 stage、只在段边界收发激活与梯度。',
    color: 'var(--eye)',
  },
  {
    name: 'ZeRO',
    year: 'm05',
    pain: '标准 DDP 让每张卡都保存完整的参数、梯度和 Adam 状态, 混合精度下每个参数要占 16 字节。',
    fix: '用 reduce-scatter 归约并切分梯度, 每张卡只保存和更新自己负责的 $1/N$ 状态与参数, 单卡常驻状态显存从 $16\\Psi$ 降到 $16\\Psi/N$。',
    color: 'var(--right)',
  },
  {
    name: 'AMP + Guard',
    year: 'm06-m10',
    pain: '低精度计算能省显存提吞吐, 但容易出现小梯度下溢归零、大激活上溢以及异常步污染权重。',
    fix: '结合 loss scaling、fp32 主权重、全局范数梯度裁剪、warmup 与 WSD 学习率调度以及 Inf/NaN 跳步机制守住数值稳定。',
    color: 'var(--warn)',
  },
  {
    name: 'Full Loop',
    year: 'full',
    pain: '单独验证的并行与精度模块还不能直接支持长周期训练中的异常拦截与断点恢复。',
    fix: '把数据切分、梯度累积、跨卡同步、梯度裁剪、分片更新和分片 checkpoint 串成统一的训练步, 中断恢复后轨迹逐位一致。',
    color: 'var(--left)',
  },
]

const axes = [
  { name: 'batch', problem: '单卡激活显存受限时扩大有效 batch size', equiv: '各 micro-batch 梯度按样本数占比加权求和, 等于整批样本的平均梯度', file: 'm01_gradient_accumulation/demo.py' },
  { name: 'replica', problem: '多卡并行处理不同样本分片以提升训练吞吐', equiv: '各卡等分样本时, 本地梯度经 all_reduce_mean 平均后等于单机整批梯度', file: 'm02_data_parallel/demo.py' },
  { name: 'matrix', problem: '单层权重矩阵太宽, 超出单卡显存容量', equiv: 'W1 按列切分、W2 按行切分, 末尾经 all-reduce 求和后等价于单卡稠密 MLP', file: 'm03_tensor_parallel/demo.py' },
  { name: 'layers', problem: '网络层数太深放不进单卡, 且朴素串行切层会让设备大量空等', equiv: '按连续层划分 stage, 用多 micro-batch 流水排程压缩空闲气泡 (bubble) 占比', file: 'm04_pipeline_parallel/demo.py' },
  { name: 'states', problem: '多卡重复保存参数、梯度和优化器状态造成显存浪费', equiv: '每张卡只更新自己负责的 $1/N$ 分片, 再经 all-gather 拼回, 与全量更新结果一致', file: 'm05_zero_fsdp/demo.py' },
  { name: 'precision', problem: '全精度计算占显存和带宽高, 用不上低精度矩阵乘算力', equiv: '反向前放大 loss、更新前除以同一个 scale, 保护 fp16 小梯度不下溢归零', file: 'm06_mixed_precision/demo.py' },
  { name: 'activation', problem: '深层网络保留每层的前向输入激活会占满显存', equiv: '前向只存段边界激活, 反向回退到该段时再临时重算段内前向, 梯度与全存一致', file: 'm07_activation_checkpointing/demo.py' },
  { name: 'recovery', problem: '长周期训练遇到硬件故障或维护重启时需要无缝接续', equiv: '同时恢复模型权重、优化器状态、数据游标与随机数生成器 (RNG) 状态后轨迹逐位一致', file: 'm08_checkpoint_resume/demo.py' },
]

const codeCards = [
  {
    title: '梯度累积',
    tag: 'mean reduction',
    desc: '每个 micro-batch 的 loss 在内部已经按自身样本数取过平均。累加梯度时必须乘上样本占比 len(xb) / len(x), 才能还原完整 batch 的平均梯度。',
    file: 'llm_train/m01_gradient_accumulation/demo.py',
    code: `accum_grads = zeros_like(full_grads)
for xb, yb in micros:
    loss, grads = model.loss_and_grads(xb, yb)
    add_inplace(accum_grads, grads, scale=len(xb) / len(x))

assert max_abs_diff(full_grads, accum_grads) < 1e-6`,
  },
  {
    title: 'DDP 梯度同步',
    tag: 'all-reduce',
    desc: '每个副本只用分到本地的样本分片算梯度。经 all_reduce_mean 跨卡求和取平均后, 拿到的全局梯度等价于单卡在整批样本上直接求导。',
    file: 'llm_train/m02_data_parallel/demo.py',
    code: `local_grads = []
for rank, replica in enumerate(replicas):
    xb = split(x, world_size)[rank]
    _, grads = replica.loss_and_grads(xb, yb)
    local_grads.append(grads)

synced = all_reduce_mean(local_grads)
replica.apply_grads(synced, lr=0.1)`,
  },
  {
    title: '张量并行',
    tag: 'Megatron pattern',
    desc: '第一层权重 W1 按列切分, 激活函数在各卡本地独立完成; 第二层权重 W2 按行切分产出部分和。前向末尾通过一次 all_reduce_sum 汇总并加上偏置 b2。',
    file: 'llm_train/m03_tensor_parallel/demo.py',
    code: `W1_shards = split(W1, world, axis=1)
W2_shards = split(W2, world, axis=0)

h_shards = [relu(x @ W1_s) for W1_s in W1_shards]
partial  = [h @ W2_s for h, W2_s in zip(h_shards, W2_shards)]
tp_out   = all_reduce_sum(partial)[0] + b2`,
  },
  {
    title: 'ZeRO / FSDP',
    tag: 'state sharding',
    desc: '各卡梯度经 reduce_scatter_sum 求和并切分后, 每个 rank 只更新自己负责的参数分片。需要完整权重时再通过 all_gather 拼接, 结果与单卡更新一致。',
    file: 'llm_train/m05_zero_fsdp/demo.py',
    code: `grad_shards  = reduce_scatter_sum(grad_per_rank, axis=0)
param_shards = split(param, world, axis=0)
updated      = [p - lr * g for p, g in zip(param_shards, grad_shards)]

gathered = all_gather(updated, axis=0)[0]
assert allclose(dense_updated, gathered)`,
  },
]

const basicLoop = `x, y = get_batch(...)
logits, cache = transformer_forward(W, x)
loss, dlogits = cross_entropy_forward_backward(logits, y)
grads = transformer_backward(dlogits, cache)
W, opt_state = adam_step(W, grads, opt_state, lr=LR)`

const distributedLoop = `x_ranks = split(x, world)
for rank in ranks:
    for xb, yb in micro_batches(rank):
        loss, grads = replica.loss_and_grads(xb, yb)
        accum += unscale(scale(grads)) * micro_weight

synced = all_reduce_mean(local_grads)
clipped = clip_by_global_norm(synced)
zero_style_sgd_step(replica0, clipped)
broadcast_params_to_replicas()`

const loopMap = [
  { simple: 'get_batch', full: '全局 batch 先按数据并行 rank 切分样本子集, 单个 rank 内再进一步拆分为多个 micro-batch', why: '兼顾多卡并行吞吐与单卡前向激活峰值显存控制' },
  { simple: 'backward', full: '各 micro-batch 反向求导并在本地加权累积后, 执行跨卡 all-reduce 求均值或 reduce-scatter 聚合分片', why: '在减少跨卡通信频次的同时保证所有设备获得一致的全局更新方向' },
  { simple: 'optimizer.step', full: '依次执行梯度反缩放 (unscale)、全局范数裁剪 (clip) 与 ZeRO 分片参数更新并广播同步', why: '消除损失缩放因子、抑制梯度爆炸并分摊优化器状态显存开销' },
  { simple: 'checkpoint', full: '同步持久化当前训练步数 step、模型权重、优化器动量、数据读取游标与随机数生成器 (RNG) 状态', why: '保证长周期训练发生中断后可精确恢复且后续训练轨迹与未中断基线一致' },
]
</script>

<style scoped>
table.train-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
table.train-table th {
  text-align: left;
  padding: 12px 14px;
  background: var(--bg-elev);
  color: var(--text-muted);
  font-size: 11px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.7px;
  border-bottom: 1px solid var(--border-strong);
}
table.train-table td {
  padding: 10px 14px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
table.train-table .axis {
  color: var(--text);
  font-weight: 600;
  white-space: nowrap;
}
table.train-table .small {
  color: var(--text-muted);
  font-size: 12px;
}
.hint {
  margin-top: 10px;
  font-size: 12px;
  color: var(--text-dim);
  line-height: 1.6;
}
.compare-card {
  margin-top: 16px;
  padding: 0;
  overflow-x: auto;
}
</style>
