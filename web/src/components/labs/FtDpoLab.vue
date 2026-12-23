<!--
  DPO loss 曲面实验台 (对应 llm_finetune/methods/dpo.py: DPOLoss)。
  只讲一件事: loss = -log σ(β·Δ), 它对 Δ 的梯度权重是 σ(-β·Δ) ——
  模型已经排对的偏好对几乎不产生梯度, 训练自动将梯度集中在排错的样本上。
  Δ = (log π_c − log π_r) − (log ref_c − log ref_r), 即 policy 相对 ref 的隐式奖励差。
-->
<template>
  <LabFrame
    title="DPO — 一条 logsigmoid 曲线, 看哪些偏好对还在产生梯度"
    sub="- 模拟什么: 把单条偏好对的 DPO 损失 $-\log\sigma(\beta\Delta)$ 与梯度权重 $\sigma(-\beta\Delta)$ 画在隐式奖励差 $\Delta$ 横轴上, 展示一个 batch 内 6 组偏好对如何按当前分差自动分配梯度。
  这里 $\Delta > 0$ 表示 policy 相对 ref 已把好回复排在坏回复前面, $\Delta < 0$ 表示排序颠倒。
- 图上是什么: 横轴是隐式奖励差 $\Delta$, 左侧淡红色区域对应 $\Delta < 0$ 的排错区:
  - 上方紫色曲线: 单样本损失 $-\log\sigma(\beta\Delta)$, 水平细线标出 $\Delta = 0$ 时的初始损失 $\ln 2 = 0.693$。
  - 下方橙色曲线: 该偏好对获得的梯度权重 $\sigma(-\beta\Delta)$, 取值在 0 到 1 之间。
  - 6 个带编号圆点: 当前 batch 的 6 组偏好对 (落入排对区显示为绿色, 落入排错区显示为红色), 下方垂直对应的小橙色圆点标出各自的梯度权重。
- 可以做什么: 动手试三件事:
  - 左右拖动任意带编号圆点 (或聚焦后按左右方向键) 改变该样本的 $\Delta$, 观察其损失与梯度权重的联动变化。
  - 点击「从 ref 出发」将 6 个样本重置到 $\Delta = 0$, 或点「训练中途」随机生成一组中期分布。
  - 拖动「β」滑杆 (0.05~1.00), 调节损失与梯度权重曲线进入饱和区的快慢。
- 应该看到: 样本圆点越往右移, 梯度权重越接近 0, 已拉开差距的易分样本自动淡出更新; 越靠左的红色排错样本梯度权重越接近 1, 右侧「排错样本拿走的梯度」占比明显高于它们的条数占比。"
    module="llm_finetune/methods/dpo.py"
    run="python -m llm_finetune.run_finetune.dpo.train_dpo"
    :challenge="{
      ask: '依次执行两步操作并观察:\n1. 点击「从 ref 出发」, 此时 6 个样本点的 loss 都是多少? 为什么?\n2. 把其中一个圆点拖到 $\\Delta = +8$, 再将 $\\beta$ 从 0.10 拖到 1.00: 该样本的梯度权重怎么变? 这说明 $\\beta$ 控制的是什么?',
      answer: '结论: 「从 ref 出发」时全部样本 loss 恒为 0.693; 在 $\\Delta = +8$ 处把 $\\beta$ 从 0.10 调到 1.00, 梯度权重从约 0.31 降到 0.0003, 说明 $\\beta$ 控制的是分差达到多大后停止继续推离 ref。\n- 第 0 步一致性自检: 训练起点处 policy 直接拷贝自 ref, 所有样本均满足 $\\Delta = 0$, 理论初始损失恒为 $-\\log\\sigma(0) = \\ln 2 \\approx 0.693$。\n  若实际训练第 0 步偏离 0.693, 通常说明 policy 与 ref 权重、分词或 labels 掩码未对齐。\n- 饱和速度由乘积 $\\beta\\Delta$ 决定: 同样在 $\\Delta = +8$ 处, $\\beta = 0.10$ 时 $\\sigma(-0.8) \\approx 0.31$, 优化器仍会继续推大分差; $\\beta = 1.00$ 时 $\\sigma(-8) \\approx 0.0003$, 该样本梯度几乎归零。\n- KL 约束与概率挤压风险: $\\beta$ 越大策略越紧贴 ref, $\\beta$ 越小偏离越远。\n  本仓库 train_dpo 跑 200 步实测中, 留出集偏好准确率虽从 0.965 升至 0.996, 但 $\\log\\pi(\\text{chosen})$ 从 -4.03 降至 -4.18, 贪心生成 EM 从 0.332 退化到 0.137。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" @click="deltas = deltas.map(() => 0)">从 ref 出发 (全部 Δ = 0)</button>
        <button type="button" @click="reseed">训练中途 (换一组)</button>
      </div>
      <LabSlider v-model="beta" label="β" :min="0.05" :max="1" :step="0.05" :format="(v) => v.toFixed(2)" />
    </template>

    <svg ref="svgEl" viewBox="0 0 640 330" role="group" aria-label="DPO loss 与梯度权重曲线">
      <!-- 排错区 (Δ<0) 底色 -->
      <rect :x="sx(-XM)" y="14" :width="sx(0) - sx(-XM)" height="290" fill="var(--danger)" opacity="0.06" />
      <text :x="sx(-XM) + 6" y="28" class="t" fill="var(--danger)">Δ &lt; 0: 排错了 (rejected 涨得更多)</text>
      <text :x="sx(XM) - 6" y="28" class="t" text-anchor="end" fill="var(--left)">Δ &gt; 0: 排对了</text>
      <line :x1="sx(0)" :x2="sx(0)" y1="14" y2="304" stroke="var(--border-strong)" stroke-dasharray="3 3" />

      <!-- 上: loss -->
      <path :d="lossPath" fill="none" stroke="var(--accent)" stroke-width="2" />
      <line :x1="sx(-XM)" :x2="sx(XM)" :y1="ly(Math.LN2)" :y2="ly(Math.LN2)" stroke="var(--border)" />
      <text :x="sx(XM) - 4" :y="ly(Math.LN2) - 4" class="t" text-anchor="end">ln 2 = 0.693</text>
      <text :x="sx(0) + 8" y="46" class="t" fill="var(--accent)">loss = −log σ(βΔ)</text>
      <!-- 下: 梯度权重 -->
      <path :d="wPath" fill="none" stroke="var(--eye)" stroke-width="2" />
      <line :x1="sx(-XM)" :x2="sx(XM)" :y1="wy(0)" :y2="wy(0)" stroke="var(--border)" />
      <text x="6" :y="wy(1) - 4" class="t" fill="var(--eye)">梯度权重 σ(−βΔ)</text>
      <text v-for="t in [-8, -4, 0, 4, 8]" :key="t" :x="sx(t)" y="322" class="t" text-anchor="middle">{{ t }}</text>

      <g v-for="(p, i) in pts" :key="i">
        <line :x1="sx(p.d)" :x2="sx(p.d)" :y1="ly(p.loss)" :y2="wy(p.w)" stroke="var(--text-dim)" stroke-width="0.7" />
        <circle :cx="sx(p.d)" :cy="wy(p.w)" r="5" fill="var(--eye)" />
        <!-- ★ 手放在 Δ 上: 拖动 = 这个偏好对被训练推着走 -->
        <circle
          class="draggable" :cx="sx(p.d)" :cy="ly(p.loss)" r="10"
          :fill="p.d >= 0 ? 'var(--left)' : 'var(--danger)'" stroke="var(--bg-card)" stroke-width="2"
          tabindex="0" role="slider" :aria-label="`偏好对 ${i + 1} 的 Δ`" :aria-valuenow="p.d" :aria-valuemin="-XM" :aria-valuemax="XM"
          @pointerdown="start($event, { svg: svgEl, onMove: ({ x }) => setD(i, (x - sx(0)) / SC) })"
          @keydown.right.prevent="setD(i, p.d + 0.5)" @keydown.left.prevent="setD(i, p.d - 0.5)"
        />
        <text :x="sx(p.d)" :y="ly(p.loss) + 3.5" text-anchor="middle" class="n">{{ i + 1 }}</text>
      </g>
    </svg>

    <template #stats>
      <div class="kv"><span>batch 平均 loss (6 个点的均值)</span><b>{{ meanLoss.toFixed(3) }}</b></div>
      <div class="kv"><span>偏好准确率 (Δ &gt; 0 的点占几成)</span><b :class="acc === 1 ? 'good' : ''">{{ (acc * 100).toFixed(0) }}%</b></div>
      <div class="kv"><span>排错样本拿走的梯度 (红色样本点权重占比)</span><b :class="wrongShare > 1 - acc ? 'good' : ''">{{ (wrongShare * 100).toFixed(0) }}%</b></div>
      <div class="kv"><span>最靠右的样本的权重 (还剩多少梯度)</span><b :class="minW < 0.05 ? 'good' : ''">{{ minW.toFixed(3) }}</b></div>
      <div class="lab-note">
        <p><Tex text="单样本损失对隐式奖励差的梯度为 $\partial\,\text{loss}/\partial\Delta = -\beta\cdot\sigma(-\beta\Delta)$, 单个偏好对驱动参数更新的相对权重直接对应下方橙色曲线的纵坐标高度。" /></p>
        <ul class="pts">
          <li><b>权重接近 0 的样本:</b> 等于自动退出训练。</li>
          <li><b>权重接近 1 的样本 (排得很错):</b> 以满额梯度被纠正。</li>
        </ul>
        <p>这一自适应加权机制与逻辑回归分类中「错分样本主导决策边界更新、高置信度正确样本梯度趋零」完全同构。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, mulberry32, randn, range, sum } from '@/utils/labmath.js'

const XM = 10, SC = 29, LMAX = 3.2
const sx = (d) => 320 + d * SC
const ly = (l) => 200 - Math.min(l, LMAX) / LMAX * 150     // loss 面板: y∈[50,200]
const wy = (w) => 300 - w * 70                             // 权重面板: y∈[230,300]

const beta = ref(0.3)
const seed = ref(1)
const svgEl = ref(null)
const { start } = useDrag()

const sample = (s) => { const rand = mulberry32(s * 4099); return range(6).map(() => clamp(Math.round((1.5 + randn(rand) * 4) * 2) / 2, -XM, XM)) }
const deltas = ref(sample(1))
const reseed = () => { seed.value++; deltas.value = sample(seed.value) }
const setD = (i, d) => { deltas.value = deltas.value.map((v, k) => (k === i ? clamp(Math.round(d * 10) / 10, -XM, XM) : v)) }

const sigmoid = (z) => 1 / (1 + Math.exp(-z))
const softplus = (z) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)))   // 数值稳定的 log(1+e^z)
const lossOf = (d) => softplus(-beta.value * d)            // ★ −log σ(βΔ) = softplus(−βΔ)
const wOf = (d) => sigmoid(-beta.value * d)                // ★ 梯度权重

const pts = computed(() => deltas.value.map((d) => ({ d, loss: lossOf(d), w: wOf(d) })))
const curve = (f, y) => range(101).map((k) => { const d = -XM + k * 0.2; return `${k ? 'L' : 'M'}${sx(d).toFixed(1)},${y(f(d)).toFixed(1)}` }).join(' ')
const lossPath = computed(() => curve(lossOf, ly))
const wPath = computed(() => curve(wOf, wy))

const meanLoss = computed(() => sum(pts.value.map((p) => p.loss)) / pts.value.length)
const acc = computed(() => pts.value.filter((p) => p.d > 0).length / pts.value.length)
// 排错样本分到的梯度占比。它高于排错样本的条数占比 (1 − acc), 说明梯度在往排错的样本上集中
const wrongShare = computed(() => sum(pts.value.filter((p) => p.d < 0).map((p) => p.w)) / sum(pts.value.map((p) => p.w)))
const minW = computed(() => Math.min(...pts.value.map((p) => p.w)))
</script>

<style scoped>
.t { font-size: 11px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.n { font-size: 10px; fill: var(--bg-card); font-weight: 600; pointer-events: none; }
</style>
