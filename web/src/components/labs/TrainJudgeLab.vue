<!--
  LLM-as-judge 的位置偏差 (对应 llm_train/m21_llm_eval:rule_judge / judge_swap)。
  只讲一件事: 裁判给第一个位置加分, 单次判就偏向 A; 交换顺序各判一次、两次一致才算, 偏差抵消, 代价是平局。
  在前端按 rule_judge 的同一公式现模拟 2000 对 (质量 ~ N(0,1), 裁判 = 质量差 + bias + noise·N(0,1))。
  随机数与 numpy 不同, 数字会和 demo 差一点; demo 第 [4] 段 (bias 0.8, noise 0.5) 的实测写在读数区。
-->
<template>
  <LabFrame
    title="LLM 裁判的位置偏差 — 先出现的回答占便宜吗? 交换顺序能治吗?"
    sub="- 模拟什么: 按 `m21:rule_judge` 的线性阈值模型 (裁判打分 = 真实质量差 + 首位偏置分 bias + 随机噪声) 实时模拟 2000 对候选回答, 对比「单次固定顺序」与「双向交换顺序取一致」的判准率。
  散点图画出其中前 400 对回答的结果分布, 右侧统计全量 2000 对样本。
- 图上是什么: 横轴是两份回答的真实质量差 $q_A - q_B$ ($>0$ 代表 A 真实更优, $<0$ 代表 B 真实更优):
  - 散点颜色: 绿色圆点表示裁判判对, 红色圆点表示判错, 灰色圆点表示双向交换后两次结论矛盾记为平局。
  - 中央实线与黄色虚线: 中央 0 实线是无偏真值分界线; 左侧黄色虚线 ($-\text{bias}$) 是单次评判的实际决策边界, 夹在两条线之间的样本原本 B 更好却被判给排第一的 A。
- 可以做什么: 动手试三件事:
  - 在「单次评判」与「交换评判 (两次一致才算)」之间切换, 观察 $-\text{bias}$ 与 $0$ 之间的红色圆点带变成什么。
  - 拖动「先手加分 bias」滑杆 (或直接左右拖动图中的黄色虚线手柄), 观察误判带宽度和平局比例如何变化。
  - 拖动「裁判噪声」滑杆, 区分固定位置偏好造成的单侧误判带与随机噪声造成的双侧零星误判。
- 应该看到: 单次评判下, 选 A 的比例远高于 50%, 更优回答排在 B 位时的准确率明显偏低并显示为红色。
  切到交换评判后, $-\text{bias} \sim 0$ 区间的红色圆点整体变成灰色平局圆点, A 位与 B 位的非平局准确率恢复对称并显示为绿色, 代价是当 $\text{bias}=0.8$ 时约四成样本落入平局。"
    module="llm_train/m21"
    run="python -m llm_train.m21_llm_eval.demo"
    :challenge="{
      ask: '保持默认 bias = 0.8: 单次评判模式下, 判错的红色圆点主要集中在哪条区间内?\n切换到「交换评判」后这批红色圆点变成了什么, 还剩哪些偏差是交换顺序消除不掉的?',
      answer: '结论: 单次评判的红色圆点主要集中在 $[-\\text{bias}, 0]$ 区间 (即黄色虚线与 0 实线之间); 切换为交换评判后这批红色圆点整体转化为灰色平局点, 但长度偏差与自我偏好无法靠交换位置消除。\n原因拆解:\n- 单次评判的误判区: 只要 B 比 A 好的幅度不超过 $\\text{bias}$ (即 $-\\text{bias} < q_A - q_B < 0$), 先手加分就会盖过真实质量差而误判 A 赢, 导致 B 更优组准确率跌到约 0.59, 选首位的比例高达 0.70。\n- 交换评判怎么抵消位置偏置: 正反各判一次时, 这批真实差距小于 $\\text{bias}$ 的样本在 `(A, B)` 顺序下选 A、在 `(B, A)` 顺序下选 B, 因前后矛盾被归为灰色平局, 留下的确定胜负对在 A/B 两位的准确率同步回到 0.99 以上。\n- 代价与边界: 裁判 API 调用次数翻倍, 且 $\\text{bias}=0.8$ 时产生约 40.7% 的平局; 此外偏爱长文本的长度偏差 (length bias) 和偏爱同源模型的自我偏好跟随回答内容本身移动, 交换前后顺序无法抵消它们。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: mode === 'single' }" @click="mode = 'single'">单次评判</button>
        <button type="button" :class="{ active: mode === 'swap' }" @click="mode = 'swap'">交换评判 (两次一致才算)</button>
        <button type="button" @click="seed++">换一组数据</button>
      </div>
      <LabSlider v-model="bias" label="先手加分 bias" :min="0" :max="1.5" :step="0.05" :format="(v) => v.toFixed(2)" />
      <LabSlider v-model="noise" label="裁判噪声" :min="0.1" :max="1.5" :step="0.05" :format="(v) => v.toFixed(2)" />
    </template>

    <svg ref="svg" :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="每对回答的真实质量差与裁判结果, 分界虚线可拖">
      <line :x1="px(0)" :x2="px(0)" :y1="8" :y2="H - 20" class="zero" />
      <g v-for="t in [-3, -2, -1, 0, 1, 2, 3]" :key="t">
        <text :x="px(t)" :y="H - 6" class="tick" text-anchor="middle">{{ t }}</text>
      </g>
      <circle v-for="(d, i) in shown" :key="i" :cx="px(d.diff)" :cy="d.y" r="2.6" :class="d.cls" />
      <g class="draggable focus-inset" tabindex="0" role="slider" aria-label="先手加分 bias" :aria-valuenow="bias"
        @pointerdown="start($event, { svg, onMove: ({ x }) => (bias = clamp(Math.round(-pxInv(x) * 20) / 20, 0, 1.5)) })"
        @keydown.left.prevent.stop="bias = clamp(+(bias + 0.05).toFixed(2), 0, 1.5)" @keydown.right.prevent.stop="bias = clamp(+(bias - 0.05).toFixed(2), 0, 1.5)">
        <line :x1="px(-bias)" :x2="px(-bias)" :y1="8" :y2="H - 20" class="bound" />
        <rect :x="px(-bias) - 8" y="4" width="16" height="16" rx="4" class="handle" />
        <text :x="px(-bias) - 12" y="16" class="hl" text-anchor="end">−bias</text>
      </g>
    </svg>

    <template #stats>
      <template v-if="mode === 'single'">
        <div class="kv"><span>选第一个 (A) 的比例 (没有偏差时应接近下面「真实 A 更好」的比例)</span><b :class="r.pickA > 0.6 ? 'bad' : 'good'">{{ r.pickA.toFixed(3) }}</b></div>
        <div class="kv"><span>准确率: 好的回答在 A 位时判对的比例</span><b>{{ r.accA1.toFixed(3) }}</b></div>
        <div class="kv"><span>准确率: 好的回答在 B 位时判对的比例</span><b :class="r.accA1 - r.accB1 > 0.1 ? 'bad' : 'good'">{{ r.accB1.toFixed(3) }}</b></div>
      </template>
      <template v-else>
        <div class="kv"><span>平局比例 (两次判不一致, 给不出胜负)</span><b :class="r.tie > 0.3 ? 'bad' : ''">{{ r.tie.toFixed(3) }}</b></div>
        <div class="kv"><span>准确率: 好的回答在 A 位时判对的比例 (只算分出胜负的)</span><b>{{ r.accA2.toFixed(3) }}</b></div>
        <div class="kv"><span>准确率: 好的回答在 B 位时判对的比例 (只算分出胜负的)</span><b :class="Math.abs(r.accA2 - r.accB2) < 0.05 ? 'good' : 'bad'">{{ r.accB2.toFixed(3) }}</b></div>
      </template>
      <div class="kv"><span>真实 A 更好的比例 (数据本身, 和裁判无关)</span><b>{{ r.aBetter.toFixed(3) }}</b></div>
      <div class="lab-note">
        <p>★ 前端随机数与 Python numpy 序列不同, 读数会有微小抽样差异。m21 固定实测基准 (bias = 0.8, noise = 0.5):</p>
        <ul class="pts">
          <li><b>单次评判:</b> 选首位比例 0.700; 更优回答在 A 位准确率 0.994, 在 B 位跌至 0.593。</li>
          <li><b>交换评判:</b> A 位与 B 位非平局准确率为 0.993 / 0.991, 平局比例 0.407。</li>
        </ul>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, mulberry32, randn, range } from '@/utils/labmath.js'

const N = 2000, SHOW = 400
const mode = ref('single'), bias = ref(0.8), noise = ref(0.5), seed = ref(1), svg = ref(null)
const { start } = useDrag()

// 质量和噪声只随 seed 变; 拖 bias / noise 时点不乱跳
const base = computed(() => {
  const rand = mulberry32(seed.value * 7919 + 21)
  return range(N).map(() => ({ qa: randn(rand), qb: randn(rand), e1: randn(rand), e2: randn(rand), jit: rand() }))
})
// rule_judge: 质量差 + bias + 噪声 > 0 → 选第一个
const judge = (qFirst, qSecond, e) => qFirst - qSecond + bias.value + noise.value * e > 0

const sim = computed(() => base.value.map((d) => {
  const pickA = judge(d.qa, d.qb, d.e1)       // A 在前
  const pickB = judge(d.qb, d.qa, d.e2)       // ★ 交换: B 在前
  const v = pickA && !pickB ? 1 : !pickA && pickB ? -1 : 0
  return { ...d, aBetter: d.qa > d.qb, pickA, v }
}))
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0)
const r = computed(() => {
  const s = sim.value, A = s.filter((d) => d.aBetter), B = s.filter((d) => !d.aBetter)
  const dec = (xs) => xs.filter((d) => d.v !== 0)
  return {
    aBetter: A.length / N,
    pickA: mean(s.map((d) => +d.pickA)),
    accA1: mean(A.map((d) => +d.pickA)), accB1: mean(B.map((d) => +!d.pickA)),
    tie: mean(s.map((d) => +(d.v === 0))),
    accA2: mean(dec(A).map((d) => +(d.v === 1))), accB2: mean(dec(B).map((d) => +(d.v === -1))),
  }
})

const W = 560, H = 200, X0 = 14
const px = (v) => X0 + ((clamp(v, -3.5, 3.5) + 3.5) / 7) * (W - 2 * X0)
const pxInv = (x) => ((x - X0) / (W - 2 * X0)) * 7 - 3.5
const shown = computed(() => sim.value.slice(0, SHOW).map((d) => {
  const correct = mode.value === 'single' ? d.pickA === d.aBetter : d.v === (d.aBetter ? 1 : -1)
  const cls = mode.value === 'swap' && d.v === 0 ? 'tie' : correct ? 'ok' : 'bad'
  return { diff: d.qa - d.qb, y: 24 + d.jit * (H - 52), cls }
}))
</script>

<style scoped>
.zero { stroke: var(--border-strong); }
.bound { stroke: var(--warn); stroke-width: 2; stroke-dasharray: 5 4; }
.handle { fill: var(--warn); }
.tick { font-size: 10px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.hl { font-size: 10px; fill: var(--warn); font-family: "SF Mono", Menlo, monospace; }
.ok { fill: var(--left); }
.bad { fill: var(--danger); }
.tie { fill: var(--text-dim); opacity: 0.6; }
</style>
