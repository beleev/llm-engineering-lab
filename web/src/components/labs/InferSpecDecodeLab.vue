<!--
  投机解码实验台 (对应 llm_infer/m07_speculative_decoding/speculative.py)。
  一件事: 每次 target 调用的期望产出 (1−α^(K+1))/(1−α) —— K 再大也被 1/(1−α) 封顶, draft 不是免费的。
-->
<template>
  <LabFrame
    title="投机解码 — 小模型连猜 K 个, 大模型一次验完, 看每次调用能多出几个 token"
    sub="- 模拟什么: 给定单步草稿接受率 $\alpha$ 与单步草稿相对耗时 $c$, 计算链式投机解码随草稿步长 $K$ 变化的期望产出与端到端加速比, 并逐步回放「draft 连猜 → target 一次验证 → 截断接受或纠错」状态机。
    - 图上是什么: 上方为随草稿长度 $K$ 变化的收益曲线 (大圆点为当前 $K$), 下方为单轮并行验证槽位:
      - 紫色实线与黄色虚线: 紫色实线为单次 target 调用的期望产出 $E = (1 - \alpha^{K+1}) / (1 - \alpha)$; 黄色虚线为 $K \to \infty$ 的渐近上限 $1 / (1 - \alpha)$。
      - 绿色虚线与实心点: 计入草稿串行开销后的端到端加速比 $E / (1 + K \cdot c)$, 绿色实心圆点标出加速比最高的步长 $K$。
      - 下方验证槽位: d1..dK 为草稿候选; 验证后 ✓ 表示接受, ✗→t 表示首个被拒并由 target 直接替换纠错的位置, — 表示连带作废的后续草稿; 全接受时第 $K+1$ 格产出 bonus token。
    - 可以做什么: 调节三个参数并回放单轮验证:
      - 拖动「draft 长度 K」(或直接拖动曲线上的圆点)、「每 token 接受率 α」与「draft 成本 c」滑杆。
      - 点击「换一组随机数」重抽各轮接受序列, 用播放器分三阶段查看每轮验证结果。
    - 应该看到: 接受率 $\alpha$ 较低时期望产出曲线很快走平; 当草稿成本 $c > 0$ 时, 盲目拉长 $K$ 会让加速比越过峰值后回落甚至跌破 1× (低于 1× 时显示为红色)。
      右侧并列对比解析公式值与 20000 轮随机模拟均值, 两者误差在 0.05 以内时显示为绿色。"
    module="llm_infer/m07"
    run="python -m llm_infer.m07_speculative_decoding.demo"
    :challenge="{
      ask: '当单步接受率 $\\alpha = 0.6$ 时, 把草稿长度 $K$ 从 4 拖到 10 (猜测步数增加一倍多), 单轮期望产出 token 数增加了多少?',
      answer: '结论: 仅从 2.31 微增至 2.49, 多猜 6 步只换来 0.18 个额外 token。\n原因来自两方面:\n- 链式截断的指数衰减: 代入 $E = (1 - 0.6^{K+1}) / (1 - 0.6)$, $K = 4$ 时已达 2.31, 接近无穷步长的理论上限 $1/(1-\\alpha) = 2.50$。\n  链式验证一旦在某步被拒, 后续草稿全部作废; 第 $i$ 个草稿位置能存活的概率按 $\\alpha^i$ 衰减 ($0.6^5 \\approx 0.08$), 第 5 步之后的猜测绝大多数都会被丢弃。\n- 草稿模型自身的串行耗时: 把「draft 成本 c」拖到 0.2 时, 单轮总耗时为 $1 + 0.2K$ 倍单步 target 时间。\n  综合加速比 $E / (1 + K \\cdot c)$ 在 $K = 2$ 时就达到峰值 1.40×, 继续增大 $K$ 反而拖慢端到端速度。\n注意: 即使草稿模型极差 ($\\alpha \\approx 0.1$), 也只会让解码变慢, 绝不会降低生成质量。\n贪心模式下只接受与 target argmax 一致的候选; 随机采样下按 $\\min(1, p/q)$ 接受并在拒绝处从正残差 $\\max(0, p - q)$ 重采, 合并后的边缘分布严格等于 target 分布 $p$。',
    }"
  >
    <template #controls>
      <LabSlider v-model="K" label="draft 长度 K" :min="1" :max="10" />
      <LabSlider v-model="alpha" label="每 token 接受率 α" :min="0" :max="0.95" :step="0.05" :format="(t) => t.toFixed(2)" />
      <LabSlider v-model="cost" label="draft 成本 c (÷target)" :min="0" :max="0.5" :step="0.01" :format="(t) => t.toFixed(2)" />
      <div class="row">
        <button type="button" @click="seed++">换一组随机数</button>
        <StepPlayer :stepper="stepper" :label="`第 ${cur.round + 1} 轮 · ${PHASES[cur.phase]}`" />
      </div>
    </template>

    <svg ref="svg" viewBox="0 0 520 210" role="group" aria-label="每次 target 调用的期望产出与加速比随 draft 长度 K 的变化">
      <line x1="40" x2="510" y1="180" y2="180" class="axis" /><line x1="40" x2="40" y1="10" y2="180" class="axis" />
      <text v-for="k in 10" :key="k" :x="sx(k)" y="196" class="tick">{{ k }}</text>
      <text v-for="v in yTicks" :key="`y${v}`" x="34" :y="sy(v) + 3" class="tick end">{{ v }}</text>
      <text x="505" y="206" class="tick end">draft 长度 K</text>
      <line x1="40" x2="510" :y1="sy(1)" :y2="sy(1)" class="base" />
      <line v-if="cap <= yMax" x1="40" x2="510" :y1="sy(cap)" :y2="sy(cap)" class="cap" />
      <text x="508" :y="(cap <= yMax ? sy(cap) : 10) + 11" class="tick end warn">上限 1/(1−α) = {{ cap.toFixed(2) }}{{ cap > yMax ? ' (图外)' : '' }}</text>
      <polyline :points="pts(E)" class="curve e" />
      <polyline :points="pts(speed)" class="curve s" />
      <circle v-for="k in 10" :key="`d${k}`" :cx="sx(k)" :cy="sy(speed(k))" r="2.5" :class="['dot', { best: k === bestK }]" />
      <circle
        :cx="sx(K)" :cy="sy(E(K))" r="8" class="handle draggable" tabindex="0" role="slider" aria-label="当前 K 的位置: 左右拖动改变 draft 长度 K"
        :aria-valuenow="K" aria-valuemin="1" aria-valuemax="10"
        @pointerdown="start($event, { svg, onMove })"
        @keydown.left.prevent="K = clamp(K - 1, 1, 10)" @keydown.right.prevent="K = clamp(K + 1, 1, 10)"
      />
    </svg>
    <div class="legend">
      <span><i class="e" />每次 target 调用的期望产出 (token 数)</span><span><i class="s" />加速比 <Tex text="$E / (1 + K \cdot c)$" /> (算上 draft 的开销), 实心点 = 加速比最高的 <Tex text="$K$" /></span>
    </div>

    <div class="round" aria-live="polite">
      <span class="lbl mono">draft</span>
      <span v-for="(c, i) in slots" :key="i" class="cell" :class="c.cls" :title="c.tip">{{ c.text }}</span>
      <span class="msg">{{ msg }}</span>
    </div>

    <template #stats>
      <div class="kv"><span>每次 target 调用的期望产出: 公式 / 模拟 {{ ROUNDS }} 轮的均值</span><b :class="Math.abs(sim.mean - E(K)) < 0.05 ? 'good' : 'bad'">{{ E(K).toFixed(2) }} / {{ sim.mean.toFixed(2) }}</b></div>
      <div class="kv"><span>加速比 <Tex text="$E/(1+K \cdot c)$" /> (相对普通 decode, 算上 draft 开销)</span><b :class="speed(K) > 1 ? 'good' : 'bad'">{{ speed(K).toFixed(2) }}×</b></div>
      <div class="kv"><span>省掉的 target 调用 (<Tex text="$1 - 1/E$" />)</span><b>{{ ((1 - 1 / E(K)) * 100).toFixed(0) }}%</b></div>
      <div class="kv"><span>回放至今: 产出的 token / target 调用次数</span><b>{{ soFar.tokens }} / {{ soFar.calls }}</b></div>
      <div class="lab-note">
        <p>每轮产出恒等于「接受数 <Tex text="$n + 1$" />」: 被拒时由 target 在拒绝位置给出 1 个纠错 token, 全接受时由第 <Tex text="$K+1$" /> 个槽位给出 1 个 bonus token。</p>
        <p>因此最坏情况也和普通 decode 一样每次 target 调用产出 1 个 token, 只是额外付出了 <Tex text="$K$" /> 次 draft 推理开销 (加速比小于 1)。</p>
        <p>公式推导: 第 <Tex text="$i$" /> 个草稿被接受要求前 <Tex text="$i$" /> 个全过, 概率为 <Tex text="$\alpha^i$" />; 对 <Tex text="$i = 0 \dots K$" /> 求和即得 <Tex text="$E$" />。当前参数下最优步长为 <Tex text="$K$" /> = {{ bestK }}。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import StepPlayer from '@/components/lab/StepPlayer.vue'
import { useStepper } from '@/composables/useStepper.js'
import { useDrag } from '@/composables/useDrag.js'
import { argmax, clamp, mulberry32, range } from '@/utils/labmath.js'

const ROUNDS = 20000, SHOWN = 12, PHASES = ['draft 连猜', 'target 一次验证', '接受 / 纠错']
const K = ref(4), alpha = ref(0.7), cost = ref(0.1), seed = ref(1)
const svg = ref(null)
const { start } = useDrag()

// ★ 第一个拒绝之前的都接受: P(n ≥ i) = α^i → E[n+1] = Σ_{i=0..K} α^i = (1−α^(K+1))/(1−α)
const E = (k) => (alpha.value === 0 ? 1 : (1 - alpha.value ** (k + 1)) / (1 - alpha.value))
const speed = (k) => E(k) / (1 + k * cost.value)     // 一轮耗时 = 1 次 target + K 次 draft
const cap = computed(() => 1 / (1 - alpha.value))
const bestK = computed(() => argmax(range(10).map((i) => speed(i + 1))) + 1)

// 模拟: 每个槽位独立以 α 接受, 遇到第一个拒绝就停 (与 accept_greedy / accept_sampling 的循环同构)
const sim = computed(() => {
  const rand = mulberry32(seed.value * 7919 + 13)
  const accepts = []
  let total = 0
  for (let r = 0; r < ROUNDS; r++) {
    let n = 0
    while (n < K.value && rand() < alpha.value) n++
    total += n + 1
    if (r < SHOWN) accepts.push(n)
  }
  return { mean: total / ROUNDS, accepts }
})

const yMax = computed(() => Math.max(2, E(10) * 1.2))
const yTicks = computed(() => { const s = yMax.value > 6 ? 2 : 1; return range(Math.floor(yMax.value / s) + 1).map((i) => i * s) })
const sx = (k) => 40 + (k - 1) * (470 / 9)
const sy = (v) => 180 - (clamp(v, 0, yMax.value) / yMax.value) * 170
const pts = (f) => range(10).map((i) => `${sx(i + 1)},${sy(f(i + 1))}`).join(' ')
const onMove = ({ x }) => { K.value = clamp(Math.round((x - 40) / (470 / 9)) + 1, 1, 10) }

const stepper = useStepper(() => SHOWN * 3, { interval: 700 })
const cur = computed(() => ({ round: Math.floor(stepper.step.value / 3), phase: stepper.step.value % 3 }))
watch([K, alpha, seed], () => stepper.reset())

const slots = computed(() => {
  const n = sim.value.accepts[cur.value.round], ph = cur.value.phase, all = n === K.value
  const cells = range(K.value).map((i) => {
    if (ph === 0) return { text: `d${i + 1}`, cls: 'on', tip: 'draft 猜的 token' }
    if (ph === 1) return { text: `d${i + 1}`, cls: 'hot', tip: 'target 同一次 forward 里验证' }
    if (i < n) return { text: '✓', cls: 'ok', tip: '与 target 一致, 接受' }
    if (i === n) return { text: '✗→t', cls: 'bad', tip: '第一个拒绝: 换成 target 的纠错 token' }
    return { text: '—', cls: 'dim', tip: '前面已拒绝, 作废 (KV 被 truncate 回滚)' }
  })
  cells.push(ph === 0 ? { text: '', cls: 'dim', tip: '第 K+1 个槽位' }
    : ph === 1 ? { text: '+1', cls: 'hot', tip: '第 K+1 个槽位也一起算' }
      : { text: all ? 'bonus' : '—', cls: all ? 'ok' : 'dim', tip: all ? '全部接受: 额外产出 1 个' : '用不上' })
  return cells
})
const msg = computed(() => {
  const n = sim.value.accepts[cur.value.round]
  if (cur.value.phase === 0) return `draft 自回归 ${K.value} 步 (成本 ${K.value}×c)`
  if (cur.value.phase === 1) return `target 1 次 forward 验 ${K.value + 1} 个槽位`
  return `接受 ${n} 个 + ${n === K.value ? 'bonus' : '纠错'} 1 个 = 本轮 ${n + 1} 个 token`
})
const soFar = computed(() => {
  const done = cur.value.round + (cur.value.phase === 2 ? 1 : 0)
  return { calls: done, tokens: sim.value.accepts.slice(0, done).reduce((a, n) => a + n + 1, 0) }
})
</script>

<style scoped>
/* 窄屏: 保住可读的最小宽度, 由 .lab-viz 横向滚动; 只有 .draggable 把手拦截触摸 */
svg { min-width: 460px; touch-action: pan-x pan-y; }
.axis { stroke: var(--border-strong); stroke-width: 1; }
.base { stroke: var(--text-dim); stroke-dasharray: 2 4; }
.cap { stroke: var(--warn); stroke-dasharray: 5 4; }
.tick { font-size: 10px; fill: var(--text-dim); text-anchor: middle; }
.tick.end { text-anchor: end; }
.tick.warn { fill: var(--warn); }
.curve { fill: none; stroke-width: 2; }
.curve.e { stroke: var(--accent); }
.curve.s { stroke: var(--left); stroke-dasharray: 4 3; }
.dot { fill: var(--bg-elev); stroke: var(--left); }
.dot.best { fill: var(--left); }
.handle { fill: var(--accent); stroke: var(--bg); stroke-width: 2; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 11px; color: var(--text-muted); margin: 6px 0 12px; }
.legend i { display: inline-block; width: 14px; height: 3px; margin-right: 5px; vertical-align: middle; }
.legend i.e { background: var(--accent); } .legend i.s { background: var(--left); }
.round { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.round .cell { min-width: 40px; height: 26px; }
.round .lbl { font-size: 11px; color: var(--text-dim); margin-right: 4px; }
.round .msg { font-size: 12px; color: var(--text-muted); margin-left: 8px; }
</style>
