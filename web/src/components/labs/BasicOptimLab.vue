<!--
  优化器轨迹实验台 (对应 llm_basic/optim.py:adam_step)。
  病态二次损失 f = ½(x² + κ·y²): y 方向陡, x 方向平。同一个 lr 下看 SGD / 动量 / Adam 怎么走。
-->
<template>
  <LabFrame
    title="优化器轨迹 — 同一个学习率, SGD / 动量 / Adam 三种走法"
    sub="- 模拟什么: 在病态二次损失曲面 $f = \tfrac{1}{2}(x^2 + \kappa y^2)$ 上同场对比 SGD、动量法与 Adam 迭代 80 步的参数轨迹。
  这里 $y$ 方向的曲率是 $x$ 方向的 $\kappa$ 倍, 用来对应 Transformer 不同层之间悬殊的梯度尺度。
- 图上是什么: 扁长同心椭圆表示损失等高线, 全局极小值位于中心 $(0, 0)$:
  - 蓝色大圆点: 可拖拽的初始参数坐标。
  - 红 / 橙 / 绿三条折线: 分别对应 SGD、动量法与 Adam 从同一起点走出的 80 步轨迹。
- 可以做什么: 动手试三件事:
  - 拖动「学习率 lr」与「条件数 κ」, 观察右侧两条理论稳定上限 ($2/\kappa$ 与 $2(1+\beta)/\kappa$) 何时由绿变红、哪条轨迹率先发散。
  - 拖动「动量 β」或图上的蓝色起点, 对比动量超调折返与 Adam 沿对角线推进的轨迹差异。
  - 使用播放条单步回放或拖动时间轴, 查看每一步各优化器的落点与实时 loss。
- 应该看到: 默认 $\mathrm{lr} = 0.04$、$\kappa = 20$ 时, SGD 在陡峭的 $y$ 方向来回震荡、在平缓的 $x$ 方向推进缓慢; 动量法收敛更快但越过谷底后会超调折返。
  只有 Adam 在两个坐标轴上的单步位移幅度基本一致, 不受曲率比 $\kappa$ 制约, 直接朝中心极小值收敛。"
    module="llm_basic/optim.py"
    run="python llm_basic/optim.py"
    :challenge="{
      ask: '先把条件数 κ 拖到 40、学习率 lr 拖到 0.06, 判断三种优化器中哪一个会最先发散?\n再把 lr 调回 0.04, 此时哪一个在平缓的 x 方向收敛最慢?',
      answer: '结论: $\\mathrm{lr} = 0.06$ 时 SGD 最先发散; 调回 $\\mathrm{lr} = 0.04$ 后, 在平缓的 $x$ 方向收敛最慢的同样是 SGD。\n对比三种更新规则在 $\\kappa = 40$ 下的表现:\n- SGD: 在 $y$ 方向每步把坐标乘以 $(1 - \\mathrm{lr}\\cdot\\kappa)$。\n  当 $\\mathrm{lr} \\gt 2/\\kappa = 0.05$ 时缩放因子绝对值大于 1 ($\\mathrm{lr} = 0.06$ 时为 $-1.4$), 每步跨过谷底跳向更远的另一侧, 振幅逐轮放大直至发散。\n- 动量法: 稳定上限为 $2(1+\\beta)/\\kappa$, 在 $\\beta = 0.8$ 时上限提高到 0.09, 因此在 $\\mathrm{lr} = 0.06$ 下仍能保持稳定。\n- Adam: 单步更新量约为 $\\mathrm{lr}\\cdot\\hat{m}/\\sqrt{\\hat{v}}$, 分子与分母同量级, 单步位移幅度稳定在 lr 附近而与局部曲率无关, 不会因 $\\kappa$ 增大而发散 (只会在极小值附近以约 lr 的幅度轻微摆动)。\n把 lr 调回 0.04 后, SGD 在 $x$ 方向每步仅将坐标乘以 $1 - \\mathrm{lr} = 0.96$, 迭代 80 步仍离中心很远。\n重点: 病态曲率下全局学习率上限被最陡方向限制在 $2/\\kappa$ 以内, 必然拖慢最平缓方向; Adam 利用 $\\sqrt{\\hat{v}}$ 逐坐标归一化步长, 才让高曲率与低曲率方向同步推进收敛。',
    }"
  >
    <template #controls>
      <LabSlider v-model="lr" label="学习率 lr (每步迈多远)" :min="0.01" :max="0.4" :step="0.01" :format="(t) => t.toFixed(2)" />
      <LabSlider v-model="beta" label="动量 β (对历史梯度的记忆, 也是 Adam 的 β₁)" :min="0" :max="0.99" :step="0.01" :format="(t) => t.toFixed(2)" />
      <LabSlider v-model="kappa" label="条件数 κ (y 方向比 x 方向陡几倍)" :min="1" :max="50" />
      <StepPlayer :stepper="stepper" :label="`第 ${stepper.step.value} 步`" />
    </template>

    <svg ref="svg" viewBox="-3.2 -2.1 6.4 4.2" role="group" aria-label="损失等高线与优化轨迹">
      <ellipse v-for="c in LEVELS" :key="c" cx="0" cy="0" :rx="Math.sqrt(2 * c)" :ry="Math.sqrt(2 * c / kappa)" class="contour" />
      <line x1="-3.2" x2="3.2" y1="0" y2="0" class="axis" /><line y1="-2.1" y2="2.1" x1="0" x2="0" class="axis" />
      <g v-for="o in OPTS" :key="o.id">
        <polyline :points="poly(o.id)" class="path" :style="{ stroke: o.color }" />
        <circle :cx="at(o.id)[0]" :cy="-at(o.id)[1]" r="0.07" :style="{ fill: o.color }" />
      </g>
      <circle
        :cx="x0" :cy="-y0" r="0.13" class="start draggable" tabindex="0" role="slider" aria-label="拖动起点"
        :aria-valuetext="`${x0.toFixed(1)}, ${y0.toFixed(1)}`"
        @pointerdown="start($event, { svg, onMove })"
        @keydown.left="x0 = clamp(x0 - 0.1, -3, 3)" @keydown.right="x0 = clamp(x0 + 0.1, -3, 3)"
        @keydown.up.prevent="y0 = clamp(y0 + 0.1, -2, 2)" @keydown.down.prevent="y0 = clamp(y0 - 0.1, -2, 2)"
      />
    </svg>
    <div class="legend">
      <span v-for="o in OPTS" :key="o.id"><i :style="{ background: o.color }" />{{ o.label }}</span>
      <span><i class="s" />起点 (可拖)</span>
    </div>

    <template #stats>
      <div v-for="o in OPTS" :key="o.id" class="kv">
        <span>{{ o.label }} 走到这一步时的 loss</span>
        <b :class="lossAt(o.id) < 1e-3 ? 'good' : lossAt(o.id) > f0 ? 'bad' : ''">{{ fmt(lossAt(o.id)) }}</b>
      </div>
      <div class="kv"><span><Tex text="SGD 不发散的 lr 上限 $2/\kappa$" /></span><b :class="lr < 2 / kappa ? 'good' : 'bad'">{{ (2 / kappa).toFixed(3) }}</b></div>
      <div class="kv"><span><Tex text="动量不发散的 lr 上限 $2(1+\beta)/\kappa$" /></span><b :class="lr < 2 * (1 + beta) / kappa ? 'good' : 'bad'">{{ (2 * (1 + beta) / kappa).toFixed(3) }}</b></div>
      <div class="lab-note">
        <p>
          SGD 每一步把坐标:
        </p>
        <ul class="pts">
          <li>在 <Tex text="$y$ 方向每步乘以 $(1 - \mathrm{lr}\cdot\kappa)$" /> = {{ (1 - lr * kappa).toFixed(2) }}。绝对值超过 1 就发散 (每步跳到更远的另一侧)。</li>
          <li>在 <Tex text="$x$ 方向每步乘以 $(1 - \mathrm{lr})$" /> = {{ (1 - lr).toFixed(2) }}。接近 1 就几乎不动。</li>
        </ul>
        <p>单一全局学习率 lr 无法同时兼顾曲率悬殊的两个方向。</p>
        <p>Adam 将各坐标的更新步长除以该坐标历史梯度幅值的滑动平均, 使高曲率与低曲率方向的单步有效位移均稳定在 lr 量级, 从而在单一全局 lr 下同步推进两个方向的收敛。</p>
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
import { clamp } from '@/utils/labmath.js'

const N = 80, LEVELS = [0.05, 0.25, 0.75, 1.5, 3, 5]
const OPTS = [
  { id: 'sgd', label: 'SGD', color: 'var(--danger)' },
  { id: 'mom', label: '动量', color: 'var(--eye)' },
  { id: 'adam', label: 'Adam', color: 'var(--left)' },
]
const lr = ref(0.04), beta = ref(0.8), kappa = ref(20), x0 = ref(-2.6), y0 = ref(1.4)
const svg = ref(null)
const { start } = useDrag()
const onMove = ({ x, y }) => { x0.value = clamp(x, -3, 3); y0.value = clamp(-y, -2, 2) }

const f = ([x, y]) => 0.5 * (x * x + kappa.value * y * y)
const grad = ([x, y]) => [x, kappa.value * y]

const paths = computed(() => {
  const a = lr.value, b1 = beta.value, b2 = 0.999, eps = 1e-8
  const out = { sgd: [], mom: [], adam: [] }
  let w = [x0.value, y0.value]
  for (let t = 0; t <= N; t++) { out.sgd.push(w); const g = grad(w); w = [w[0] - a * g[0], w[1] - a * g[1]] }
  w = [x0.value, y0.value]; let v = [0, 0]
  for (let t = 0; t <= N; t++) { out.mom.push(w); const g = grad(w); v = v.map((vi, i) => b1 * vi + g[i]); w = w.map((wi, i) => wi - a * v[i]) }
  w = [x0.value, y0.value]; let m = [0, 0], s = [0, 0]
  for (let t = 1; t <= N + 1; t++) {
    out.adam.push(w); const g = grad(w)
    m = m.map((mi, i) => b1 * mi + (1 - b1) * g[i]); s = s.map((si, i) => b2 * si + (1 - b2) * g[i] * g[i])
    // ★ 偏差修正后按坐标归一化: 步长 ≈ lr, 与该方向的坡度无关
    w = w.map((wi, i) => wi - a * (m[i] / (1 - b1 ** t)) / (Math.sqrt(s[i] / (1 - b2 ** t)) + eps))
  }
  return out
})

const stepper = useStepper(() => N + 1, { interval: 120 })
watch([lr, beta, kappa, x0, y0], () => { stepper.pause(); stepper.step.value = N })
stepper.step.value = N
const at = (id) => paths.value[id][stepper.step.value] || paths.value[id][N]
// 发散时坐标会到 1e30, 画之前夹住, 否则 SVG 渲染异常
const poly = (id) => paths.value[id].slice(0, stepper.step.value + 1).map(([x, y]) => `${clamp(x, -50, 50).toFixed(3)},${clamp(-y, -50, 50).toFixed(3)}`).join(' ')
const lossAt = (id) => f(at(id))
const f0 = computed(() => f([x0.value, y0.value]))
const fmt = (t) => (t > 1e4 ? '发散' : t < 1e-3 ? t.toExponential(1) : t.toFixed(3))
</script>

<style scoped>
svg { background: var(--bg-elev); border-radius: var(--radius-sm); width: 100%; }
.contour { fill: none; stroke: var(--border-strong); stroke-width: 0.015; }
.axis { stroke: var(--border); stroke-width: 0.01; }
.path { fill: none; stroke-width: 0.03; stroke-linejoin: round; }
.start { fill: var(--accent); stroke: var(--text); stroke-width: 0.03; }
.start:focus-visible { outline: none; stroke-width: 0.07; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 8px; font-size: 12px; color: var(--text-muted); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }
.legend i.s { background: var(--accent); }
</style>
