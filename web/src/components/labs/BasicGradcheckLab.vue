<!--
  gradcheck ε 实验台 (对应 llm_basic/gradcheck.py:numeric_grad)。
  只讲一件事: 数值梯度的误差是 U 形的 —— ε 太大截断误差, ε 太小舍入误差。
  曲线是浏览器里真算出来的 (JS number = float64; float32 用 Math.fround 逐步舍入模拟)。
-->
<template>
  <LabFrame
    title="gradcheck 的 ε — 检查梯度时, 为什么步长不是越小越好"
    sub="- 模拟什么: 在浏览器端实时重算 3 分类网络单个权重元素 W[0][0] 的有限差分相对误差曲线, 直观展示截断误差与浮点舍入误差的竞争。
  计算口径与 llm_basic/gradcheck.py:numeric_grad 完全一致。
- 图上是什么: 双对数坐标下的误差曲线, 横轴为扰动步长 $\varepsilon$, 纵轴为解析梯度与数值梯度的相对误差:
  - 绿色水平虚线: gradcheck.py 设定的断言通过线 1e-6, 落在该线下方即判定校验通过。
  - 可拖动竖线与圆点: 标出当前步长 $\varepsilon$ 及其对应的相对误差; 低于通过线时圆点显示为绿色, 超出时显示为红色。
  - 底部橙色刻度: 标出 gradcheck.py 默认选用的步长 1e-5。
- 可以做什么: 动手试四件事:
  - 拖动图中的竖线或底部「步长 ε」滑杆, 观察谷底左右两侧截然不同的误差变化斜率。
  - 切换「中心差分 / 前向差分」, 对比二阶收敛 $O(\varepsilon^2)$ 与一阶收敛 $O(\varepsilon)$ 的谷底深度。
  - 切换「float64 / float32」, 观察浮点尾数精度降低后左侧舍入误差如何整体抬高。
  - 点击「注入 bug」(模拟 backward 漏减 onehot 项), 观察真正写错导数时的曲线形态。
- 应该看到: 正常实现下曲线呈 U 形谷底——右侧 $\varepsilon$ 过大受高阶泰勒余项的截断误差主导, 左侧 $\varepsilon$ 过小受浮点相减的舍入误差 ($\propto \delta/\varepsilon$) 主导。
  默认 float64 + 中心差分在 $\varepsilon = 10^{-5}$ 附近可降到约 1e-11。
  开启「注入 bug」后, 整条曲线抬升为一条与 $\varepsilon$ 无关的平坦高台: 步长选错造成的假失败会随 $\varepsilon$ 移向谷底而消失, 真正的求导错误则调节任何 $\varepsilon$ 都无法通过。"
    module="llm_basic/gradcheck.py"
    run="python llm_basic/gradcheck.py"
    :challenge="{
      ask: '把浮点精度从 float64 切换到 float32 前先预测一下:\nU 形误差曲线的谷底会向哪个方向偏移, 最低相对误差会退化到什么数量级? 这对编写单元测试中的 gradcheck 有何工程要求?',
      answer: '结论: 谷底会明显向右偏移 (最优 $\\varepsilon$ 从约 1e-5 增大到约 1e-3), 最低相对误差退化到 1e-6~1e-5 量级, 几乎无法稳定低于 1e-6 的通过线。\n中心差分的总误差由截断误差 $O(\\varepsilon^2)$ 与浮点舍入误差 $O(\\delta / \\varepsilon)$ 叠加而成 ($\\delta$ 为机器精度):\n- float64 双精度: $\\delta \\approx 10^{-16}$, 两项平衡的谷底位于 $\\varepsilon \\approx \\delta^{1/3} \\approx 10^{-5}$, 最低相对误差可达 1e-11, 比 1e-6 阈值低出 5 个数量级。\n- float32 单精度: $\\delta \\approx 6 \\times 10^{-8}$, 谷底被迫右移到 $\\varepsilon \\approx 10^{-3}$, 最低误差仅能达到 1e-6~1e-5, 此时已难以区分是浮点舍入噪声还是代码里潜伏着微小系数错误。\n重点: 无论模型实际训练采用何种混合低精度, 单元测试中的 gradcheck 都必须强制转换到 float64 双精度, 固定使用中心差分并将 $\\varepsilon$ 设为 1e-5。\n开启「注入 bug」对比还能看到: 真正的求导错误会让曲线变成恒在 1.6 附近的水平高台, 在双精度谷底附近调节 $\\varepsilon$ 也无法令误差下降, 据此即可确诊反向算子内部存在逻辑错误。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: central }" @click="central = true">中心差分 (f(w+ε)−f(w−ε))/2ε</button>
        <button type="button" :class="{ active: !central }" @click="central = false">前向差分 (f(w+ε)−f(w))/ε</button>
      </div>
      <div class="row">
        <button type="button" :class="{ active: !f32 }" @click="f32 = false">float64</button>
        <button type="button" :class="{ active: f32 }" @click="f32 = true">float32</button>
        <button type="button" :class="{ active: bug }" :aria-pressed="bug" @click="bug = !bug">{{ bug ? '✓ 已注入 bug: backward 忘了减 onehot' : '注入 bug: backward 忘了减 onehot' }}</button>
      </div>
      <LabSlider v-model="k" label="步长 ε = 10^k" :min="-12" :max="-1" :step="0.25" :format="(t) => '1e' + t.toFixed(2)" />
    </template>

    <svg ref="svg" viewBox="0 0 560 300" role="group" aria-label="相对误差随 ε 变化的曲线, 竖线可拖动选 ε">
      <g class="grid">
        <template v-for="e in [-16, -12, -8, -4, 0]" :key="'y' + e">
          <line :x1="X0" :x2="X1" :y1="py(e)" :y2="py(e)" /><text :x="X0 - 6" :y="py(e) + 4" class="yl">1e{{ e }}</text>
        </template>
        <template v-for="e in [-12, -10, -8, -6, -4, -2]" :key="'x' + e">
          <line :x1="px(e)" :x2="px(e)" :y1="Y0" :y2="Y1" /><text :x="px(e)" :y="Y1 + 14" class="xl">1e{{ e }}</text>
        </template>
      </g>
      <line :x1="X0" :x2="X1" :y1="py(-6)" :y2="py(-6)" class="pass" />
      <text :x="X1 - 4" :y="py(-6) - 4" class="passl">通过线 1e-6</text>
      <polyline :points="pts" class="curve" :class="{ bad: bug }" />
      <text :x="px(-11.6)" :y="Y0 + 12" class="ann">← 舍入误差 ∝ δ/ε</text>
      <text :x="px(-1.2)" :y="Y0 + 12" class="ann end">截断误差 ∝ ε{{ central ? '²' : '' }} →</text>
      <line :x1="px(-5)" :x2="px(-5)" :y1="Y1 - 6" :y2="Y1" class="tick" /><text :x="px(-5)" :y="Y1 + 28" class="xl tickl">gradcheck.py 默认 1e-5</text>
      <g class="draggable" tabindex="0" role="slider" aria-label="拖动选择 ε" :aria-valuenow="k" aria-valuemin="-12" aria-valuemax="-1" :aria-valuetext="`ε = 1e${k.toFixed(2)}`"
        @pointerdown="start($event, { svg, onMove })" @keydown.left="k = clamp(k - 0.25, -12, -1)" @keydown.right="k = clamp(k + 0.25, -12, -1)">
        <line :x1="px(k)" :x2="px(k)" :y1="Y0" :y2="Y1" class="marker" />
        <rect :x="px(k) - 12" :y="Y0" width="24" :height="Y1 - Y0" fill="transparent" />
        <circle :cx="px(k)" :cy="py(Math.log10(cur.err))" r="7" class="dot" :class="cur.err < 1e-6 ? 'ok' : 'no'" />
      </g>
    </svg>

    <template #stats>
      <div class="kv"><span>解析梯度 (手写 backward 算的) {{ bug ? '(带 bug)' : '' }}</span><b>{{ ana.toFixed(8) }}</b></div>
      <div class="kv"><span><Tex text="数值梯度 (差商算的) @ $\varepsilon$" />={{ eps.toExponential(1) }}</span><b>{{ cur.num.toFixed(8) }}</b></div>
      <div class="kv"><span>相对误差 (通过线 1e-6)</span><b :class="cur.err < 1e-6 ? 'good' : 'bad'">{{ cur.err.toExponential(1) }}</b></div>
      <div class="kv"><span><Tex text="这条曲线的最佳 $\varepsilon$ / 谷底的最低误差" /></span><b>{{ best.eps.toExponential(0) }} / {{ best.err.toExponential(0) }}</b></div>
      <Prose
        class="lab-note"
        :text="bug
          ? '注入错误后, 相对误差变成一条接近常数的高台: 无论 $\\varepsilon$ 取多少都无法低于通过线。\n步长选得不好造成的「假失败」会随 $\\varepsilon$ 靠近谷底而改善, 真正的解析梯度错误则不会。'
          : cur.err < 1e-6
            ? '校验通过: 手写 backward 与有限差商一致。\n观察谷底两侧的不同斜率: 左侧 $\\varepsilon$ 每缩小 10 倍误差放大 10 倍 (舍入误差 $\\delta/\\varepsilon$); 右侧随 $\\varepsilon$ 增大按幂次上升 (截断误差)。'
            : '当前未低于通过线, 但解析梯度本身是正确的, 只是 $\\varepsilon$ 偏离了谷底 (过大引发截断误差, 过小引发舍入误差)。\n因此 gradcheck 必须固定采用 float64 + 1e-5, 避免把步长不当误判为代码错误。'"
      />
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Prose from '@/components/Prose.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, range } from '@/utils/labmath.js'

const central = ref(true), f32 = ref(false), bug = ref(false), k = ref(-5)
const svg = ref(null)
const { start } = useDrag()

// 被检查的函数: 3 类 softmax + CE, 只扰动 W[0][0]。r = 每步运算后的舍入 (float32 用 fround)
const Wm = [[0.6, -0.4], [-0.3, 0.8], [0.2, 0.1]], xin = [1.3, -0.7], Y = 0
const loss = (w00, r) => {
  const z = Wm.map((row, i) => r(r((i === 0 ? w00 : row[0]) * xin[0]) + r(row[1] * xin[1])))
  const m = Math.max(...z)
  const lse = r(m + r(Math.log(r(z.reduce((s, t) => r(s + r(Math.exp(r(t - m)))), 0)))))
  return r(lse - z[Y])
}
const p0 = (() => { const z = Wm.map((r) => r[0] * xin[0] + r[1] * xin[1]); const e = z.map(Math.exp); return e[0] / (e[0] + e[1] + e[2]) })()
// ★ 正确: (p0 − 1)·x0; bug 版忘了减 onehot
const ana = computed(() => (bug.value ? p0 : p0 - 1) * xin[0])

const measure = (kk) => {
  const r = f32.value ? Math.fround : (t) => t
  const e = r(10 ** kk), w = r(Wm[0][0])
  const num = central.value ? (loss(r(w + e), r) - loss(r(w - e), r)) / (2 * e) : (loss(r(w + e), r) - loss(w, r)) / e
  // ★ 分母与 gradcheck.py:check_op 相同: max(|g_a|, |g_n|, 1e-12)
  const err = Math.abs(num - ana.value) / Math.max(Math.abs(num), Math.abs(ana.value), 1e-12)
  return { num, err: Math.max(err, 1e-16) }   // 恰好为 0 时压到图的地板上
}
const ks = range(45).map((i) => -12 + i * 0.25)
const curve = computed(() => ks.map((kk) => ({ k: kk, ...measure(kk) })))
const cur = computed(() => measure(k.value))
const eps = computed(() => 10 ** k.value)
const best = computed(() => { const b = curve.value.reduce((a, c) => (c.err < a.err ? c : a)); return { eps: 10 ** b.k, err: b.err } })

const X0 = 52, X1 = 548, Y0 = 14, Y1 = 262
const px = (kk) => X0 + ((kk + 12) / 11) * (X1 - X0)
const py = (le) => Y1 - ((clamp(le, -16, 1) + 16) / 17) * (Y1 - Y0)
const pts = computed(() => curve.value.map((c) => `${px(c.k).toFixed(1)},${py(Math.log10(c.err)).toFixed(1)}`).join(' '))
const onMove = ({ x }) => { k.value = clamp(Math.round((((x - X0) / (X1 - X0)) * 11 - 12) * 4) / 4, -12, -1) }
</script>

<style scoped>
.grid line { stroke: var(--border); stroke-width: 1; }
.yl { text-anchor: end; font-size: 10px; fill: var(--text-dim); }
.xl { text-anchor: middle; font-size: 10px; fill: var(--text-dim); }
.tick { stroke: var(--eye); stroke-width: 2; }
.tickl { fill: var(--eye); }
.pass { stroke: var(--left); stroke-dasharray: 5 4; }
.passl { text-anchor: end; font-size: 10px; fill: var(--left); }
.curve { fill: none; stroke: var(--accent); stroke-width: 2; }
.curve.bad { stroke: var(--danger); }
.ann { font-size: 10px; fill: var(--text-muted); }
.ann.end { text-anchor: end; }
.marker { stroke: var(--text-muted); stroke-dasharray: 3 3; }
.dot { stroke: var(--bg); stroke-width: 2; }
.dot.ok { fill: var(--left); }
.dot.no { fill: var(--danger); }
</style>
