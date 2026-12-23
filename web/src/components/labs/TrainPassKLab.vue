<!--
  pass@k 的两个估计 (对应 llm_train/m21_llm_eval:pass_at_k)。
  只讲一件事: 采 n 个、c 个对时, 直接代 1-(1-c/n)^k 会系统性偏低; 无偏估计 1-C(n-c,k)/C(n,k) 的期望恰好等于真值。
  期望在前端按二项分布精确求和 (不是抽样)。数据集级的蒙特卡洛结果取自 m21 demo 第 [3] 段输出。
-->
<template>
  <LabFrame
    title="pass@k 的两种算法 — 把 c/n 直接代进公式, 为什么平均总是算低?"
    sub="- 模拟什么: 已知单道题的真实单次通过率 $p$, 对二项分布 $c \sim \mathrm{Binomial}(n, p)$ 的所有可能结果精确加权求和, 对比朴素代入式 $1-(1-c/n)^k$ 与无偏估计式 $1-\binom{n-c}{k}/\binom{n}{k}$ 的数学期望。
  这里直接做解析分布求和, 不带随机抽样噪声。
- 图上是什么: 横轴是真实单次通过率 $p \in [0, 1]$, 纵轴是 pass@k 概率:
  - 绿色实线与红色虚线: 绿色实线是理论真值 $1-(1-p)^k$ (无偏估计的期望曲线与它完全重合); 红色虚线是朴素公式的期望曲线。
  - 淡红色阴影带与竖线探针: 阴影带宽度就是朴素公式系统性算低的偏差; 竖线上的绿色大圆点对应真值, 红色小圆点对应朴素公式期望。
- 可以做什么: 动手试三件事:
  - 拖动「每题采样数 n」(1~50) 与「k (pass@k 里试几次)」, 或点下方 `n=20, k=1 / 5 / 10` 预设按钮观察淡红色低估带如何伸缩。
  - 左右拖动竖线探针 (或聚焦后按左右方向键), 查看不同真实通过率 $p$ 下的具体低估幅度。
  - 把 $k$ 拖到 1, 或把 $n$ 下调到等于 $k$, 验证两个极端边界下的曲线表现。
- 应该看到: 只要 $k > 1$, 红色虚线在 $0 < p < 1$ 全区间都落在绿线下方, $k$ 越大或采样数 $n$ 越接近 $k$, 低估阴影带越宽。
  默认 $n=20, k=10, p=0.15$ 时真值为 0.8031, 朴素期望仅 0.7247 (偏低 $-0.0784$ 并显示为红色); 无论 $n$ 和 $k$ 怎么调, 右侧「无偏估计的期望」始终与理论真值一致。"
    module="llm_train/m21"
    run="python -m llm_train.m21_llm_eval.demo"
    :challenge="{
      ask: '先把 k 拖到 1, 两条曲线是什么关系?\n再把 k 设回 10、把每题采样数 n 一路下调到 n = k = 10, 低估阴影带与「无偏估计的期望」分别怎么变?',
      answer: '结论: $k=1$ 时两条曲线完全重合、偏差恒为 0; 当 $k=10$ 且 $n$ 下调到 $n=k=10$ 时, 朴素公式的低估幅度翻倍扩大, 但无偏估计的数学期望依然严格等于真值。\n原因拆解:\n- $k=1$ 为什么不偏: 此时朴素公式与无偏公式都退化为样本均值 $c/n$, 线性函数不弯曲, 期望严格等于 $p$ (m21 实测真值 0.1883, 两式均为 0.1884)。\n- $k > 1$ 为什么朴素公式总算低: $f(x) = 1-(1-x)^k$ 在 $[0, 1]$ 上是严格凹函数, $c/n$ 围绕 $p$ 上下波动时「往下掉得深、往上长得少」, 按 Jensen 不等式有 $\\mathbb{E}[f(c/n)] < f(p)$。\n- $n = k$ 的边界: 采样数越少, $c/n$ 的方差越大, 凹函数吃掉的期望就越多 ($p=0.15, k=10$ 时偏差从 $n=20$ 的 $-0.0784$ 扩大到 $n=10$ 的 $-0.1547$)。\n  此时无偏公式退化为非 0 即 1 的指示量 (这 $k$ 次里有没有对过), 它的长期期望虽然仍等于真值 0.8031, 但单题单次方差极大, 因此实际评测通常取 $n \\ge 2k$ (如采 20 个解估 pass@10)。',
    }"
  >
    <template #controls>
      <LabSlider v-model="n" label="每题采样数 n" :min="1" :max="50" />
      <LabSlider v-model="k" label="k (pass@k 里试几次)" :min="1" :max="n" />
      <div class="row">
        <button v-for="kk in [1, 5, 10]" :key="kk" type="button" :class="{ active: k === kk && n === 20 }" @click="(n = 20), (k = kk)">n=20, k={{ kk }}</button>
      </div>
    </template>

    <svg ref="svg" :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="横轴真实通过率 p, 纵轴 pass@k: 绿色实线是真值, 红色虚线是朴素公式的期望; 竖线上的圆点可左右拖动改 p">
      <line :x1="X0" :x2="W - 10" :y1="py(0)" :y2="py(0)" class="axis" />
      <line :x1="X0" :x2="X0" :y1="py(0)" :y2="py(1)" class="axis" />
      <g v-for="t in [0, 0.25, 0.5, 0.75, 1]" :key="t">
        <text :x="px(t)" :y="py(0) + 14" class="tick" text-anchor="middle">{{ t }}</text>
        <text :x="X0 - 5" :y="py(t) + 3" class="tick" text-anchor="end">{{ t }}</text>
      </g>
      <text :x="W - 10" :y="py(0) - 6" class="tick" text-anchor="end">真实通过率 p →</text>
      <polygon :points="gap" class="gap" />
      <polyline :points="line(truth)" class="truth" />
      <polyline :points="line(naiveMean)" class="naive" />
      <g class="draggable" tabindex="0" role="slider" aria-label="真实通过率 p" :aria-valuenow="p"
        @pointerdown="start($event, { svg, onMove: ({ x }) => (p = clamp(Math.round(pxInv(x) * 100) / 100, 0, 1)) })"
        @keydown.right.prevent.stop="p = clamp(+(p + 0.01).toFixed(2), 0, 1)" @keydown.left.prevent.stop="p = clamp(+(p - 0.01).toFixed(2), 0, 1)">
        <line :x1="px(p)" :x2="px(p)" :y1="py(0)" :y2="py(1)" class="guide" />
        <circle :cx="px(p)" :cy="py(truth(p))" r="7" class="dot" />
        <circle :cx="px(p)" :cy="py(naiveMean(p))" r="5" class="dot2" />
      </g>
    </svg>

    <template #stats>
      <div class="kv"><span>p = {{ p.toFixed(2) }} 时的真值 (知道 p 直接算的 pass@k)</span><b>{{ truth(p).toFixed(4) }}</b></div>
      <div class="kv"><span>无偏估计的期望 (反复重采 n 个样本的平均, 应等于真值)</span><b :class="Math.abs(unbMean(p) - truth(p)) < 0.005 ? 'good' : 'bad'">{{ unbMean(p).toFixed(4) }}</b></div>
      <div class="kv"><span>朴素公式的期望 (把 c/n 当 p 代进去, 再取平均)</span><b :class="bias < -0.005 ? 'bad' : ''">{{ naiveMean(p).toFixed(4) }}</b></div>
      <div class="kv"><span>朴素偏差 (朴素期望减真值, 负数就是算低了)</span><b :class="bias < -0.005 ? 'bad' : 'good'">{{ bias >= 0 ? '+' : '' }}{{ bias.toFixed(4) }}</b></div>
      <div class="lab-note">
        <p>★ 防溢出写法: 代码不直接算大数阶乘组合数, 而是把 C(n−c, k) / C(n, k) 约分成 c 项连乘 1 − ∏(1 − k/i) (i 从 n−c+1 到 n); 当错误样本 n−c &lt; k 时必含正确解, 直接返回 1。</p>
        <p>m21 数据集蒙特卡洛锚点 (300 题 p ~ Beta(0.5, 2)、每题采 n=20、重复 400 轮取平均):</p>
        <ul class="pts">
          <li><b>k=10:</b> 真值 0.5864, 无偏估计 0.5861, 朴素公式 0.5470 (偏低 0.0394)。</li>
          <li><b>k=5 / k=1:</b> k=5 时朴素公式偏低 0.0203; k=1 时两式结果一致。</li>
        </ul>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, range } from '@/utils/labmath.js'

const n = ref(20), k = ref(10), p = ref(0.15), svg = ref(null)
const { start } = useDrag()
watch(n, (v) => { if (k.value > v) k.value = v })

// 与 llm_train/m21_llm_eval/demo.py:pass_at_k 相同
const passAtK = (nn, c, kk) => (nn - c < kk ? 1 : 1 - range(c).reduce((acc, j) => acc * (1 - kk / (nn - c + 1 + j)), 1))
// 二项分布概率 (对数域, n ≤ 50 足够稳)
const LOGFACT = range(52).reduce((acc, i) => (acc.push(i ? acc[i - 1] + Math.log(i) : 0), acc), []) // log(i!)
const lgamma = (x) => LOGFACT[x - 1] // log((x-1)!), x 为正整数
const binom = (nn, c, q) => {
  if (q <= 0) return c === 0 ? 1 : 0
  if (q >= 1) return c === nn ? 1 : 0
  return Math.exp(lgamma(nn + 1) - lgamma(c + 1) - lgamma(nn - c + 1) + c * Math.log(q) + (nn - c) * Math.log(1 - q))
}
const expect = (f, q) => range(n.value + 1).reduce((s, c) => s + binom(n.value, c, q) * f(c), 0)
const truth = (q) => 1 - (1 - q) ** k.value
const unbMean = (q) => expect((c) => passAtK(n.value, c, k.value), q)
const naiveMean = (q) => expect((c) => 1 - (1 - c / n.value) ** k.value, q) // ★ 凹函数 → 期望偏低
const bias = computed(() => naiveMean(p.value) - truth(p.value))

const W = 560, H = 240, X0 = 34
const px = (v) => X0 + v * (W - X0 - 14)
const pxInv = (x) => (x - X0) / (W - X0 - 14)
const py = (v) => 12 + (1 - v) * (H - 38)
const PS = range(101).map((i) => i / 100)
const line = (f) => PS.map((q) => `${px(q)},${py(f(q))}`).join(' ')
const gap = computed(() => [...PS.map((q) => `${px(q)},${py(truth(q))}`), ...[...PS].reverse().map((q) => `${px(q)},${py(naiveMean(q))}`)].join(' '))
</script>

<style scoped>
.axis { stroke: var(--border-strong); }
.tick { font-size: 10px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.truth { fill: none; stroke: var(--left); stroke-width: 2.5; }
.naive { fill: none; stroke: var(--danger); stroke-width: 2; stroke-dasharray: 6 4; }
.gap { fill: var(--danger); opacity: 0.18; }
.guide { stroke: var(--text-dim); stroke-dasharray: 2 3; }
.dot { fill: var(--left); stroke: var(--bg); stroke-width: 2; }
.dot2 { fill: var(--danger); stroke: var(--bg); stroke-width: 2; }
</style>
