<!--
  Bradley–Terry 奖励模型实验台 (对应 llm_finetune/methods/reward_model.py: bradley_terry_loss)。
  只讲一件事: RM 只学"差", P(A≻B) = σ(r_A − r_B); 标注噪声 ε 决定了这个差最多学到多大 ——
  期望 loss 的最小点在 Δ* = ln((1−ε)/ε), 最小值 = 噪声的二元熵 H(ε)。闭式解与图上曲线的最低点一致。
-->
<template>
  <LabFrame
    title="Bradley–Terry — 奖励模型学到的只是两条回答的「分差」"
    sub="- 模拟什么: 把两条回复的 RM 标量打分 $r_A, r_B$ 与含标注翻转噪声 $\varepsilon$ 下的期望损失曲线联动展示, 验证 Bradley–Terry 模型的平移不变性以及噪声决定的收敛最优分差 $\Delta^* = \ln((1-\varepsilon)/\varepsilon)$。
- 图上是什么: 上下两幅联动视图:
  - 上方奖励数轴: 绿色圆点 A 表示偏好回复得分, 红色圆点 B 表示被拒回复得分, 两点之间的粗线段表示分差 $\Delta = r_A - r_B$。
  - 下方期望损失曲线: 紫色曲线绘制翻转概率为 $\varepsilon$ 时的期望损失 $-(1-\varepsilon)\log\sigma(\Delta) - \varepsilon\log\sigma(-\Delta)$; 橙色圆点是当前工作点, 绿色虚线标出理论谷底 $\Delta^*$。
- 可以做什么: 动手验证平移与噪声的影响:
  - 左右拖动数轴上的圆点 A 或圆点 B (或聚焦后按左右方向键), 或点「把 A 放到最优分差」。
  - 点击「两个一起 +2」或「两个一起 −2」, 让两条回复的绝对打分同步平移相同常数。
  - 拖动「标注噪声 ε」滑杆 (0.00~0.50), 从零噪声理想标注平滑过渡到纯随机标注。
- 应该看到: 当 $\varepsilon = 0$ 时曲线单调下降、无有限最低点; 只要 $\varepsilon > 0$, 曲线就变成有唯一谷底的凸碗形, 最低点高度恰好等于噪声二元熵 $H(\varepsilon)$。
  点击「两个一起 +2」时上方两颗圆点整体右移, 但下方工作点、预测胜率 $P(A \succ B)$ 与期望 loss 均保持不变。"
    module="llm_finetune/methods/reward_model.py"
    run="python -m llm_finetune.run_finetune.rm.train_rm"
    :challenge="{
      ask: '按顺序完成三步验证:\n1. 将标注噪声 ε 拖到 0, 持续向右拖动圆点 A: 期望 loss 有没有有限的最小值?\n2. 将 ε 调到 0.20, 此时使期望 loss 最小的最优分差 $\\Delta^*$ 是多少?\n3. 点击「两个一起 +2」: 图中哪些读数变了, 哪些完全不变?',
      answer: '结论: $\\varepsilon = 0$ 时无有限最小值; $\\varepsilon = 0.20$ 时最优分差 $\\Delta^* = 1.386$; 同步 +2 后只有数轴绝对分值平移, 预测胜率与期望 loss 完全不变。\n- 无噪声发散 ($\\varepsilon = 0$): 损失 $-\\log\\sigma(\\Delta)$ 随 $\\Delta$ 单调递减, 理论最优点趋向 $+\\infty$, 说明 RM 分数缺乏天然绝对量纲。\n- 含噪收敛碗底 ($\\varepsilon &gt; 0$): 分差过大时, 占比 $\\varepsilon$ 的标反样本会产生线性增长的惩罚, 唯一极小值落在 $\\Delta^* = \\ln((1-\\varepsilon)/\\varepsilon)$ ($\\varepsilon=0.20$ 时为 $\\ln 4 \\approx 1.386$, $\\varepsilon=0.50$ 时退化为 0)。\n  在谷底处有 $\\sigma(\\Delta^*) = 1 - \\varepsilon$, 即预测胜率恰好对齐标注一致率, 损失下限等于二元熵 $H(\\varepsilon)$。\n- 平移不变性: 同步加常数不改变 $r_A - r_B$, 因此下游 PPO 或 GRPO 使用 RM 分数时必须减去 baseline 做中心化。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" @click="shift(2)">两个一起 +2</button>
        <button type="button" @click="shift(-2)">两个一起 −2</button>
        <button type="button" :disabled="eps === 0" @click="rA = clamp(rB + dStar, -R, R)">把 A 放到最优分差</button>
      </div>
      <LabSlider v-model="eps" label="标注噪声 ε (标反的概率)" :min="0" :max="0.5" :step="0.01" :format="(v) => v.toFixed(2)" />
    </template>

    <svg ref="svgEl" viewBox="0 0 640 330" role="group" aria-label="两条回答的奖励分数与期望 loss 曲线">
      <!-- 上: 奖励数轴 -->
      <line :x1="rx(-R)" :x2="rx(R)" y1="60" y2="60" stroke="var(--border-strong)" />
      <text v-for="t in [-6, -3, 0, 3, 6]" :key="'r' + t" :x="rx(t)" y="88" text-anchor="middle" class="t">{{ t }}</text>
      <text x="8" y="20" class="t">RM 分数 r</text>
      <line :x1="rx(rB)" :x2="rx(rA)" y1="60" y2="60" :stroke="delta >= 0 ? 'var(--left)' : 'var(--danger)'" stroke-width="4" />
      <text :x="(rx(rA) + rx(rB)) / 2" y="40" text-anchor="middle" class="t">Δ = {{ delta.toFixed(2) }}</text>
      <g v-for="d in dots" :key="d.id">
        <circle
          class="draggable" :cx="rx(d.v)" cy="60" r="12" :fill="d.color" stroke="var(--bg-card)" stroke-width="2"
          tabindex="0" role="slider" :aria-label="`回答 ${d.id} 的分数`" :aria-valuenow="d.v" :aria-valuemin="-R" :aria-valuemax="R"
          @pointerdown="start($event, { svg: svgEl, onMove: ({ x }) => d.set((x - 320) / RS) })"
          @keydown.right.prevent="d.set(d.v + 0.25)" @keydown.left.prevent="d.set(d.v - 0.25)"
        />
        <text :x="rx(d.v)" y="64.5" text-anchor="middle" class="n">{{ d.id }}</text>
      </g>

      <!-- 下: 期望 loss vs Δ -->
      <text x="8" y="120" class="t" fill="var(--accent)">期望 loss(Δ) = −(1−ε)·log σ(Δ) − ε·log σ(−Δ)</text>
      <line :x1="dx(-DM)" :x2="dx(DM)" :y1="ly(0)" :y2="ly(0)" stroke="var(--border-strong)" />
      <text v-for="t in [-6, -3, 0, 3, 6]" :key="'d' + t" :x="dx(t)" y="322" text-anchor="middle" class="t">Δ={{ t }}</text>
      <path :d="lossPath" fill="none" stroke="var(--accent)" stroke-width="2" />
      <g v-if="eps > 0">
        <line :x1="dx(dStar)" :x2="dx(dStar)" :y1="ly(0)" :y2="ly(lossAt(dStar))" stroke="var(--left)" stroke-dasharray="3 3" />
        <circle :cx="dx(dStar)" :cy="ly(lossAt(dStar))" r="4" fill="var(--left)" />
        <text :x="dx(dStar)" :y="ly(lossAt(dStar)) - 8" text-anchor="middle" class="t" fill="var(--left)">Δ* = {{ dStar.toFixed(2) }}</text>
      </g>
      <circle :cx="dx(clamp(delta, -DM, DM))" :cy="ly(lossAt(delta))" r="7" fill="var(--eye)" stroke="var(--bg-card)" stroke-width="2" />
    </svg>

    <template #stats>
      <div class="kv"><span><Tex text="RM 预测的 A 胜率 $P(A \succ B) = \sigma(\Delta)$" /></span><b>{{ sigmoid(delta).toFixed(3) }}</b></div>
      <div class="kv"><span>当前分差下的期望 loss</span><b :class="gap < 0.01 ? 'good' : ''">{{ lossAt(delta).toFixed(3) }}</b></div>
      <div class="kv"><span><Tex text="最优分差 $\Delta^* = \ln((1-\varepsilon)/\varepsilon)$ (碗底位置)" /></span><b>{{ eps === 0 ? '+∞' : dStar.toFixed(3) }}</b></div>
      <div class="kv"><span><Tex text="loss 下限 $= H(\varepsilon)$ (碗底高度)" /></span><b>{{ floor.toFixed(3) }}</b></div>
      <p class="lab-note">
        <Tex text="损失对分差的梯度为 $\partial\,\text{loss}/\partial\Delta = \sigma(\Delta) - (1-\varepsilon)$, 等于模型预测胜率与标注真实一致率之差; 当两者相等时梯度归零, 优化收敛于损失曲面谷底。" />
        噪声越大, 碗底越靠近 0, 学到的分差越扁, 下游 RL 拿到的奖励信号也就越弱。
      </p>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, range } from '@/utils/labmath.js'

const R = 7, RS = 42, DM = 8, LTOP = 3
const rx = (r) => 320 + r * RS
const dx = (d) => 320 + d * 36
const ly = (l) => 300 - Math.min(l, LTOP) / LTOP * 165

const rA = ref(1), rB = ref(-0.5), eps = ref(0.1)
const svgEl = ref(null)
const { start } = useDrag()

const snap = (v) => clamp(Math.round(v * 20) / 20, -R, R)
const dots = computed(() => [
  { id: 'B', v: rB.value, color: 'var(--danger)', set: (v) => (rB.value = snap(v)) },
  { id: 'A', v: rA.value, color: 'var(--left)', set: (v) => (rA.value = snap(v)) },
])
// 平移时两个点一起夹住, 保证分差不变
const shift = (s) => { const k = clamp(s, -R - Math.min(rA.value, rB.value), R - Math.max(rA.value, rB.value)); rA.value += k; rB.value += k }

const sigmoid = (z) => 1 / (1 + Math.exp(-z))
const softplus = (z) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)))
const delta = computed(() => rA.value - rB.value)
// ★ 标签以 1−ε 的概率说 A 赢, 以 ε 的概率说 B 赢; −log σ(z) = softplus(−z)
const lossAt = (d) => (1 - eps.value) * softplus(-d) + eps.value * softplus(d)
const dStar = computed(() => Math.log((1 - eps.value) / Math.max(eps.value, 1e-12)))
const H = (p) => (p <= 0 || p >= 1 ? 0 : -p * Math.log(p) - (1 - p) * Math.log(1 - p))
const floor = computed(() => H(eps.value))
const gap = computed(() => lossAt(delta.value) - floor.value)
const lossPath = computed(() => range(161).map((k) => { const d = -DM + k * 0.1; return `${k ? 'L' : 'M'}${dx(d).toFixed(1)},${ly(lossAt(d)).toFixed(1)}` }).join(' '))
</script>

<style scoped>
.t { font-size: 11px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.n { font-size: 11px; fill: var(--bg-card); font-weight: 700; pointer-events: none; }
</style>
