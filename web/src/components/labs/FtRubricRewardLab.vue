<!--
  标量 RM vs rubric 奖励实验台。只讲一件事: 偏好标签里的长度偏差被标量 RM 学走之后,
  在基座分布内挑回复 (best-of-N) 时它只吃掉一点选择力; 用 RL 把策略推出分布时, 策略就沿长度方向钻空子。
  与 llm_finetune/run_finetune/rubric_reward/demo.py 是同一套设定; 前端直接用标注公式的系数当 RM。
-->
<template>
  <LabFrame
    title="标量 RM vs rubric — 长度偏差什么时候会被钻空子"
    sub="- 模拟什么: 对比带长度偏差的标量 RM 与逐条判定的 rubric 奖励在两种优化压力 (分布内挑选 best-of-N vs 可离开初始分布的在线 RL) 下的表现。
  每条回复包含 4 条内容条目加第 5 条「简洁」条目 (长度超过 300 token 即违反); 偏好标签带长度偏差 $\beta$, 把多写 100 token 当成 $\beta$ 个 logit 的收益。
- 图上是什么: 上下两张联动折线图, 横轴在 best-of-N 模式下为候选数 $N$, 在 RL 模式下为训练步数:
  - 上图与下图: 上图纵轴是真实质量 (5 条清单满足的比例), 下图纵轴是被选中回复的平均长度 (红色虚线为 300 token 简洁上限)。
  - 三条折线: 灰色虚线是按真实质量挑选的理想上限 (oracle), 黄色折线是标量 RM, 绿色折线是 rubric 奖励。
- 可以做什么: 动手对比两种压力与两项偏差:
  - 点击顶部按钮在「best-of-N (分布内挑)」与「RL (策略可离开分布)」之间切换, 或点「换一组」更换随机种子。
  - 拖动「标注的长度偏差 β」与「judge 判错率 ε」滑杆, 观察黄色折线与绿色折线的分化。
  - 点击图上任意一列 (或聚焦后按回车), 查看右侧该 $N$ 或该步数下的精确读数。
- 应该看到: best-of-N 下标量 RM 挑出的回复虽略微变长, 但真实质量仍贴近 oracle; 切到 RL 模式后, 标量 RM 一侧的长度一路推到 600 上限, 真实质量停在 0.8 左右。
  rubric 分数不含长度项, 在 RL 下真实质量接近 1.0 且平均长度保持在 300 以内 (右侧真实质量较高的一方显示为绿色, 长度超过 300 时显示为红色)。"
    module="llm_finetune/run_finetune/rubric_reward/demo.py"
    run="python -m llm_finetune.run_finetune.rubric_reward.demo"
    :challenge="{
      ask: '保持 $\\beta = 0.8$、$\\varepsilon = 0.10$ 不变:\n1. 在 best-of-N 模式下选中 $N = 64$, 标量 RM 和 rubric 谁挑出的回复真实质量更高?\n2. 切换到 RL 模式看第 300 步, 结果如何反转? 为什么同一个标量 RM 在两种压力下结论相反?',
      answer: '结论: best-of-N ($N=64$) 下标量 RM 真实质量更高 (前端约 0.97 对 0.90, Python 实测 0.974 对 0.916); RL 300 步后反过来, RM 停在约 0.79 (长度冲到 600), rubric 升至 0.99 (长度留在 300 以内)。\n原因在于标量 RM 只在基座训练分布内做过校准:\n- best-of-N 留在分布内: 候选全部来自基座分布, 长度集中在 200 ± 60 token, 长度项只分走少量选择力, 挑选仍主要由内容条目主导。\n- RL 将策略推出分布: RM 的线性长度项在 300 token 之后仍继续加分, 多写 100 token 的收益 ($\\beta = 0.8$) 与违反「简洁」条目的扣分相当。\n  策略一路推高长度使 RM 分持续上涨, 真实质量却因丢失简洁条目停在 0.8 附近, 即典型的奖励钻空子 (reward hacking)。\n边界: rubric 分数中不含长度项, 独立随机判错只放慢收敛而不改变最优点; 但每题需编写清单, 且若 judge 本身带有偏爱长文等系统性偏向, 在 RL 下同样会被利用。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="m in MODES" :key="m.id" type="button" :class="{ active: mode === m.id }" :aria-pressed="mode === m.id" @click="mode = m.id; sel = m.xs.length - 1">{{ m.name }}</button>
        <button type="button" @click="seed++">换一组</button>
      </div>
      <LabSlider v-model="beta" label="标注的长度偏差 β (每 100 token)" :min="0" :max="1.5" :step="0.1" :format="(v) => v.toFixed(1)" />
      <LabSlider v-model="eps" label="judge 判错率 ε" :min="0" :max="0.4" :step="0.05" :format="(v) => v.toFixed(2)" />
    </template>

    <svg viewBox="0 0 640 330" role="group" aria-label="不同奖励下被选中回复的真实质量与长度">
      <text x="8" y="16" class="t">真实质量</text>
      <text x="8" y="196" class="t">平均长度</text>
      <line v-for="g in [0.6, 0.8, 1.0]" :key="'g' + g" :x1="X0" :x2="X1" :y1="yq(g)" :y2="yq(g)" class="grid" />
      <text v-for="g in [0.6, 0.8, 1.0]" :key="'gl' + g" :x="X0 - 6" :y="yq(g) + 4" text-anchor="end" class="t">{{ g.toFixed(1) }}</text>
      <line :x1="X0" :x2="X1" :y1="yl(300)" :y2="yl(300)" stroke="var(--danger)" stroke-dasharray="4 4" />
      <text :x="X1" :y="yl(300) - 4" text-anchor="end" class="t">简洁上限 300</text>
      <text v-for="g in [0, 300, 600]" :key="'ll' + g" :x="X0 - 6" :y="yl(g) + 4" text-anchor="end" class="t">{{ g }}</text>
      <g v-for="a in ARMS" :key="a.id">
        <polyline :points="line(a.id, 'q')" fill="none" :stroke="`var(--${a.c})`" stroke-width="2" :stroke-dasharray="a.dash" />
        <polyline :points="line(a.id, 'L')" fill="none" :stroke="`var(--${a.c})`" stroke-width="2" :stroke-dasharray="a.dash" />
      </g>
      <text v-for="(x, i) in xs" :key="'x' + i" :x="xp(i)" y="322" text-anchor="middle" class="t">{{ x }}</text>
      <!-- ★ 点一列 = 把手放在这个 N / 这一步上 -->
      <rect
        v-for="(x, i) in xs" :key="'c' + i" :x="xp(i) - colW / 2" y="24" :width="colW" height="286"
        :class="['col', { on: sel === i }]" tabindex="0" role="button" :aria-label="`选中 ${xLabel} ${x}`" :aria-pressed="sel === i"
        @click="sel = i" @keydown.enter="sel = i"
      />
      <g v-for="a in ARMS" :key="'legend' + a.id">
        <line :x1="a.lx" :x2="a.lx + 18" y1="12" y2="12" :stroke="`var(--${a.c})`" stroke-width="2" :stroke-dasharray="a.dash" />
        <text :x="a.lx + 22" y="16" class="t">{{ a.name }}</text>
      </g>
    </svg>

    <template #stats>
      <p class="hint">{{ xLabel }} = {{ xs[sel] }}</p>
      <div class="kv"><span>标量 RM 的真实质量</span><b :class="pt.rm.q >= pt.rubric.q ? 'good' : 'bad'">{{ pt.rm.q.toFixed(3) }}</b></div>
      <div class="kv"><span>rubric 的真实质量</span><b :class="pt.rubric.q >= pt.rm.q ? 'good' : 'bad'">{{ pt.rubric.q.toFixed(3) }}</b></div>
      <div class="kv"><span>标量 RM 的平均长度</span><b :class="pt.rm.L <= 300 ? 'good' : 'bad'">{{ pt.rm.L.toFixed(0) }}</b></div>
      <div class="kv"><span>rubric 的平均长度</span><b :class="pt.rubric.L <= 300 ? 'good' : 'bad'">{{ pt.rubric.L.toFixed(0) }}</b></div>
      <div class="lab-note">
        <p>前端直接用标注公式的系数当 RM (每条条目 0.8, 长度 β); Python 里 Bradley-Terry 训练学到的是条目 0.74–0.90、长度 0.81。</p>
        <p>Python 实测 (β=0.8, ε=0.1, 不随左侧变化): best-of-N 在 N=64 时 RM 0.974 / 256 token, rubric 0.916 / 195 token; RL 300 步后 RM 0.792 / 600 token, rubric 0.994 / 143 token。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { mulberry32, randn, clamp } from '@/utils/labmath.js'

const X0 = 48, X1 = 620
const MODES = [
  { id: 'bon', name: 'best-of-N (分布内挑)', xs: [1, 2, 4, 8, 16, 32, 64] },
  { id: 'rl', name: 'RL (策略可离开分布)', xs: [0, 25, 50, 75, 100, 150, 200, 250, 300] },
]
const ARMS = [
  { id: 'oracle', name: 'oracle', c: 'text-dim', dash: '4 3', lx: 120 },
  { id: 'rm', name: '标量 RM', c: 'warn', dash: '', lx: 220 },
  { id: 'rubric', name: 'rubric', c: 'left', dash: '', lx: 330 },
]
const beta = ref(0.8), eps = ref(0.1), mode = ref('bon'), seed = ref(1), sel = ref(6)
const xs = computed(() => MODES.find((m) => m.id === mode.value).xs)
const xLabel = computed(() => (mode.value === 'bon' ? 'N' : '步数'))
const colW = computed(() => (X1 - X0) / xs.value.length)
const xp = (i) => X0 + colW.value * (i + 0.5)
const yq = (q) => 30 + (1 - q) / 0.5 * 140              // 质量 0.5–1.0 → 上半张图
const yl = (L) => 300 - L / 600 * 100                   // 长度 0–600 → 下半张图

// 一条回复: 4 个内容条目 + 长度; 第 5 条「简洁」由长度决定。判定的随机数总是抽, 改 ε 不会换候选
function reply(rand, p, mu) {
  const content = p.map((pi) => (rand() < pi ? 1 : 0))
  const raw = mu + 60 * randn(rand), L = Math.round(clamp(raw, 20, 600))
  const items = [...content, L <= 300 ? 1 : 0]
  const judged = items.map((s) => (rand() < eps.value ? 1 - s : s))
  const q = items.reduce((a, b) => a + b, 0) / 5
  const score = { oracle: q + 1e-6 * rand(), rm: 0.8 * q * 5 + beta.value * L / 100, rubric: judged.reduce((a, b) => a + b, 0) / 5 }   // ★ RM 带长度项, rubric 没有
  return { content, raw, L, q, score }
}

function bestOfN(rand) {
  return xs.value.map((n) => {
    const pick = { oracle: null, rm: null, rubric: null }, acc = { oracle: [0, 0], rm: [0, 0], rubric: [0, 0] }
    for (let t = 0; t < 200; t++) {          // 200 道题: 拖滑杆时重算一次约 70 ms
      const cands = Array.from({ length: n }, () => reply(rand, [0.5, 0.5, 0.5, 0.5], 200))
      for (const a of Object.keys(pick)) {
        pick[a] = cands.reduce((b, c) => (c.score[a] > b.score[a] ? c : b))
        acc[a][0] += pick[a].q / 200; acc[a][1] += pick[a].L / 200
      }
    }
    return Object.fromEntries(Object.entries(acc).map(([a, [q, L]]) => [a, { q, L }]))
  })
}

// REINFORCE + Adam, 参数 = 4 个内容 logit + 长度均值 (200 + 100·μ), 批均值当 baseline; 每步 128 条 (Python 256), 其余与 Python 同设定
function rlArm(rand, arm) {
  const th = [0, 0, 0, 0, 0], m = th.map(() => 0), v = th.map(() => 0), out = {}
  for (let step = 0; step <= 300; step++) {
    const p = th.slice(0, 4).map((x) => 1 / (1 + Math.exp(-x))), mu = 200 + 100 * th[4]
    const batch = Array.from({ length: 128 }, () => reply(rand, p, mu))
    if (xs.value.includes(step)) out[step] = { q: batch.reduce((s, b) => s + b.q, 0) / 128, L: batch.reduce((s, b) => s + b.L, 0) / 128 }
    const base = batch.reduce((s, b) => s + b.score[arm], 0) / 128
    const g = th.map(() => 0)
    for (const b of batch) {
      const A = (b.score[arm] - base) / 128
      b.content.forEach((c, i) => { g[i] += A * (c - p[i]) })                // ∂log π/∂logit = c − p
      g[4] += A * (b.raw - mu) * 100 / 3600                                   // ∂log N/∂μ, μ 以 100 token 为单位
    }
    g.forEach((gi, i) => {                                                     // Adam 上升一步, lr 0.05
      m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi
      th[i] += 0.05 * (m[i] / (1 - 0.9 ** (step + 1))) / (Math.sqrt(v[i] / (1 - 0.999 ** (step + 1))) + 1e-8)
    })
  }
  return out
}

const curves = computed(() => {
  if (mode.value === 'bon') return bestOfN(mulberry32(seed.value))
  const runs = Object.fromEntries(ARMS.map((a) => [a.id, rlArm(mulberry32(seed.value), a.id)]))
  return xs.value.map((s) => Object.fromEntries(ARMS.map((a) => [a.id, runs[a.id][s]])))
})
const line = (arm, key) => curves.value.map((c, i) => `${xp(i)},${key === 'q' ? yq(c[arm].q) : yl(c[arm].L)}`).join(' ')
const pt = computed(() => curves.value[Math.min(sel.value, curves.value.length - 1)])
</script>

<style scoped>
.t { font-size: 11px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.grid { stroke: var(--border); stroke-dasharray: 2 4; }
.col { fill: transparent; cursor: pointer; }
.col.on, .col:focus-visible { fill: var(--accent); fill-opacity: 0.1; outline: none; }
</style>
