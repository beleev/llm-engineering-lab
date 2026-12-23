<!--
  GAE 实验台: 与 llm_finetune/methods/ppo.py:gae 同一条从后往前的递推。
  只讲一件事: λ 在 TD(0) 和 Monte-Carlo 之间插值 —— λ=0 只信下一步的 V, λ=1 只信真实回报。
  奖励写法同 PPOTrainer: 每个 token 扣 β·KL, verifier 分只落在末 token; 末 token 之后是终止态 (V = 0)。
-->
<template>
  <LabFrame
    title="GAE — 优势估计从 TD(0) 滑到 Monte-Carlo, λ 就是那根滑杆"
    sub="- 模拟什么: 在一条 6-token 回复序列上演示广义优势估计 (GAE) 的反向递推 $A_t = \delta_t + \gamma\lambda A_{t+1}$, 展示 $\lambda \in [0, 1]$ 如何在单步 TD(0) 与 Monte-Carlo 优势之间平滑插值。
  即时奖励规则与 PPOTrainer 一致: 每个位置扣除 $-\beta\cdot\mathrm{KL}$, 验证器给出的 0/1 成败分仅加在最末一个 token 上。
- 图上是什么: 横轴按生成顺序排列 6 个回复位置 o1~o6:
  - 上半区紫色圆点: critic 对各前缀状态给出的价值估值 $V(s_t)$。
  - 下半区柱状图与两种标记: 柱体高度表示当前 GAE 算出的逐位置优势 $A_t$ (正值绿色、负值红色); 空心圆标出单步 TD(0) 残差 $\delta_t$, 黄色菱形标出 Monte-Carlo 优势。
  - 底部数字: 每个位置的即时奖励 $r_t$ 与优势读数 $A_t$。
- 可以做什么: 动手试三组操作:
  - 拖动「GAE λ」滑杆 (0.00~1.00), 观察优势柱顶如何在空心圆与黄色菱形之间移动; 也可调节「折扣 γ」与「KL 系数 β」。
  - 上下拖动任意紫色圆点 (或聚焦后按上下方向键), 单独修改某一步的 critic 估值 $V(s_t)$。
  - 点击「V ≡ 0 (critic 冻结)」将所有估值清零, 或切换「verifier: 全对 / 错」观察末端奖励如何向前回传。
- 应该看到: $\lambda = 0$ 时所有优势柱顶与空心圆重合 (右侧离 TD(0) 偏差为 0); $\lambda = 1$ 时与黄色菱形重合 (离 MC 偏差为 0)。
  点击「V ≡ 0」并取 $\lambda = 1, \gamma = 1$ 时, 6 个位置的优势几乎拉平为同一数值, 丧失逐 token 区分度。"
    module="llm_finetune/methods/ppo.py"
    run="python -m llm_finetune.run_finetune.ppo.train_ppo"
    :challenge="{
      ask: '点击「V ≡ 0 (critic 冻结)」, 并将 λ 与 γ 都拖到 1.00:\n此时 6 个位置的优势 $A_t$ 呈现什么分布? 这种退化状态与 GRPO 给整条回复赋单一序列级优势有什么异同?',
      answer: '结论: 6 个位置的优势 $A_t$ 数值几乎相等, 均近似等于末尾的终局 verifier 得分; 此时 PPO 同样退化为整条回复共享近似恒定的序列级优势, 与 GRPO 的区别只剩基准线是全批均值还是同题组均值。\n- $V \\equiv 0$ 下的递推化简: 单步残差退化为 $\\delta_t = r_t$; 在 $\\lambda = 1, \\gamma = 1$ 下 $A_t = \\sum_{k\\ge 0} r_{t+k}$, 前序各位置都包含同一个末位 0/1 得分, 彼此只差微小的逐位置 KL 惩罚。\n- 经批内白化后的等价性: 当 critic 尚未学出有效前缀区分度时, 经全批减均值除标准差后, PPO 实际退化为带全局批均值基线的序列级 REINFORCE。\n- 本仓库消融对照: 60 步小规模训练中正常 critic 的 $V(s_0)$ 仅解释了 2.5% 的回报方差; 把 critic 冻结 (lr=0) 后留出集 pass@1 为 0.389, 与正常训练 critic 的 PPO (0.381) 落在随机波动范围内。',
    }"
  >
    <template #controls>
      <LabSlider v-model="lam" label="GAE λ" :min="0" :max="1" :step="0.05" :format="(v) => v.toFixed(2)" />
      <LabSlider v-model="gamma" label="折扣 γ" :min="0.5" :max="1" :step="0.05" :format="(v) => v.toFixed(2)" />
      <LabSlider v-model="beta" label="KL 系数 β" :min="0" :max="0.5" :step="0.01" :format="(v) => v.toFixed(2)" />
      <div class="row">
        <button type="button" :class="{ active: R === 1 }" @click="R = 1">verifier: 全对 (R=1)</button>
        <button type="button" :class="{ active: R === 0 }" @click="R = 0">verifier: 错 (R=0)</button>
        <button type="button" @click="V = V.map(() => 0)">V ≡ 0 (critic 冻结)</button>
        <button type="button" @click="reseed">换一组 V</button>
      </div>
    </template>

    <svg ref="svgEl" viewBox="0 0 640 350" role="group" aria-label="每个 token 的估值 V 与优势 A">
      <text x="8" y="16" class="t">V(s_t)  拖动</text>
      <line x1="60" :y1="VY(0)" x2="630" :y2="VY(0)" class="axis" />
      <text x="8" y="205" class="t">A_t</text>
      <line x1="60" :y1="AY(0)" x2="630" :y2="AY(0)" class="axis" />
      <g v-for="(c, t) in cols" :key="t">
        <text :x="X(t)" y="344" text-anchor="middle" class="t">o{{ t + 1 }} · r={{ c.r.toFixed(2) }}</text>
        <!-- ★ 拖动 = 改 critic 对这个前缀的估值 -->
        <circle
          class="draggable" :cx="X(t)" :cy="VY(V[t])" r="9" fill="var(--accent)"
          tabindex="0" role="slider" :aria-label="`V(s_${t})`" :aria-valuenow="V[t].toFixed(2)" aria-valuemin="-1.5" aria-valuemax="1.5"
          @pointerdown="start($event, { svg: svgEl, onMove: ({ y }) => setV(t, (VY(0) - y) / SV) })"
          @keydown.up.prevent="setV(t, V[t] + 0.1)" @keydown.down.prevent="setV(t, V[t] - 0.1)"
        />
        <text :x="X(t) + 13" :y="VY(V[t]) + 4" class="v">{{ V[t].toFixed(2) }}</text>
        <rect :x="X(t) - 18" :width="36" :y="Math.min(AY(0), AY(c.A))" :height="Math.abs(AY(c.A) - AY(0))" rx="2"
          :fill="c.A >= 0 ? 'var(--left)' : 'var(--danger)'" opacity="0.75" />
        <circle :cx="X(t)" :cy="AY(c.td)" r="4.5" fill="none" stroke="var(--text)" stroke-width="1.5" />
        <path :d="`M ${X(t)} ${AY(c.mc) - 6} l 6 6 l -6 6 l -6 -6 z`" fill="none" stroke="var(--warn)" stroke-width="1.5" />
        <text :x="X(t)" y="328" text-anchor="middle" class="v">A={{ c.A.toFixed(2) }}</text>
      </g>
    </svg>

    <template #stats>
      <div class="kv"><span><Tex text="离 TD(0) 多远: $\max_t |A_t - \delta_t|$" /></span><b :class="dTD < 1e-9 ? 'good' : ''">{{ dTD.toFixed(3) }}</b></div>
      <div class="kv"><span><Tex text="离 MC 多远: $\max_t |G_t - \mathrm{MC}_t|$" /></span><b :class="dMC < 1e-9 ? 'good' : ''">{{ dMC.toFixed(3) }}</b></div>
      <div class="kv"><span><Tex text="首 token 优势 $A_0$" /></span><b>{{ cols[0].A.toFixed(3) }}</b></div>
      <div class="kv"><span>逐 token 的 A 差多少 (max − min)</span><b :class="spread < 0.05 ? 'bad' : 'good'">{{ spread.toFixed(3) }}</b></div>
      <div class="lab-note">
        <p><Tex text="单步时序差分误差定义为 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$, 即当前即时奖励加上折现后下一状态估值与当前状态原估值 $V(s_t)$ 之差; $\delta_t$ 为正表明当前生成的 token 使期望回报超出了 critic 原先的预期。" /></p>
        <p><Tex text="GAE 满足反向递推关系 $A_t = \delta_t + \gamma\lambda A_{t+1}$, 自末尾 token 向前逐位置回传 (终止状态后定义 $V = 0$); 系数 $\lambda$ 控制后续步骤的 TD 误差向前回传的衰减比例, 取 0 时仅保留当前单步误差, 取 1 时无衰减回传全部后续误差。" /></p>
        <p>脚本单元测试验证条件 (随机采样 r 与 V, 折扣因子 γ 取 0.9):</p>
        <ul class="pts">
          <li>λ=0 与 TD(0) 误差 0.0e+00。</li>
          <li>λ=1 与 MC 回报误差 4.8e-07。</li>
        </ul>
        <p>实际训练超参数配置取 γ 为 1、λ 为 0.95、β 为 0.02。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import Tex from '@/components/Tex.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, mulberry32, range } from '@/utils/labmath.js'

const C = 6, SV = 40, SA = 40
const KL = [0.4, 0.1, 0.9, 0.3, 0.6, 0.2]            // 每个 token 的 log π_old − log π_ref (示意值)
const X = (t) => 100 + t * 94
const VY = (v) => 100 - v * SV                       // V 图: 0 在 y=100
const AY = (a) => 255 - clamp(a, -1.9, 1.9) * SA     // A 图: 0 在 y=255, 超出的截断显示

const lam = ref(0.95), gamma = ref(1), beta = ref(0.02), R = ref(1), seed = ref(1)
const svgEl = ref(null)
const { start } = useDrag()
const draw = (s) => { const rand = mulberry32(s * 977); return range(C).map((t) => +(0.2 + 0.1 * t + (rand() - 0.5) * 0.6).toFixed(2)) }
const V = ref(draw(1))
const reseed = () => { seed.value++; V.value = draw(seed.value) }
const setV = (t, v) => { V.value = V.value.map((x, k) => (k === t ? clamp(Math.round(v * 20) / 20, -1.5, 1.5) : x)) }

const cols = computed(() => {
  const r = KL.map((k, t) => -beta.value * k + (t === C - 1 ? R.value : 0))   // ★ 分数只落在末 token
  const g = gamma.value, out = Array(C)
  let run = 0, nextV = 0, mc = 0                     // 末 token 之后是终止态: V = 0
  for (let t = C - 1; t >= 0; t--) {
    const td = r[t] + g * nextV - V.value[t]
    run = td + g * lam.value * run                   // ★ GAE 递推, 与 ppo.py:gae 同一行
    mc = r[t] + g * mc
    out[t] = { r: r[t], td, A: run, G: run + V.value[t], mc: mc - V.value[t], MC: mc }
    nextV = V.value[t]
  }
  return out
})
const dTD = computed(() => Math.max(...cols.value.map((c) => Math.abs(c.A - c.td))))
const dMC = computed(() => Math.max(...cols.value.map((c) => Math.abs(c.G - c.MC))))
const spread = computed(() => { const a = cols.value.map((c) => c.A); return Math.max(...a) - Math.min(...a) })
</script>

<style scoped>
.t { font-size: 11px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.v { font-size: 11px; fill: var(--text); font-family: "SF Mono", Menlo, monospace; }
.axis { stroke: var(--border-strong); stroke-dasharray: 3 3; }
</style>
