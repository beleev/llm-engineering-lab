<!--
  DoRA 实验台: 权重 = 幅度 m × 方向 V/‖V‖。
  只讲一件事: LoRA 用一个增量 (ΔV) 同时改长度和方向, 两者耦合在一起;
  DoRA 让低秩更新 ΔV 只管方向, 另设一个可训标量 m 只管长度 —— 沿径向拖动 ΔV 时 DoRA 的结果保持不变。
  这里画的是权重矩阵里的一个权重向量 (2 维); 真实 DoRA 对每个向量各存一个 m (本仓库按输出行)。
-->
<template>
  <LabFrame
    title="DoRA — 把权重向量拆成「长度」和「方向」, 分别独立调节"
    sub="- 模拟什么: 抽取单行权重向量投影到二维平面, 对比标准 LoRA 的直接加法 $w_0 + \Delta V$ 与 DoRA 的幅度方向解耦 $m \cdot V / \|V\|$ (其中 $V = w_0 + \Delta V$)。
- 图上是什么: 平面内从原点出发的三支权重箭头与两条虚线同心圆:
  - 灰色箭头与黄色 ★: 灰色箭头是冻结的初始权重 $w_0$ (灰色圆半径为 $\|w_0\|$), 黄色星号是目标权重位置。
  - 紫色圆点与粉色箭头: 紫色圆点是 $w_0 + \Delta V$ 的末端, LoRA 的粉色箭头直接停在紫色圆点处。
  - 绿色箭头与绿色虚线圆: DoRA 的输出权重, 方向沿紫色圆点所在的虚线射线, 模长由绿色圆半径 $m$ 独立决定。
- 可以做什么: 动手试三件事:
  - 点击顶部三个「目标」预设按钮, 切换纯旋转 35°、纯放大 1.4×、或旋转 25° 且缩到 0.7× 三种目标。
  - 拖动图中的紫色圆点 (或聚焦后按方向键) 改变低秩增量 $\Delta V$, 特别是沿着原点出发的虚线射线往复拖动。
  - 拖动「DoRA 幅度 m」滑杆单独改变绿色箭头模长, 或点「复位」回到初始状态。
- 应该看到: 沿虚线射线往复拖动紫色圆点时, LoRA 的粉色箭头随之伸缩, 右侧 $\Delta M$ 跟着变动; 而 DoRA 的绿色箭头完全保持不变, 因为除以 $\|V\|$ 消除了径向长度变化。"
    module="llm_finetune/methods/dora.py"
    run="python -m llm_finetune.run_finetune.dora.train_dora"
    :challenge="{
      ask: '选中「目标: 只转 35°」, 依次验证:\n1. 只拖动紫色圆点让 LoRA 距目标小于 0.05, 紫色圆点必须放在哪里?\n2. 让紫色圆点沿着过目标的虚线射线往复移动, DoRA 的绿色箭头会动吗? 这说明损失对 $\\Delta V$ 的梯度指向什么方向?',
      answer: '结论: LoRA 必须把紫色圆点精确放在黄色星号邻域内; 而沿射线移动紫色圆点时 DoRA 的绿色箭头保持静止, 说明损失对 $\\Delta V$ 的梯度严格正交于当前向量 $V$。\n- LoRA 的模长方向耦合: LoRA 输出就是 $w_0 + \\Delta V$, 想「只转角度不改长度」必须同时命中角度与半径约束, 稍偏一点模长 $\\Delta M$ 就会跟着波动。\n- DoRA 的径向不变性: DoRA 计算 $W^\\prime = m \\cdot V / \\|V\\|$, 沿射线移动紫色圆点只改变 $\\|V\\|$, 在归一化时被完全抵消。\n- 正交切向梯度: 对单位归一化求导可知, 传给 $V$ 的梯度自动投影到与 $V$ 垂直的切向上, 让低秩旁路容量专注于方向旋转, 模长伸缩则交给每行独立的标量 $m$。\n代价与收益: 每层仅多出 $d_{\\text{out}}$ 个幅度参数, 推理前同样可合并回单个线性层实现零延迟; 本仓库 $r = 8$、3 种子平均实测留出集 EM 从 LoRA 的 0.382 升至 0.522。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="(t, k) in TARGETS" :key="k" type="button" :class="{ active: tgt === k }" @click="tgt = k">{{ t.name }}</button>
        <button type="button" @click="reset">复位 (ΔV = 0, m = ‖w₀‖)</button>
      </div>
      <LabSlider v-model="m" label="DoRA 幅度 m" :min="0.5" :max="4.5" :step="0.05" :format="(v) => v.toFixed(2)" />
    </template>

    <svg ref="svgEl" viewBox="0 0 640 380" role="group" aria-label="二维权重向量的幅度与方向分解">
      <defs>
        <marker v-for="c in ['text-dim', 'right', 'left']" :id="'ah-' + c" :key="c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0,0 L10,5 L0,10 Z" :fill="`var(--${c})`" />
        </marker>
      </defs>
      <circle :cx="OX" :cy="OY" :r="N0 * SC" fill="none" stroke="var(--border-strong)" stroke-dasharray="3 4" />
      <circle :cx="OX" :cy="OY" :r="m * SC" fill="none" stroke="var(--left)" stroke-dasharray="2 5" opacity="0.7" />
      <text :x="OX + 4" :y="OY - m * SC - 4" class="t" fill="var(--left)">半径 m</text>
      <!-- 从原点过紫点的射线: DoRA 只看这条线的方向 -->
      <line :x1="OX" :y1="OY" :x2="px(ray)[0]" :y2="px(ray)[1]" stroke="var(--accent)" stroke-width="0.8" stroke-dasharray="2 3" />
      <line v-for="a in arrows" :key="a.id" :x1="OX" :y1="OY" :x2="px(a.v)[0]" :y2="px(a.v)[1]" :stroke="`var(--${a.c})`" :stroke-width="a.w" :marker-end="`url(#ah-${a.c})`" />
      <line :x1="px(W0)[0]" :y1="px(W0)[1]" :x2="px(v)[0]" :y2="px(v)[1]" stroke="var(--accent)" stroke-width="1.5" />
      <text v-for="a in arrows" :key="'l' + a.id" :x="px(a.v)[0] + 8" :y="px(a.v)[1] + a.dy" class="t" :fill="`var(--${a.c})`">{{ a.id }}</text>
      <text :x="px(target)[0]" :y="px(target)[1] + 6" text-anchor="middle" class="star">★</text>
      <!-- ★ 手放在 ΔV 上 -->
      <circle
        class="draggable" :cx="px(v)[0]" :cy="px(v)[1]" r="9" fill="var(--accent)" stroke="var(--bg-card)" stroke-width="2"
        tabindex="0" role="slider" aria-label="w₀+ΔV 的位置, 方向键移动" :aria-valuenow="v[0]" aria-valuemin="-1" aria-valuemax="7"
        @pointerdown="start($event, { svg: svgEl, onMove: ({ x, y }) => setV((x - OX) / SC, (OY - y) / SC) })"
        @keydown.right.prevent="setV(v[0] + 0.1, v[1])" @keydown.left.prevent="setV(v[0] - 0.1, v[1])"
        @keydown.up.prevent="setV(v[0], v[1] + 0.1)" @keydown.down.prevent="setV(v[0], v[1] - 0.1)"
      />
      <text :x="px(v)[0] + 12" :y="px(v)[1] - 10" class="t" fill="var(--accent)">w₀+ΔV</text>
    </svg>

    <template #stats>
      <table class="cmp">
        <thead><tr><th></th><th>LoRA</th><th>DoRA</th></tr></thead>
        <tbody>
          <tr><td><Tex text="长度变化 $\Delta M$" /></td><td class="mono">{{ sg(lora.dM) }}</td><td class="mono">{{ sg(dora.dM) }}</td></tr>
          <tr><td><Tex text="方向变化 $\Delta D$" /></td><td class="mono">{{ lora.dD.toFixed(1) }}°</td><td class="mono">{{ dora.dD.toFixed(1) }}°</td></tr>
        </tbody>
      </table>
      <div class="kv"><span>LoRA 距目标 (粉色箭头尖到黄色星号)</span><b :class="lora.err < 0.05 ? 'good' : 'bad'">{{ lora.err.toFixed(3) }}</b></div>
      <div class="kv"><span>DoRA 距目标 (绿色箭头尖到黄色星号)</span><b :class="dora.err < 0.05 ? 'good' : 'bad'">{{ dora.err.toFixed(3) }}</b></div>
      <div class="lab-note">
        <ul class="pts">
          <li><b>LoRA:</b> 两行数字由同一个紫色圆点同时决定, 改变其中一个另一个必然跟着变动, 想「只转角度不改模长」就必须把紫色圆点摆在圆弧上。</li>
          <li><b>DoRA:</b> <Tex text="幅度与方向解耦后, 方向旋转角 $\Delta D$ 仅由紫色圆点所在射线决定, 幅度增量 $\Delta M = m - \|w_0\|$ 仅由幅度滑杆 $m$ 决定, 两组参数互不干扰。" /></li>
        </ul>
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
import { clamp } from '@/utils/labmath.js'

const OX = 90, OY = 330, SC = 72
const W0 = [2.6, 1.0], N0 = Math.hypot(...W0)
const rot = ([x, y], deg) => { const a = deg * Math.PI / 180; return [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)] }
const TARGETS = [
  { name: '目标: 只转 35°', v: rot(W0, 35) },
  { name: '目标: 只放大 1.4×', v: W0.map((x) => x * 1.4) },
  { name: '目标: 转 25° 且缩到 0.7×', v: rot(W0, 25).map((x) => x * 0.7) },
]
const px = ([x, y]) => [OX + x * SC, OY - y * SC]

const V_INIT = [3.2, 1.9]       // 初始就带一点 ΔV: 三支箭头分得开, 一打开就看得到 LoRA 和 DoRA 的差别
const v = ref([...V_INIT])      // w₀ + ΔV
const m = ref(Math.round(N0 * 20) / 20)
const tgt = ref(0)
const svgEl = ref(null)
const { start } = useDrag()

const setV = (x, y) => { const p = [clamp(x, -1, 7.4), clamp(y, -0.5, 4.4)]; if (Math.hypot(...p) > 0.2) v.value = p.map((c) => Math.round(c * 50) / 50) }
const reset = () => { v.value = [...W0]; m.value = Math.round(N0 * 20) / 20 }

const target = computed(() => TARGETS[tgt.value].v)
const unit = computed(() => { const n = Math.hypot(...v.value); return v.value.map((c) => c / n) })
const doraW = computed(() => unit.value.map((c) => c * m.value))      // ★ W′ = m · V/‖V‖
const ray = computed(() => unit.value.map((c) => c * 7.6))

const measure = (w) => ({
  dM: Math.hypot(...w) - N0,
  dD: Math.acos(clamp((w[0] * W0[0] + w[1] * W0[1]) / (Math.hypot(...w) * N0), -1, 1)) * 180 / Math.PI,
  err: Math.hypot(w[0] - target.value[0], w[1] - target.value[1]),
})
const lora = computed(() => measure(v.value))                          // LoRA: W′ = w₀ + ΔV
const dora = computed(() => measure(doraW.value))
const arrows = computed(() => [
  // dy 错开: 复位后三支箭头重合, 标签仍然一行一个 (紫点自己的标签在 −10)
  { id: 'w₀', v: W0, c: 'text-dim', w: 2, dy: 30 },
  { id: 'LoRA', v: v.value, c: 'right', w: 2, dy: 16 },
  { id: 'DoRA', v: doraW.value, c: 'left', w: 3, dy: -24 },
])
const sg = (x) => (x >= 0 ? '+' : '') + x.toFixed(2)
</script>

<style scoped>
.t { font-size: 11px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.star { font-size: 18px; fill: var(--warn); }
.cmp { width: 100%; border-collapse: collapse; font-size: 12px; }
.cmp th, .cmp td { border-bottom: 1px dashed var(--border); padding: 4px 6px; text-align: right; color: var(--text); }
.cmp th:first-child, .cmp td:first-child { text-align: left; color: var(--text-muted); }
.cmp th { color: var(--text-muted); font-weight: 500; }
</style>
