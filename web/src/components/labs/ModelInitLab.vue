<!--
  初始化实验台: 为什么"刚建好的模型"第一步 loss 应该 ≈ ln V, 以及绑权重 + std=1 怎么把它炸到 250。
  对应 llm_models/utils/init.py: std=0.02 时 LLaMA 首步 CE 7.073 (run_models/language_models/llama/README.md 实测), ln 1000 = 6.908。
-->
<template>
  <LabFrame
    title="初始化 — 刚建好的模型, 第 1 步 loss 该是多少?"
    sub="- 模拟什么: 模拟顶层归一化隐状态与输出头 lm_head 做点积算出首步 logits 的过程, 绘制首步交叉熵损失 (CE) 随嵌入初始化标准差 $\sigma$ 变化的双对数曲线, 并对比开启与关闭权重绑定的差异。
  对应 llm_models/utils/init.py 中的统一初始化约定 ($\sigma = 0.02$)。
- 图上是什么: 一张双对数坐标曲线图:
  - 横纵轴与曲线: 横轴为初始化标准差 $\sigma$, 纵轴为第 1 步 CE (均为对数刻度); 实线是各 $\sigma$ 下随机抽样 24 组 logits 算出的平均首步 CE。
  - 绿色虚线与可拖圆点: 绿色虚线标出均匀随机预测的理论基准 $\ln V$; 曲线上的圆点对应当前 $\sigma$, 支持直接拖动。
- 可以做什么: 动手试三件事:
  - 点击两个快捷按钮在 $\sigma = 1$ (PyTorch nn.Embedding 默认值) 与 $\sigma = 0.02$ (本仓库 init_weights 默认值) 之间切换, 或直接拖动曲线上的圆点。
  - 点击「绑权重」按钮切换 lm_head 与输入 embedding 是否共享权重矩阵。
  - 拖动「模型宽度 d」与「词表大小 V」滑杆, 观察异常初始化下的首步 CE 怎样随宽度放大。
- 应该看到: 默认配置 ($\sigma = 1$、$d = 256$、$V = 1000$、开启绑权重) 下, 首步 CE 高达约 250, 远超理论基准 $\ln V = 6.91$。
  即使关掉绑权重, $\sigma = 1$ 时的其余 logit 标准差 $\sigma \sqrt{d}$ 仍高达 16, 首步 CE 依然在数十量级; 只有把 $\sigma$ 降到 0.02, 首步 CE 才会回落到约 7.1, 贴近 $\ln V$ 参考线。"
    module="llm_models/utils/init.py"
    run="python -m llm_models.run_models.language_models.llama.train_llama"
    :challenge="{
      ask: '保持 $\\sigma = 1$ 不变, 只关掉「绑权重」, 首步 CE 会回到 $\\ln V$ 吗?\n为什么官方 LLaMA 既不绑权重、也不乘 $\\sqrt{d}$, 却不会出现首步 loss 异常偏高的问题?',
      answer: '结论: 不会回到 $\\ln V$, 关掉绑权重后首步 CE 仍高达十几到二十几。\n两层原因如下:\n- 其余候选 logit 方差仍然过大: 关掉绑权重虽然消除了给输入 token 自身打出 $\\sigma \\cdot d$ 高分的自内积偏置, 但其余候选词 logit 的标准差仍为 $\\sigma \\cdot \\sqrt{d} = 1 \\times 16 = 16$。随机词之间的分差高达十几分, softmax 输出依然高度尖锐, 对真实目标词的交叉熵远高于 $\\ln V$。\n- 缩小初始化标准差才是根本解法: 把 $\\sigma$ 从 1 降到 0.02 后, 候选 logit 标准差降到 $0.02 \\times 16 \\approx 0.32$, 就算绑了权重自内积也只有 $0.02 \\times 256 \\approx 5.1$, 初始预测分布回到近似均匀状态, 首步 CE 落回 $\\ln V$ 附近。\n官方与本仓库的 LLaMA 都采用 $\\sigma = 0.02$ 初始化 (见 utils/init.py), 从源头压住了初始 logit 尺度, 因此无论是否绑定权重都不会在起步阶段浪费训练步去纠正过度自信的随机预测。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: tied }" @click="tied = !tied">绑权重 lm_head = embedding: {{ tied ? '开' : '关' }}</button>
        <button type="button" @click="logSigma = Math.log10(0.02)">σ = 0.02 (本仓库 init_weights 用的值)</button>
        <button type="button" @click="logSigma = 0">σ = 1 (PyTorch nn.Embedding 默认)</button>
        <button type="button" @click="seed++">换一组随机权重</button>
      </div>
      <LabSlider v-model="logSigma" label="嵌入初始化 σ (随机权重的标准差)" :min="-2.5" :max="0.3" :step="0.05" :format="(v) => (10 ** v).toPrecision(2)" />
      <LabSlider v-model="d" label="模型宽度 d" :min="32" :max="512" :step="32" />
      <LabSlider v-model="V" label="词表大小 V" :min="100" :max="2000" :step="100" />
    </template>

    <svg :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="首步交叉熵随初始化标准差的变化曲线, 曲线上的圆点可拖">
      <line :x1="PAD" :x2="W - 8" :y1="yOf(lnV)" :y2="yOf(lnV)" class="ref" />
      <text :x="W - 10" :y="yOf(lnV) - 5" class="lbl" text-anchor="end">ln V = {{ lnV.toFixed(2) }} (均匀随机预测)</text>
      <polyline :points="curve" class="curve" />
      <!-- ★ 直接拖这个点改 σ: 手放在被解释的那个量上 -->
      <circle
        :cx="xOf(logSigma)" :cy="yOf(ce)" r="8" class="knob draggable" tabindex="0" role="slider"
        aria-label="拖动改变初始化标准差" :aria-valuenow="sigma"
        @pointerdown="drag.start($event, { svg: $event.target.ownerSVGElement, onMove: ({ x }) => (logSigma = clamp(sOf(x), -2.5, 0.3)) })"
        @keydown.left.prevent="logSigma = clamp(logSigma - 0.05, -2.5, 0.3)"
        @keydown.right.prevent="logSigma = clamp(logSigma + 0.05, -2.5, 0.3)"
      />
      <text v-for="t in [-2, -1, 0]" :key="t" :x="xOf(t)" :y="H - 6" class="lbl" text-anchor="middle">σ = {{ 10 ** t }}</text>
      <text :x="4" :y="14" class="lbl">首步 CE (对数轴)</text>
    </svg>

    <template #stats>
      <div class="kv"><span>首步 CE (随机抽 24 组取平均)</span><b :class="ok ? 'good' : 'bad'">{{ ce.toFixed(2) }}</b></div>
      <div class="kv"><span><Tex text="$\ln V$ (均匀随机预测时的 CE)" /></span><b>{{ lnV.toFixed(2) }}</b></div>
      <div class="kv"><span><Tex text="绑权重时「自己」的 logit $\approx \sigma \cdot d$" /></span><b>{{ tied ? (sigma * d).toFixed(1) : '— (没绑, 这一项不存在)' }}</b></div>
      <div class="kv"><span><Tex text="其余 logit 的标准差 $\sigma \cdot \sqrt{d}$" /></span><b>{{ (sigma * Math.sqrt(d)).toFixed(2) }}</b></div>
      <p class="lab-note">
        <Tex :text="ok ? '✓ 接近 $\\ln V$: 模型从近似均匀分布起步, 后续 loss 下降真实反映学到了语料规律。'
              : '✗ 远高于 $\\ln V$: 模型在初始步就对错误 token 给出极高置信度, 前期 loss 下降只是在纠正初始化偏置。'" />
      </p>
      <div class="lab-note">
        <p><Tex text="简化假设: 最后一层归一化输出的 hidden 向量范数约为 $\sqrt{d}$, 且受残差连接传递影响, 其方向仍与输入 token 的 embedding 保持接近。该近似模型复现了本仓库的实测读数:" /></p>
        <ul class="pts">
          <li><Tex text="当 $\sigma = 1$、$d = 256$、$V = 1000$ 时, 首步 CE 约为 250。" /></li>
          <li><Tex text="当 $\sigma = 0.02$ 时, 首步 CE 约为 7.1。" /></li>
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
import { clamp, mulberry32, randn, range } from '@/utils/labmath.js'

const logSigma = ref(0)
const d = ref(256)
const V = ref(1000)
const tied = ref(true)
const seed = ref(1)
const drag = useDrag()

const sigma = computed(() => 10 ** logSigma.value)
const lnV = computed(() => Math.log(V.value))

// 首步 CE 的蒙特卡洛估计: 目标 token 是随机的 (几乎从不等于输入 token 自己)
const ceAt = (sig, dd, vv, isTied, sd) => {
  const rand = mulberry32(sd * 7919)
  const spread = sig * Math.sqrt(dd) // 其余 logit ~ N(0, σ²·d): |h| ≈ √d, 每个嵌入分量 std = σ
  let total = 0
  const trials = 24
  for (let t = 0; t < trials; t++) {
    const logits = range(vv).map(() => spread * randn(rand))
    if (isTied) logits[0] = sig * dd        // ★ h · e_self = √d · |e_self| ≈ √d · σ√d = σ·d
    const target = logits[1]                // 正确答案是"别的某个 token"
    const m = Math.max(...logits)
    total += m + Math.log(logits.reduce((s, z) => s + Math.exp(z - m), 0)) - target
  }
  return total / trials
}
const ce = computed(() => ceAt(sigma.value, d.value, V.value, tied.value, seed.value))
const ok = computed(() => Math.abs(ce.value - lnV.value) < 0.5) // 与 train 脚本里的断言同一阈值

// ── 画图: x = log10 σ, y = log CE ─────────────────────────────────
const W = 520, H = 260, PAD = 34
const xOf = (ls) => PAD + ((ls + 2.5) / 2.8) * (W - PAD - 12)
const sOf = (x) => ((x - PAD) / (W - PAD - 12)) * 2.8 - 2.5
const yOf = (c) => H - 24 - (Math.log(clamp(c, 3, 1500) / 3) / Math.log(500)) * (H - 48)
const curve = computed(() =>
  range(57).map((i) => {
    const ls = -2.5 + i * 0.05
    return `${xOf(ls)},${yOf(ceAt(10 ** ls, d.value, V.value, tied.value, seed.value))}`
  }).join(' '))
</script>

<style scoped>
.ref { stroke: var(--left); stroke-dasharray: 5 4; stroke-width: 1.5; }
.curve { fill: none; stroke: var(--accent); stroke-width: 2; }
.knob { fill: var(--accent); stroke: var(--bg); stroke-width: 2; }
.knob:focus-visible { outline: none; stroke: var(--warn); stroke-width: 3; }
.lbl { fill: var(--text-dim); font-size: 11px; font-family: "SF Mono", Menlo, monospace; }
</style>
