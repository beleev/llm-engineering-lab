<!--
  浮点数轴 (对应 llm_train/core/numerics.py + m06_mixed_precision)。
  只讲一件事: 一个浮点格式 = 一段可表示范围 + 一个相对精度; 梯度分布落在范围外的部分会变 0 或 Inf, loss scale 就是把分布整体平移进范围。
-->
<template>
  <LabFrame
    title="浮点数轴 — 一批梯度落在哪个格式的范围里, loss scale 把它们挪进去"
    sub="- 模拟什么: 把 FP32、BF16、FP16、FP8 E5M2 与 E4M3 五种格式的可表示范围, 同乘上 loss scale 后的梯度幅值直方图画在同一条对数数轴上。
  直观对比哪些梯度会下溢归零、哪些会上溢, 以及单个数值在量化网格上的舍入误差。
- 图上是什么: 横轴是数值绝对值 $|x|$ 的对数刻度 ($10^{-12} \sim 10^{8}$):
  - 顶部直方图: 整批梯度乘上 loss scale 后的分布; 落在当前格式范围外的下溢与上溢部分显示为红色。
  - 下方五条色带: 深色段为保持恒定相对精度的正规数 (normal) 区间, 左侧浅色段为精度递减的非正规数 (subnormal) 过渡区间; FP32 与 BF16 的真实边界远超画布两端, 已标注在行首。
  - 带黄色圆点的竖线: 可拖动的单值探针, 用来查看具体数值在当前格式下的左右相邻格点与舍入结果。
- 可以做什么: 动手试三件事:
  - 点击格式按钮或图中的色带切换浮点格式, 观察色带覆盖范围的变化。
  - 拖动「loss scale」($2^0 \sim 2^{24}$) 或「梯度典型量级」, 把顶部梯度直方图整体移入选中色带内。
  - 左右拖动带黄色圆点的探针竖线 (或聚焦后按左右方向键), 对比同一数值在 FP16 与 BF16 下的相邻格点间距和相对误差。
- 应该看到: 选 FP16 且 loss scale 为 $2^0$ 时, 直方图左半截大量小梯度下溢归零; 把 scale 调到 $2^{10} \sim 2^{14}$ 时下溢与溢出比例都降到接近 0, 继续调大右尾又会触发上溢。
  切到 BF16 后, 色带直接覆盖整段梯度分布, 不加 loss scale 也不会下溢, 代价是探针处的相邻格点间距比 FP16 宽 8 倍。"
    module="llm_train/m06"
    run="python -m llm_train.m06_mixed_precision.demo"
    :challenge="{
      ask: '依次做三步实验, 每一步动手前先预测结果:\n1. 选中 FP16, 当 loss scale = 2^0 时大约多少比例的梯度会下溢成 0?\n2. 把 loss scale 调到哪个区间能让下溢和上溢同时接近 0?\n3. 切换到 BF16 后还需要调 loss scale 吗?',
      answer: '结论: FP16 在 scale = 1 时有约两成以上的小梯度下溢归零; 把 scale 调到 $2^{10} \\sim 2^{14}$ 最稳妥; 换用 BF16 后无需 loss scale。\n原因拆解:\n- FP16 为什么会下溢: 5 位指数 + 10 位尾数下, 最小正规数为 $2^{-14} \\approx 6\\times 10^{-5}$, 最小非零非正规数仅为 $2^{-24} \\approx 6\\times 10^{-8}$。\n  默认梯度中心在 $10^{-6}$, 左尾大量元素小于 $6\\times 10^{-8}$, 在图上显示为左侧红色柱。\n- 安全缩放窗口: 乘上 $2^{10} \\sim 2^{14}$ 相当于把梯度分布整体右移 3~4 个数量级, 整批梯度正好落进 FP16 色带内; 若继续放大越过右端上限 65504, 哪怕出现一个 Inf 也会污染整步更新。\n  动态 loss scaling 的任务就是自动寻找这个窗口: 检出溢出就跳过本步并把 scale 减半, 连续多步正常再翻倍 (m06 在 24 步内自动跳过 5 次溢出并正常收敛)。\n- BF16 的取舍: 保留与 FP32 相同的 8 位指数位, 动态范围直达 $\\sim 10^{\\pm 38}$, 无需 loss scale; 代价是尾数只有 7 位, 把黄色探针停在同一位置对比可见 BF16 的格点间距是 FP16 的 8 倍。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="(f, key) in FMT" :key="key" type="button" :class="{ active: fmt === key }" @click="fmt = key">{{ f.name }}</button>
      </div>
      <LabSlider v-model="logScale" label="loss scale" :min="0" :max="24" :format="(k) => '2^' + k" />
      <LabSlider v-model="gradMu" label="梯度典型量级" :min="-9" :max="-2" :step="0.5" :format="(v) => '1e' + v" />
    </template>

    <svg ref="svg" :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="各浮点格式的可表示范围与梯度直方图; 色带可选, 竖线可拖">
      <g v-for="t in ticks" :key="t">
        <line :x1="px(t)" :x2="px(t)" :y1="HIST_H" :y2="H - 18" class="grid" />
        <text :x="px(t)" :y="H - 5" class="tick" text-anchor="middle">1e{{ t }}</text>
      </g>
      <rect
        v-for="(b, i) in hist" :key="i" :x="px(b.x0)" :width="Math.max(0.5, px(b.x1) - px(b.x0) - 0.5)"
        :y="HIST_H - b.h * (HIST_H - 8)" :height="b.h * (HIST_H - 8)"
        :class="['hbar', b.state]"
      />
      <g v-for="(f, key, i) in FMT" :key="key" class="band" :class="{ sel: fmt === key }" tabindex="0" role="button" :aria-label="`选中 ${f.name}`" @click="fmt = key" @keydown.enter="fmt = key">
        <rect :x="0" :y="rowY(i) - 2" :width="W" :height="ROW - 2" class="hit" />
        <rect :x="px(log10(f.minSub))" :width="px(log10(f.minNorm)) - px(log10(f.minSub))" :y="rowY(i) + 3" :height="ROW - 12" :fill="f.color" opacity="0.3" />
        <rect :x="px(log10(f.minNorm))" :width="px(log10(f.max)) - px(log10(f.minNorm))" :y="rowY(i) + 3" :height="ROW - 12" :fill="f.color" opacity="0.85" />
        <text :x="6" :y="rowY(i) + ROW / 2 - 2" class="fname">{{ f.name }}</text>
        <text :x="6" :y="rowY(i) + ROW / 2 + 9" class="frange">{{ f.minSub.toExponential(0) }} ~ {{ f.max.toExponential(1) }}</text>
      </g>
      <!-- ★ 可拖的数值 -->
      <g class="draggable focus-inset" tabindex="0" role="slider" aria-label="被考察的数值" :aria-valuenow="logV"
        @pointerdown="start($event, { svg, onMove: ({ x }) => (logV = clamp(pxInv(x), LO, HI)) })"
        @keydown.right.prevent="logV = Math.min(HI, logV + 0.25)" @keydown.left.prevent="logV = Math.max(LO, logV - 0.25)">
        <rect :x="px(logV) - 10" :y="0" width="20" :height="H - 18" fill="transparent" />
        <line :x1="px(logV)" :x2="px(logV)" :y1="4" :y2="H - 18" class="probe" />
        <circle :cx="px(logV)" :cy="HIST_H" r="6" class="probe-dot" />
      </g>
    </svg>

    <template #stats>
      <!-- 前两行读竖线上的那个数, 后两行读整批梯度 -->
      <div class="kv"><span>探针 x = {{ sci(value) }} 在 {{ F.name }} 里的左 / 右邻居 (紧挨着它的两个可表示值)</span><b class="nb">{{ sci(nb.lo) }} / {{ sci(nb.hi) }}</b></div>
      <div class="kv"><span>x 实际会存成 (相对误差 {{ nb.err >= 1 ? '100' : (nb.err * 100).toPrecision(2) }}%)</span><b class="nb" :class="nb.q === 0 || !isFinite(nb.q) || nb.err > 0.05 ? 'bad' : 'good'">{{ nb.q === 0 ? '0 (下溢)' : isFinite(nb.q) ? sci(nb.q) : (F.saturate ? '饱和' : 'Inf (溢出)') }}</b></div>
      <div class="kv"><span>整批梯度 × scale 后变 0 的比例 (直方图左侧红色)</span><b :class="frac.under > 0.01 ? 'bad' : 'good'">{{ (frac.under * 100).toFixed(1) }}%</b></div>
      <div class="kv"><span>整批梯度 × scale 后溢出的比例 (直方图右侧红色)</span><b :class="frac.over > 0 ? 'bad' : 'good'">{{ (frac.over * 100).toFixed(1) }}%</b></div>
      <p class="lab-note">指数位决定色带多长 (范围), 尾数位决定邻居多密 (精度)。当前格式 {{ F.name }}: {{ F.note }}</p>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, mulberry32, randn, range } from '@/utils/labmath.js'

// 一个格式只由三个数决定 (同 core/numerics.py): 尾数位 m, 最大值, 最小 normal 指数 eMin
const mk = (name, m, max, eMin, color, note, saturate = false) =>
  ({ name, m, max, eMin, color, note, saturate, minNorm: 2 ** eMin, minSub: 2 ** (eMin - m) })
const FMT = {
  fp32: mk('FP32', 23, 3.4028e38, -126, 'var(--text-dim)', '8 位指数 + 23 位尾数, 基准。'),
  bf16: mk('BF16', 7, 3.3895e38, -126, 'var(--left)', '8 位指数 + 7 位尾数: 范围同 FP32, 精度约 0.4%。'),
  fp16: mk('FP16', 10, 65504, -14, 'var(--accent)', '5 位指数 + 10 位尾数: 相对精度约 0.05%, 但小于 6e-8 就会下溢成 0。'),
  e5m2: mk('FP8 E5M2', 2, 57344, -14, 'var(--eye)', '5 位指数 + 2 位尾数: 范围接近 FP16, 相对误差可达约 12%; TE 方案用它存反向梯度。', true),
  e4m3: mk('FP8 E4M3', 3, 448, -6, 'var(--right)', '4 位指数 + 3 位尾数: 上限 ±448、最小非零值约 2e-3, 必须配合量化 scale 使用。', true),
}
const fmt = ref('fp16'), logScale = ref(0), gradMu = ref(-6), logV = ref(-5), svg = ref(null)
const { start } = useDrag()
const F = computed(() => FMT[fmt.value])
const log10 = Math.log10
const value = computed(() => 10 ** logV.value)

// ★ 找 x 在格式网格上的左右邻居: normal 区步长 = 2^(⌊log2 x⌋ − m), subnormal 区步长固定 2^(eMin − m)
const neighbours = (x, f) => {
  if (x > f.max) return { lo: f.max, hi: Infinity, q: f.saturate ? f.max : Infinity }
  const e = Math.max(Math.floor(Math.log2(x)), f.eMin)
  const stepSize = 2 ** (e - f.m)
  const lo = Math.floor(x / stepSize) * stepSize, hi = lo + stepSize
  return { lo, hi, q: x - lo < hi - x ? lo : hi }
}
const nb = computed(() => {
  const n = neighbours(value.value, F.value)
  const q = n.q === Infinity && F.value.saturate ? F.value.max : n.q
  return { ...n, err: isFinite(q) ? Math.abs(q - value.value) / value.value : 1 }
})

// 一批对数正态的梯度 (固定 seed, 拖滑杆不乱跳), 乘上 loss scale 后分桶
const samples = range(4000).map(((rand) => () => randn(rand))(mulberry32(7)))
const LO = -14, HI = 8, BINS = 110 // 只画梯度活动的区间; FP32/BF16 的色带两端伸出画面外 (真实范围写在行首)
const scaled = computed(() => samples.map((z) => gradMu.value + 1.3 * z + logScale.value * log10(2)))
const stateOf = (lg) => (lg > log10(F.value.max) ? 'over' : lg < log10(F.value.minSub / 2) ? 'under' : 'ok')
const hist = computed(() => {
  const counts = Array(BINS).fill(0)
  for (const lg of scaled.value) counts[clamp(Math.floor(((lg - LO) / (HI - LO)) * BINS), 0, BINS - 1)]++
  const top = Math.max(...counts)
  return counts.map((c, i) => {
    const x0 = LO + (i / BINS) * (HI - LO), x1 = LO + ((i + 1) / BINS) * (HI - LO)
    return { x0, x1, h: c / top, state: stateOf((x0 + x1) / 2) }
  }).filter((b) => b.h > 0)
})
const frac = computed(() => {
  const s = scaled.value.map(stateOf)
  return { under: s.filter((v) => v === 'under').length / s.length, over: s.filter((v) => v === 'over').length / s.length }
})

const W = 640, H = 250, HIST_H = 70, ROW = 30
const XL = 100
const px = (lg) => XL + ((clamp(lg, LO, HI) - LO) / (HI - LO)) * (W - XL - 10)
const pxInv = (x) => LO + ((x - XL) / (W - XL - 10)) * (HI - LO)
const rowY = (i) => HIST_H + 8 + i * ROW
const ticks = [-12, -8, -4, 0, 4, 8]
const sci = (v) => (v === 0 ? '0' : !isFinite(v) ? '∞' : v.toExponential(3))
</script>

<style scoped>
.grid { stroke: var(--border); }
.tick { font-size: 9px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.fname { font-size: 10px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.band { cursor: pointer; outline: none; }
.band .hit { fill: transparent; }
.band.sel .hit, .band:focus-visible .hit { fill: var(--accent-soft); }
.frange { font-size: 8px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.band.sel .fname { fill: var(--text); font-weight: 600; }
.hbar { fill: var(--text-dim); }
.hbar.under, .hbar.over { fill: var(--danger); }
.probe { stroke: var(--warn); stroke-width: 2; }
.probe-dot { fill: var(--warn); stroke: var(--bg-card); stroke-width: 2; }
.nb { font-size: 12px !important; }
</style>
