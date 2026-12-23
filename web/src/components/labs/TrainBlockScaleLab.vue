<!--
  Block scaling (对应 llm_train/m13_fp8_training + m15_fp4_microscaling + core/numerics.py:quant_blockwise)。
  只讲一件事: scale 由 amax 决定, 一个 outlier 会拖垮和它共享 scale 的所有元素 —— block 越小, 受害者越少。
-->
<template>
  <LabFrame
    title="Block scaling — 低位宽量化时, 一个 outlier 会连累多少邻居?"
    sub="- 模拟什么: 用一行 64 个元素的张量 (常规幅值约 0.02, 含 1 个可调倍数的离群值 outlier), 对比「整张量共用一个 scale」与「按小块独立算 scale」在 FP8 / FP4 下的量化误差。
  直观观察单个离群值拉高 scale 后, 会让多少同组元素掉到最小可表示线以下归零。
- 图上是什么: 上半部分是对数柱状图, 下半部分是两行误差热力色块:
  - 64 根柱子与分块底色: 柱高表示元素绝对值, 带圆形手柄的高柱是 outlier; 交替变换的底色标出当前切分的每个 block。
  - 红色虚线: 当前 block 的 scale 下最小非零可表示值的一半; 柱顶低于这条线的元素在量化舍入后会直接归零。
  - 底部两行色块: 对比「整张量」与「block」两种缩放的逐元素相对误差; 红色色块表示下溢归零 (误差 100%), 黄色越深表示相对误差越大。
- 可以做什么: 动手试三件事:
  - 在「FP8 E4M3」、「MXFP4」与「NVFP4」三种格式间切换, 对比红色虚线的高度差异。
  - 拖动「outlier 倍数」滑杆 (或直接上下拖动柱顶圆形手柄), 点击任意柱子还能把 outlier 挪到别的分块。
  - 拖动「block 大小」(4~64), 观察「block」行的红色色块被限制在多大范围内, 同时留意右侧「每元素位宽」的变化。
- 应该看到: outlier 越突出, 「整张量」行的红色色块越多, 而「block」行只有含 outlier 的那一个分块受影响。
  FP8 E4M3 要等 outlier 放大到 $10^5$ 倍量级才开始大面积归零。
  FP4 (MXFP4 / NVFP4) 在 outlier 只有十几倍时就会成片归零, 因此必须把 block 缩小到 16~32, 代价是分摊进每个元素的等效位宽升至 4.25~4.50 bit。"
    module="llm_train/m13 · m15"
    run="python -m llm_train.m15_fp4_microscaling.demo"
    :challenge="{
      ask: '先选 FP8 E4M3: outlier 要放大到多少倍, 「整张量」行才会开始出现下溢归零的红色色块?\n再切到 MXFP4: 为什么 4-bit 量化必须把 block 缩小到 16~32, 而 NVFP4 又比同块大小的 MXFP4 更准?',
      answer: '结论: FP8 E4M3 要等 outlier 达到约 $10^5$ 倍才开始连累正常元素归零; FP4 在 outlier 仅十几倍时就会让同块元素归零, 因此必须采用 16~32 的微缩放分块。\n原因拆解:\n- FP8 E4M3 动态范围较宽: 最大值 448 与最小非零值 $2^{-9}$ 相差超过 20 万倍 ($\\approx 2^{17.8}$)。\n  因此 outlier 在 $10^4$ 倍以内几乎不会把正常元素压到零点以下 (m13 无离群值时整张量与分块缩放验证 loss 都在 4.6e-4 左右), 到 $10^5$ 倍时约 18% 元素归零, DeepSeek-V3 用 128 元素分块做离群值隔离已足够。\n- FP4 E2M1 动态范围极窄: 非零幅值只有 $\\pm\\{0.5, 1, 1.5, 2, 3, 4, 6\\}$, 最大与最小非零值仅差 12 倍。\n  只要块内最大元素比最小元素大 12 倍以上, 较小的元素就会落到红色虚线以下归零, 必须把 block 缩到 16~32 让同块元素幅值接近; 代价是每块多存一个 8-bit scale (block 32 摊到每元素为 4.25 bit, block 16 为 4.50 bit)。\n- NVFP4 为什么比 MXFP4 更准: MXFP4 的块 scale 用纯指数 E8M0 (只能取 $2^k$), $\\text{amax}/\\text{scale}$ 落在 $[4, 8)$ 内, 一旦大于 6 连块内最大值自己也会被截断 (m15 中占 42% 的分块); NVFP4 改用带 3 位尾数的 E4M3 存块 scale, 能把 $\\text{amax}$ 紧贴映射到上限 6。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="(f, key) in RECIPES" :key="key" type="button" :class="{ active: recipe === key }" @click="recipe = key">{{ f.name }}</button>
        <button type="button" @click="seed++">换一组数</button>
      </div>
      <LabSlider v-model="logBlock" label="block 大小" :min="2" :max="6" :format="(k) => (k === 6 ? '64 (= 整张量)' : 2 ** k)" />
      <LabSlider v-model="logOut" label="outlier 倍数" :min="0" :max="6" :step="0.05" :format="(v) => '×' + fmtNum(Math.round(10 ** v))" />
    </template>

    <svg ref="svg" :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="张量各元素的绝对值 (对数) 与 block scale; outlier 的把手可拖">
      <rect v-for="b in nBlocks" :key="'bg' + b" :x="bx((b - 1) * block)" :width="block * BW" y="6" :height="PLOT" :class="['blk', { alt: b % 2 }]" />
      <g v-for="t in [-4, -2, 0, 2, 4]" :key="t">
        <line :x1="X0" :x2="W" :y1="py(t)" :y2="py(t)" class="grid" />
        <text :x="X0 - 4" :y="py(t) + 3" class="tick" text-anchor="end">1e{{ t }}</text>
      </g>
      <rect
        v-for="(v, i) in x" :key="i" :x="bx(i) + 1" :width="BW - 2" :y="py(log10(Math.abs(v)))" :height="Math.max(1, PLOT + 6 - py(log10(Math.abs(v))))"
        :class="['bar', { out: i === outIdx }]" @click="outIdx = i"
      />
      <!-- 每个 block 的 "能表示的最小非零值" 线: 低于它的元素会变 0 -->
      <line v-for="(f, b) in blockRes.floors" :key="'fl' + b" :x1="bx(b * block)" :x2="bx((b + 1) * block)" :y1="py(log10(f))" :y2="py(log10(f))" class="floor" />
      <circle
        :cx="bx(outIdx) + BW / 2" :cy="py(log10(Math.abs(x[outIdx])))" r="7" class="handle draggable"
        tabindex="0" role="slider" aria-label="outlier: 上下方向键改大小, 左右方向键换位置" :aria-valuenow="logOut"
        :aria-valuetext="`第 ${outIdx} 个元素, 基准的 ${Math.round(10 ** logOut)} 倍`"
        @keydown.left.prevent="outIdx = Math.max(0, outIdx - 1)" @keydown.right.prevent="outIdx = Math.min(NEL - 1, outIdx + 1)"
        @pointerdown="start($event, { svg, onMove: ({ y }) => (logOut = clamp(Math.round((pyInv(y) - log10(BASE)) * 20) / 20, 0, 6)) })"
        @keydown.up.prevent="logOut = Math.min(6, logOut + 0.25)" @keydown.down.prevent="logOut = Math.max(0, logOut - 0.25)"
      />
      <g v-for="(row, ri) in [tensorRes, blockRes]" :key="ri">
        <text :x="X0 - 4" :y="PLOT + 30 + ri * 22" class="tick" text-anchor="end">{{ ri ? 'block' : '整张量' }}</text>
        <rect
          v-for="(e, i) in row.err" :key="i" :x="bx(i) + 0.5" :width="BW - 1" :y="PLOT + 18 + ri * 22" height="16" rx="1.5"
          :fill="e >= 1 ? 'var(--danger)' : heat(e * 2.5, 'var(--warn)')" class="errc"
        ><title>#{{ i }}: x = {{ x[i].toExponential(2) }}, Q(x) = {{ row.q[i].toExponential(2) }}, 误差 {{ (e * 100).toFixed(0) }}%</title></rect>
      </g>
    </svg>
    <p class="lab-note">
      底部两行色块图例: <i class="sw z" /> 下溢归零 (误差 100%) <i class="sw e" /> 舍入误差 (越深越大) <i class="sw f" /> 上图红色虚线 = 当前 block 的 scale 下最小非零可表示值的一半, 柱高低于它即归零。
    </p>

    <template #stats>
      <div class="kv"><span>整张量共用一个 scale: 下溢归零的元素</span><b :class="tensorRes.zeros ? 'bad' : 'good'">{{ tensorRes.zeros }} / 64</b></div>
      <div class="kv"><span>每 block 一个 scale: 下溢归零的元素</span><b :class="blockRes.zeros ? 'bad' : 'good'">{{ blockRes.zeros }} / 64</b></div>
      <div class="kv"><span>64 个元素的平均相对误差 (整张量 → block)</span><b :class="{ good: blockRes.mean < tensorRes.mean * 0.7 }">{{ pct(tensorRes.mean) }} → {{ pct(blockRes.mean) }}</b></div>
      <div class="kv"><span>每元素位宽 (把每个 block 的 scale 摊进去)</span><b>{{ (R.bits + R.scaleBits / block).toFixed(2) }} bit</b></div>
      <p class="lab-note">★ 当前格式的 scale 怎么定: <Tex :text="R.note" /></p>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, fmtNum, heat, mulberry32, randn, range, sum } from '@/utils/labmath.js'

const NEL = 64, BASE = 0.02
// 与 core/numerics.py:fake_quant_float 同一个算法: 饱和 → normal 区按尾数舍入 → subnormal 区固定步长
const FLOAT = { e4m3: [3, 448, -6], e2m1: [1, 6, 0] }
const fq = (v, fmt) => {
  const [m, max, eMin] = FLOAT[fmt]
  const a = Math.min(Math.abs(v), max)
  if (a === 0) return 0
  const e = Math.max(Math.floor(Math.log2(a)), eMin)
  const q = Math.round(a / 2 ** (e - m)) * 2 ** (e - m)
  return Math.sign(v) * q
}
const RECIPES = {
  fp8: { name: 'FP8 E4M3', fmt: 'e4m3', bits: 8, scaleBits: 32, scale: (amax) => amax / 448, note: '$\\text{scale} = \\text{amax} / 448$ (高精度存)。E4M3 自带 $2^{15}$ 以上的动态范围: 没有极端 outlier 时整张量 scale 就够用, DeepSeek-V3 的 block 128 是针对极端离群值的保护机制。' },
  mxfp4: { name: 'MXFP4 (E8M0 scale)', fmt: 'e2m1', bits: 4, scaleBits: 8, scale: (amax) => 2 ** (Math.floor(Math.log2(amax)) - 2), note: '$\\text{scale} = 2^{\\lfloor \\log_2 \\text{amax} \\rfloor - 2}$, 只能是 2 的幂: $\\text{amax}/\\text{scale}$ 落在 $[4, 8)$, 大于 6 的会被饱和。标准 block = 32。' },
  nvfp4: { name: 'NVFP4 (E4M3 scale)', fmt: 'e2m1', bits: 4, scaleBits: 8, scale: (amax, tmax) => { const ts = tmax / (448 * 6); return fq(amax / 6 / ts, 'e4m3') * ts }, note: 'block scale 本身是 E4M3 (带 3 位尾数), 再乘一个整张量的 FP32 scale: amax 几乎精确贴到 6。标准 block = 16。' },
}
const recipe = ref('mxfp4'), logBlock = ref(4), logOut = ref(1.5), outIdx = ref(21), seed = ref(3), svg = ref(null)
const { start } = useDrag()
const R = computed(() => RECIPES[recipe.value])
const block = computed(() => 2 ** logBlock.value)
const nBlocks = computed(() => NEL / block.value)
const log10 = Math.log10

const x = computed(() => {
  const rand = mulberry32(seed.value)
  return range(NEL).map((i) => (i === outIdx.value ? BASE * 10 ** logOut.value : randn(rand) * BASE || BASE))
})

// ★ 同一个量化器, 只是 "谁和谁共享 amax" 不同
const quantize = (xs, B, r) => {
  const tmax = Math.max(...xs.map(Math.abs))
  const q = [], floors = []
  for (let b0 = 0; b0 < xs.length; b0 += B) {
    const blk = xs.slice(b0, b0 + B)
    const s = r.scale(Math.max(...blk.map(Math.abs)), tmax) || 1
    floors.push(s * 2 ** (FLOAT[r.fmt][2] - FLOAT[r.fmt][0]) / 2)
    blk.forEach((v) => q.push(fq(v / s, r.fmt) * s))
  }
  const err = xs.map((v, i) => Math.min(1, Math.abs(q[i] - v) / Math.abs(v)))
  return { q, err, floors, zeros: q.filter((v) => v === 0).length, mean: sum(err) / err.length }
}
const tensorRes = computed(() => quantize(x.value, NEL, R.value))
const blockRes = computed(() => quantize(x.value, block.value, R.value))

const W = 640, PLOT = 170, H = PLOT + 66, X0 = 44, BW = (W - X0) / NEL
const LO = -5, HI = 4.6
const bx = (i) => X0 + i * BW
const py = (lg) => 6 + (1 - (clamp(lg, LO, HI) - LO) / (HI - LO)) * PLOT
const pyInv = (yy) => LO + (1 - (yy - 6) / PLOT) * (HI - LO)
const pct = (v) => (v * 100).toFixed(1) + '%'
</script>

<style scoped>
.blk { fill: transparent; }
.blk.alt { fill: var(--accent-soft); }
.grid { stroke: var(--border); }
.tick { font-size: 9px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.bar { fill: var(--text-dim); cursor: pointer; outline: none; }
.bar:hover { fill: var(--accent); }
.bar.out { fill: var(--eye); }
.floor { stroke: var(--danger); stroke-dasharray: 3 2; stroke-width: 1.5; }
.handle { fill: var(--eye); stroke: var(--bg-card); stroke-width: 2; }
.errc { stroke: var(--border); stroke-width: 0.5; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 3px 0 8px; vertical-align: -1px; }
.sw:first-child { margin-left: 0; }
.sw.z { background: var(--danger); }
.sw.e { background: color-mix(in srgb, var(--warn) 60%, transparent); }
.sw.f { height: 0; border-top: 2px dashed var(--danger); vertical-align: 3px; }
.handle:focus-visible { stroke: var(--text); }
</style>
