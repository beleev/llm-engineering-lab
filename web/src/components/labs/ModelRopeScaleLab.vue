<!--
  RoPE 长度外推实验台 (对应 llm_models/layers/core/position_encoding.py:scaled_inv_freq)。
  只讲一件事: 低频维度在训练长度内连一圈都没转完, 位置一超长它们就看到 “没见过的角度”;
  PI / NTK-aware / YaRN 是三种把角度压回训练范围的办法, 代价各不相同。公式与 Python 逐项一致。
-->
<template>
  <LabFrame
    title="RoPE 长度外推 — 哪些频率该压缩, 哪些该保持不动?"
    sub="- 模拟什么: 把 d_head = 64 的 32 个 RoPE 频率分量按波长画成对数柱状图, 对比不缩放、PI、NTK-aware 与 YaRN 四种方案在超长位置上的角度越界情况与局部位置分辨率。
  预设原始训练长度 $L = 2048$, 缩放算式与 llm_models/layers/core/position_encoding.py 中的 scaled_inv_freq 逐项一致。
- 图上是什么: 左侧是 32 个频率分量的波长柱状图, 右侧是单个选中频率的相位表盘:
  - 波长柱与短横线: 从左 (高频) 到右 (低频) 排列, 柱高是对数波长; 柱上的短横线是未缩放时的原始波长基准, 柱顶高出横线代表该频率已被放慢。
  - 水平虚线与红色柱子: 两条虚线分别标出训练长度 2048 与扩展目标长度 $2048 \times s$; 柱子显示为红色代表该频率在训练期内未转满一圈, 且当前位置 m 已转出训练见过的弧段。
  - 底部标尺与右侧表盘: 底部标尺着色段为训练覆盖范围 (0 至 2048), 圆点为当前位置 m; 右侧表盘粗圆弧为训练期走过的角度范围, 指针偏出粗圆弧即发生角度越界。
- 可以做什么: 动手试三件事:
  - 点击顶部按钮在「不缩放 / PI / NTK-aware / YaRN」四种方案间切换。
  - 拖动「扩展倍数 s」与「token 位置 m」(或直接拖底部标尺圆点), 把观测位置拉到 2048 以外的超长区间。
  - 点击任意一根频率柱 (或聚焦柱图后按左右方向键), 在右侧表盘查看该频率的旋转圈数与指针位置。
- 应该看到: 不缩放时只要位置 m 越过 2048, 右侧最低频的 11 根柱子立刻显示为红色。
  切到 PI 后红色柱子全部消失, 但右侧「相邻 token 分辨率」跌到 $1/s$; 切到 NTK-aware 能保住 100% 相邻分辨率, 中低频却仍残留红色柱子; 只有 YaRN 同时做到 0 根越界柱与 100% 相邻分辨率, 并额外给出注意力温度补偿系数 mscale。"
    module="llm_models/layers/core/position_encoding.py"
    run="python -m llm_models.run_models.foundation.rope_scaling.infer_rope_scaling"
    :challenge="{
      ask: '把扩展倍数 s 拖到 8、token 位置 m 拖到目标长度 16384, 依次切换四种方案。\n哪种方案能消除全部红色越界柱但「相邻 token 分辨率」最低? 哪种方案保住了 100% 分辨率却仍残留越界柱?',
      answer: '结论: PI 消除了全部越界柱但相邻分辨率最低 (降到 13%); NTK-aware 保住了 100% 分辨率却仍残留越界柱; YaRN 同时做到 0 越界与 100% 局部精度。\n三种缩放方案的取舍对比:\n- PI (位置内插): 把全部频率统一除以 8, 等价于把位置 m 线性压回 $m/8$, 所有旋转角都落回训练区间。代价是最高频也跟着被除以 8, 相邻 token 的转角差只剩原来的 $1/8$, 局部先后次序变模糊, 必须补做微调才能恢复局部辨识度。\n- NTK-aware: 放大 RoPE 基数 base, 让最高频保持不变 (分辨率 100%)、最低频恰好压缩 8 倍、中间维度按幂律过渡。但中低频段那些训练期没转满一圈的维度压缩倍率不足 $8$ 倍, 在位置 16384 处依然转出训练弧段而残留红色柱子。\n- YaRN: 按训练长度内转过的圈数 $r$ 分三段处理——$r > 32$ 圈的高频维度完全不动, $r < 1$ 圈的低频维度统一除以 $s$, 中频区间线性插值过渡; 最后再把注意力 logit 乘上温度补偿系数 $\\text{mscale}^2$ (其中 $\\text{mscale} = 0.1 \\cdot \\ln s + 1$), 抵消长窗口下 softmax 分布变平带来的熵增。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="m in MODES" :key="m.id" type="button" :class="{ active: mode === m.id }" @click="mode = m.id">{{ m.label }}</button>
      </div>
      <LabSlider v-model="s" label="扩展倍数 s (目标长度 = 2048 × s)" :min="1" :max="16" unit="×" />
      <LabSlider v-model="pos" label="token 位置 m" :min="0" :max="PMAX" :step="64" />
    </template>

    <div class="wrap">
      <svg ref="svg" viewBox="0 0 520 330" class="chart" role="group" aria-label="各频率波长">
        <template v-for="e in [1, 2, 3, 4, 5, 6]" :key="e">
          <line :x1="X0" :x2="X1" :y1="py(e)" :y2="py(e)" class="grid" /><text :x="X0 - 5" :y="py(e) + 3" class="yl">1e{{ e }}</text>
        </template>
        <!-- 32 根柱子只占一个 Tab 停靠点, 左右方向键换选中的那根 -->
        <g class="bars" tabindex="0" role="slider" aria-label="选中的频率编号, 左右方向键切换" aria-valuemin="0" :aria-valuemax="NF - 1" :aria-valuenow="sel"
          :aria-valuetext="`频率 ${sel}, ${cur.ood ? '当前角度从未见过' : '当前角度在见过的范围内'}`"
          @keydown.left.prevent="sel = Math.max(0, sel - 1)" @keydown.right.prevent="sel = Math.min(NF - 1, sel + 1)">
          <g v-for="f in freqs" :key="f.i" class="barg" @click="sel = f.i">
            <rect :x="bx(f.i)" :y="py(f.lw)" :width="BW" :height="Y1 - py(f.lw)" class="bar" :class="{ ood: f.ood, sel: sel === f.i }" />
            <line :x1="bx(f.i) - 2" :x2="bx(f.i) + BW + 2" :y1="py(f.lw0)" :y2="py(f.lw0)" class="orig" />
            <text v-if="f.i % 4 === 0 || f.i === NF - 1" :x="bx(f.i) + BW / 2" :y="Y1 + 12" class="xl">{{ f.i }}</text>
          </g>
        </g>
        <line :x1="X0" :x2="X1" :y1="py(Math.log10(L))" :y2="py(Math.log10(L))" class="train" />
        <text :x="X0 + 4" :y="py(Math.log10(L)) - 4" class="tl">训练长度 L = 2048</text>
        <line v-if="s > 1" :x1="X0" :x2="X1" :y1="py(Math.log10(L * s))" :y2="py(Math.log10(L * s))" class="target" />
        <text v-if="s > 1" :x="X0 + 4" :y="py(Math.log10(L * s)) - 4" class="tg">目标长度 {{ L * s }}</text>
        <text :x="X0" :y="Y1 + 26" class="cap">频率编号 i (左 = 高频, 管局部顺序; 右 = 低频, 管远距离) · 横线 = 原始波长</text>
        <!-- 位置标尺: 直接拖 -->
        <line :x1="X0" :x2="X1" y1="306" y2="306" class="ruler" />
        <rect :x="X0" y="302" :width="px(L) - X0" height="8" class="seen" />
        <text :x="px(L)" y="326" class="xl">2048</text><text :x="px(L * s)" y="326" class="xl" v-if="s > 1">{{ L * s }}</text>
        <g class="draggable" tabindex="0" role="slider" aria-label="拖动 token 位置" :aria-valuenow="pos"
          @pointerdown="start($event, { svg, onMove })" @keydown.left.prevent="pos = clamp(pos - 256, 0, PMAX)" @keydown.right.prevent="pos = clamp(pos + 256, 0, PMAX)">
          <rect :x="px(pos) - 14" y="290" width="28" height="32" fill="transparent" />
          <circle :cx="px(pos)" cy="306" r="8" class="handle" :class="{ bad: nOod > 0 }" />
        </g>
      </svg>

      <svg viewBox="-70 -78 140 160" class="dial" role="img" :aria-label="`频率 ${sel} 的角度表盘`">
        <circle r="50" class="ring" />
        <path :d="arc" class="seenarc" />
        <line x1="0" y1="0" :x2="50 * Math.cos(ang)" :y2="-50 * Math.sin(ang)" class="hand" :class="{ bad: cur.ood }" />
        <circle :cx="50 * Math.cos(ang)" :cy="-50 * Math.sin(ang)" r="5" class="tip" :class="{ bad: cur.ood }" />
        <text y="-64" class="dt">频率 {{ sel }} · 训练期转 {{ cur.turns < 10 ? cur.turns.toFixed(2) : cur.turns.toFixed(0) }} 圈</text>
        <text y="76" class="dt">{{ cur.ood ? '当前角度从未见过' : '当前角度在见过的范围内' }}</text>
      </svg>
    </div>

    <template #stats>
      <div class="kv"><span>位置 m={{ pos }} 处越界的维度数 (红柱)</span><b :class="nOod ? 'bad' : 'good'">{{ nOod }} / {{ NF }}</b></div>
      <div class="kv"><span><Tex text="相邻 token 分辨率 $\theta'_0/\theta_0$ (最高频还剩多少)" /></span><b :class="hi < 0.6 ? 'bad' : 'good'">{{ (hi * 100).toFixed(0) }}%</b></div>
      <div class="kv"><span>完全没被改动的频率数</span><b>{{ untouched }} / {{ NF }}</b></div>
      <div class="kv"><span>最低频被压缩了几倍</span><b>{{ lo.toFixed(2) }}×</b></div>
      <div class="lab-note">
        <p><Tex :text="MODES.find((m) => m.id === mode).note" /></p>
        <p v-if="mode === 'yarn'">此刻注意力温度补偿 mscale = {{ mscale.toFixed(4) }} (logit 乘这个数); 其余三种方案恒为 1。</p>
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
import { clamp, range } from '@/utils/labmath.js'

const D = 64, NF = D / 2, BASE = 10000, L = 2048, PMAX = 32768, BETA_FAST = 32, BETA_SLOW = 1 // 与 infer_rope_scaling 同设定
const MODES = [
  { id: 'none', label: '不缩放 (直接外推)', note: '直接外推: 高频维度在训练期已转过许多圈, 遍历了全部相位角; 低频维度在训练期只走过一小段圆弧, 超长位置转出弧外后会使注意力打分失真。' },
  { id: 'pi', label: 'PI 位置内插', note: "PI: $\\theta' = \\theta/s$, 等价于把位置 $m$ 线性压回 $m/s$。所有角度都落回训练区间, 但高频分量也被同步压缩, 相邻位置的区分度下降。Python 的 scaled_inv_freq 未单列该分支, 此处仅作对照。" },
  { id: 'ntk', label: 'NTK-aware', note: "NTK-aware: $\\text{base}' = \\text{base} \\cdot s^{d/(d-2)}$。最高频 $\\theta_0$ 保持不变、最低频 $\\theta_{\\text{last}}$ 恰好除以 $s$, 中间维度按指数平滑过渡, 但中低频段压缩幅度仍偏小。" },
  { id: 'yarn', label: 'YaRN', note: 'YaRN (NTK-by-parts): 按训练期旋转圈数 $r$ 分段, $r>32$ 原样保留, $r<1$ 除以 $s$ 线性内插, 中间频段线性混合, 并额外乘上 mscale 补偿注意力温度。' },
]
const mode = ref('none'), s = ref(4), pos = ref(8192), sel = ref(26)
const svg = ref(null)
const { start } = useDrag()

// ★ 与 scaled_inv_freq 同式
const theta0 = range(D / 2).map((i) => BASE ** (-(2 * i) / D))
const theta = computed(() => theta0.map((t, i) => {
  if (mode.value === 'none' || s.value === 1) return t
  if (mode.value === 'pi') return t / s.value
  if (mode.value === 'ntk') return (BASE * s.value ** (D / (D - 2))) ** (-(2 * i) / D)
  const r = (L * t) / (2 * Math.PI)
  const g = clamp((r - BETA_SLOW) / (BETA_FAST - BETA_SLOW), 0, 1)
  return ((1 - g) * t) / s.value + g * t
}))
const mscale = computed(() => (mode.value === 'yarn' && s.value > 1 ? 0.1 * Math.log(s.value) + 1 : 1))

const freqs = computed(() => theta.value.map((t, i) => {
  const seen = L * theta0[i]                       // 训练期转过的最大弧度
  return {
    i, lw: Math.log10((2 * Math.PI) / t), lw0: Math.log10((2 * Math.PI) / theta0[i]),
    turns: seen / (2 * Math.PI), seen,
    ood: seen < 2 * Math.PI && pos.value * t > seen * 1.0001, // 没转满一圈, 且当前角度超出见过的弧
  }
}))
const nOod = computed(() => freqs.value.filter((f) => f.ood).length)
const hi = computed(() => theta.value[0] / theta0[0])
const lo = computed(() => theta0[D / 2 - 1] / theta.value[D / 2 - 1])
const cur = computed(() => freqs.value[sel.value])
const ang = computed(() => (pos.value * theta.value[sel.value]) % (2 * Math.PI))
const arc = computed(() => {
  const a = Math.min(cur.value.seen, 2 * Math.PI - 1e-3)
  return `M 50 0 A 50 50 0 ${a > Math.PI ? 1 : 0} 0 ${(50 * Math.cos(a)).toFixed(2)} ${(-50 * Math.sin(a)).toFixed(2)}`
})

const X0 = 40, X1 = 510, Y0 = 12, Y1 = 250, BW = 10
const py = (lg) => Y1 - ((clamp(lg, 0.5, 6) - 0.5) / 5.5) * (Y1 - Y0)
const bx = (i) => X0 + 6 + i * ((X1 - X0 - 12) / NF)
// YaRN 下 γ=1 (训练期转够 32 圈) 的高频维度: 完全不动
const untouched = computed(() => theta.value.filter((t, i) => Math.abs(t / theta0[i] - 1) < 1e-9).length)
const px = (m) => X0 + (m / PMAX) * (X1 - X0)
const onMove = ({ x }) => { pos.value = clamp(Math.round((((x - X0) / (X1 - X0)) * PMAX) / 64) * 64, 0, PMAX) }
</script>

<style scoped>
.wrap { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
.chart { flex: 1 1 380px; min-width: 0; }
.dial { flex: 0 0 150px; width: 150px; }
.grid { stroke: var(--border); }
.yl { text-anchor: end; font-size: 9px; fill: var(--text-dim); }
.xl { text-anchor: middle; font-size: 9px; fill: var(--text-dim); }
.cap { font-size: 10px; fill: var(--text-dim); }
.bars { outline: none; }
.barg { cursor: pointer; }
.bar { fill: color-mix(in srgb, var(--left) 45%, transparent); stroke: var(--left); }
.bar.ood { fill: color-mix(in srgb, var(--danger) 45%, transparent); stroke: var(--danger); }
.bar.sel { stroke: var(--accent); stroke-width: 2.5; }
.bars:focus-visible .bar.sel { stroke: var(--text); stroke-width: 3; }
.orig { stroke: var(--text-muted); stroke-width: 1.5; }
.train { stroke: var(--eye); stroke-dasharray: 5 4; }
.tl { text-anchor: start; font-size: 10px; fill: var(--eye); }
.target { stroke: var(--accent); stroke-dasharray: 2 3; }
.tg { text-anchor: start; font-size: 10px; fill: var(--accent); }
.ruler { stroke: var(--border-strong); stroke-width: 2; }
.seen { fill: color-mix(in srgb, var(--left) 50%, transparent); }
.handle { fill: var(--left); stroke: var(--bg); stroke-width: 2; }
.handle.bad { fill: var(--danger); }
.ring { fill: none; stroke: var(--border-strong); }
.seenarc { fill: none; stroke: var(--left); stroke-width: 7; stroke-linecap: round; }
.hand { stroke: var(--left); stroke-width: 2; }
.hand.bad, .tip.bad { stroke: var(--danger); fill: var(--danger); }
.tip { fill: var(--left); }
.dt { text-anchor: middle; font-size: 9px; fill: var(--text-muted); }
</style>
