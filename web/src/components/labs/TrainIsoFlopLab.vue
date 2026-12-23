<!--
  IsoFLOP 曲线 (对应 llm_train/m19_scaling_laws:compute_optimal)。
  只讲一件事: 算力 C = 6ND 定死, 模型越大数据就越少; loss 对 N 是 U 形, 最低点就是 N_opt。
  拟合常数取自 m19 demo 第 [2] 段: E/A/α/B/β = 0.0080/1.213/1.075/460.3/1.125。
  6 个实测点取自第 [1] 段网格的反对角线 (C ≈ 7.99e6), 即 demo 打印的 IsoFLOP 行。曲线在前端按公式现算。
-->
<template>
  <LabFrame
    title="IsoFLOP — 算力预算固定时, 模型该做多大?"
    sub="- 模拟什么: 固定总算力 $C = 6ND$, 把 $D = C/(6N)$ 代入 m19 实测拟合出的幂律 $L(N, D) = 0.008 + 1.213/N^{1.075} + 460.3/D^{1.125}$, 画出最终损失随模型参数量 $N$ 变化的等算力曲线。
  观察参数做太小 (容量不足) 或做太大 (数据不够导致欠训练) 时损失如何偏离谷底。
- 图上是什么: 横轴是模型参数量 $N$, 纵轴是最终 loss (双对数坐标):
  - U 形实线与底部虚线: 实线是当前算力 $C$ 下的等算力 loss 曲线; 底部水平虚线是不可约噪声底 $E = 0.008$。
  - 绿色竖虚线与可拖圆点: 绿色竖虚线标出谷底最优参数量 $N_{\text{opt}}$; 曲线上的蓝色大圆点代表当前选定的模型规模。
  - 6 个实测散点: 当算力对齐到 $C \approx 8\times 10^6$ 时额外显示 m19 真实训练的 6 个模型, 其中绿色圆点为实测最低点 ($N=81$)。
- 可以做什么: 动手试三件事:
  - 拖动「算力 C」滑杆或点快捷按钮 ($10^7 / 10^8 / 10^9$), 观察整条 U 形曲线和谷底位置如何向右下移动。
  - 左右拖动曲线上的大圆点 (或聚焦后按左右方向键), 对比右侧「可训练的数据量 D」与偏离谷底的额外损失比例。
  - 点击「对齐实测 C ≈ 8e6」对照拟合曲线与 6 个真实训练散点的吻合程度。
- 应该看到: 算力预算 $C$ 越大, 曲线谷底越往右下方走, 即最优模型规模 $N_{\text{opt}}$ 变大的同时最低可达 loss 下降。
  本例最优数据与参数之比 $D_{\text{opt}}/N_{\text{opt}}$ 稳定在 150 左右; 圆点无论偏左还是偏右, 都会让最终 loss 明显高于谷底。"
    module="llm_train/m19"
    run="python -m llm_train.m19_scaling_laws.demo"
    :challenge="{
      ask: '把总算力预算 C 从 1e7 切到 1e9 (扩大 100 倍), 最优参数量 N_opt 会扩大多少倍?\n这个具体倍数能不能直接套用到真实自然语言大模型的预训练预算规划里?',
      answer: '结论: 在本实验的合成任务上 $N_{\\text{opt}}$ 约扩大 10.5 倍 (从 100 增至 1054); 这个具体常数不能直接搬到真实大模型, 能迁移的是「小规模网格拟合 + 等算力求极值」的完整方法。\n原因拆解:\n- 10.5 倍怎么算出来: 把 $D = C/(6N)$ 代入 $L(N,D)$ 对 $N$ 求导取零点, 得到 $N_{\\text{opt}} \\propto C^a$, 其中分配指数 $a = \\beta / (\\alpha + \\beta)$。\n  代入 m19 拟合出的 $\\alpha = 1.075, \\beta = 1.125$ 得 $a = 0.511$, 因此算力扩大 100 倍时 $N_{\\text{opt}}$ 扩大 $100^{0.511} \\approx 10.5$ 倍, 数据量 $D_{\\text{opt}}$ 同步扩大 $100^{0.489} \\approx 9.5$ 倍。\n- 为什么常数不能直接外推到自然语言: 这里的 $\\alpha, \\beta$ 由合成教师网络权重按 $1/k$ 衰减的人工谱结构决定, 而 Chinchilla 在自然语言语料上测出的指数是 $0.34$ 与 $0.28$。\n  同时这里的单个样本是一条低维回归观测 ($D/N \\approx 150$), 与自然语言单个 token 的信息量 ($D/N \\approx 20$) 口径完全不同。',
    }"
  >
    <template #controls>
      <LabSlider v-model="lgC" label="算力 C" :min="6.5" :max="9.5" :step="0.05" :format="(v) => '1e' + v.toFixed(2)" />
      <div class="row">
        <button type="button" :class="{ active: Math.abs(lgC - LG_ISO) < 0.01 }" @click="lgC = LG_ISO">对齐实测 C ≈ 8e6</button>
        <button v-for="c in [7, 8, 9]" :key="c" type="button" :class="{ active: lgC === c }" @click="lgC = c">C = 1e{{ c }}</button>
        <button type="button" @click="lgN = Math.log10(opt.N)">把点放到最优</button>
      </div>
    </template>

    <svg ref="svg" :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="固定算力下 loss 随模型大小变化的 U 形曲线, 曲线上的圆点可拖">
      <g v-for="t in [0.01, 0.03, 0.1, 0.3]" :key="'y' + t">
        <line :x1="X0" :x2="W - 10" :y1="py(t)" :y2="py(t)" class="grid" />
        <text :x="X0 - 5" :y="py(t) + 3" class="tick" text-anchor="end">{{ t }}</text>
      </g>
      <g v-for="n in [10, 100, 1000, 10000]" :key="'x' + n">
        <text :x="px(Math.log10(n))" :y="H - 6" class="tick" text-anchor="middle">N={{ n }}</text>
      </g>
      <line :x1="X0" :x2="W - 10" :y1="py(E)" :y2="py(E)" class="floor" />
      <text :x="W - 12" :y="py(E) - 4" class="tick" text-anchor="end">E = 0.008 (噪声底)</text>
      <polyline :points="curve" class="curve" />
      <line :x1="px(Math.log10(opt.N))" :x2="px(Math.log10(opt.N))" :y1="py(opt.L)" :y2="py(E)" class="optl" />
      <g v-if="aligned">
        <circle v-for="p in ISO" :key="p.N" :cx="px(Math.log10(p.N))" :cy="py(p.L)" r="4.5" class="meas" :class="{ best: p.N === 81 }" />
      </g>
      <g class="draggable" tabindex="0" role="slider" aria-label="模型参数量 N (对数)" :aria-valuenow="Math.round(10 ** lgN)"
        @pointerdown="start($event, { svg, onMove: ({ x }) => (lgN = clamp(pxInv(x), LO, HI)) })"
        @keydown.right.prevent.stop="lgN = clamp(lgN + 0.05, LO, HI)" @keydown.left.prevent.stop="lgN = clamp(lgN - 0.05, LO, HI)">
        <circle :cx="px(lgN)" :cy="py(L(10 ** lgN))" r="7" class="dot" />
        <text :x="px(lgN) + (lgN > 3.2 ? -10 : 10)" :y="py(L(10 ** lgN)) - 8" class="hl" :text-anchor="lgN > 3.2 ? 'end' : 'start'">N={{ Math.round(10 ** lgN) }}</text>
      </g>
    </svg>

    <template #stats>
      <div class="kv"><span>当前算力下的最优: 参数量 N_opt / 数据量 D_opt</span><b>{{ Math.round(opt.N) }} / {{ Math.round(opt.D) }}</b></div>
      <div class="kv"><span>最优 D/N (每个参数分到几个样本)</span><b>{{ (opt.D / opt.N).toFixed(0) }}</b></div>
      <div class="kv"><span>你选的 N={{ Math.round(10 ** lgN) }}: 可训练的数据量 D / 拟合 loss</span><b>{{ Math.round(10 ** lgC / 6 / 10 ** lgN) }} / {{ L(10 ** lgN).toFixed(4) }}</b></div>
      <div class="kv"><span>偏离最优的损失增幅 (loss 高出谷底的百分比)</span><b :class="waste < 0.1 ? 'good' : 'bad'">+{{ (waste * 100).toFixed(0) }}%</b></div>
      <div class="lab-note">
        <p>★ 最优点推导三步: 把 D = C/(6N) 代入 L(N, D) → 对 N 求极小值 → 得到 N_opt ∝ C^a, 其中 a = β/(α+β)。</p>
        <p>本例拟合出 a = 0.511 (Chinchilla 自然语言拟合约为 0.45~0.50), 具体指数取决于数据谱衰减速率, 不能直接跨任务照搬。</p>
        <p>m19 实测锚点: 算力 C ≈ 8e6 时真实训练的 6 个模型中 N = 81 取得最低 loss 0.0285, 与闭式解预测的 N = 89 吻合 (注: 这 6 个点本身参与了拟合, 属于拟合自洽检验而非样本外检验)。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, range } from '@/utils/labmath.js'

// m19 demo [2] 拟合结果
const E = 0.008, A = 1.213, AL = 1.075, B = 460.3, BE = 1.125
// m19 demo IsoFLOP 行 (C ≈ 7.99e6): N → 实测 MSE
const ISO = [[21, 0.0603], [41, 0.0312], [81, 0.0285], [161, 0.0338], [321, 0.0632], [641, 0.0853]].map(([N, L]) => ({ N, L }))
const LG_ISO = Math.log10(7.99e6)
const LO = 1, HI = 4
const lgC = ref(LG_ISO), lgN = ref(Math.log10(641)), svg = ref(null)
const { start } = useDrag()
const aligned = computed(() => Math.abs(lgC.value - LG_ISO) < 0.01)

const L = (N) => E + A / N ** AL + B / (10 ** lgC.value / 6 / N) ** BE // ★ D = C / 6N
// 闭式解, 与 compute_optimal 相同
const opt = computed(() => {
  const a = BE / (AL + BE), G = ((AL * A) / (BE * B)) ** (1 / (AL + BE))
  const N = G * (10 ** lgC.value / 6) ** a
  return { N, D: 10 ** lgC.value / 6 / N, L: L(N) }
})
const waste = computed(() => L(10 ** lgN.value) / opt.value.L - 1)

const W = 560, H = 250, X0 = 40, YLO = Math.log10(0.005), YHI = Math.log10(0.4)
const px = (lg) => X0 + ((lg - LO) / (HI - LO)) * (W - X0 - 14)
const pxInv = (x) => LO + ((x - X0) / (W - X0 - 14)) * (HI - LO)
const py = (v) => 10 + (1 - (clamp(Math.log10(v), YLO, YHI) - YLO) / (YHI - YLO)) * (H - 34)
const curve = computed(() => range(151).map((i) => LO + (i / 150) * (HI - LO)).filter((lg) => L(10 ** lg) < 0.4).map((lg) => `${px(lg)},${py(L(10 ** lg))}`).join(' '))
</script>

<style scoped>
.grid { stroke: var(--border); }
.tick { font-size: 10px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.floor { stroke: var(--text-dim); stroke-dasharray: 2 4; }
.curve { fill: none; stroke: var(--accent); stroke-width: 2.5; }
.optl { stroke: var(--left); stroke-dasharray: 4 3; }
.meas { fill: var(--eye); stroke: var(--bg); stroke-width: 1.5; }
.meas.best { fill: var(--left); }
.dot { fill: var(--accent); stroke: var(--bg); stroke-width: 2; }
.hl { font-size: 11px; fill: var(--text); font-family: "SF Mono", Menlo, monospace; }
</style>
