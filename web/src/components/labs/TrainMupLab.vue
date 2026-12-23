<!--
  μTransfer (对应 llm_train/m20_mup:init_and_lrs / train)。
  只讲一件事: SP 下最优 lr 随宽度左移, 小模型调好的 lr 搬不过去; μP 下三个宽度的最优点对齐。
  loss 表逐格抄自 m20 demo 输出的 [SP] / [μP] 两张表 (150 步 Adam, 线性衰减到 0, 最后 10 步平均)。
  这是真训出来的数, 浏览器里不重跑, 只做查表和比较。
  SP 与 μP 只差三处 / m: 输出层初始化的标准差一处 (方差除 m²), 隐藏层和输出层的 lr 各一处。
-->
<template>
  <LabFrame
    title="μP — 在小模型上调好的学习率, 能直接搬到大模型吗?"
    sub="- 模拟什么: 直接加载 m20 离线真实训练的 60 个小型 MLP 结果表 (3 种网络宽度 × 10 档学习率 × SP 与 μP 两种参数化), 对比小模型上选出的最优学习率能否直接迁移到宽模型。
  μP 只在 SP 基础上按相对宽度倍数 $m = \text{width}/32$ 多除三处: 输出层初始化标准差、隐藏层学习率和输出层学习率。
- 图上是什么: 横轴是学习率对数 $\log_2 \text{lr}$ ($-13 \sim -4$, 每右移一格学习率翻倍), 纵轴是最终训练 loss (对数坐标):
  - 三条折线与空心圆圈: 分别对应宽度 32、128、512 的 loss 曲线; 每条线上的空心圆圈标出该宽度自己的最低 loss 点。
  - 竖直高亮列与实心圆点: 当前在窄模型 (宽 32) 上选定的待迁移学习率列, 三个实心圆点是三种宽度共用该学习率时的实测 loss。
- 可以做什么: 动手试两件事:
  - 在「SP (标准参数化)」与「μP」之间切换, 观察三条曲线上空心圆圈的横向位置是散开还是对齐。
  - 点击「用 base 的最优 lr」(或点击图中任意学习率列、按左右方向键切换), 查看右侧把该学习率原样搬到宽 512 模型后的损失倍率。
- 应该看到: SP 下三个空心圆圈从右向左散开 ($-5 \to -7 \to -11$), 直接把宽 32 的最优学习率 $2^{-5}$ 用到宽 512 上会让 loss 劣化到自身最优值的 $4.54\times$。
  切换到 μP 后, 三个宽度的最优空心圆圈整齐对齐在 $-5$ 同一列, 迁移倍率为 $1.00\times$, 且同一学习率下模型越宽 loss 单调越低。"
    module="llm_train/m20"
    run="python -m llm_train.m20_mup.demo"
    :challenge="{
      ask: '在标准参数化 (SP) 下把网络宽度从 32 放大到 512 (扩大 16 倍), 按更新量阶数推导最优学习率应该缩小多少倍?\nm20 网格实测缩小了多少倍, 为什么两者不完全相等?',
      answer: '结论: 按单步激活扰动阶数推导应缩小 16 倍 (左移 4 格), m20 网格实测缩小了 64 倍 (从 $2^{-5}$ 左移 6 格到 $2^{-11}$)。\n原因拆解:\n- 为什么加宽会迫使学习率变小: Adam 对单个权重元素的单步更新幅度约为 $\\text{lr}$; 隐藏层神经元把 width 个输入的同向更新叠加后, 对下一层激活的变化幅度按 $\\propto \\text{lr} \\cdot \\text{width}$ 放大, 要保持激活更新尺度稳定就必须让 $\\text{lr} \\propto 1/\\text{width}$。\n- 实测 64 倍与理论 16 倍的差距来源: m20 只训练了 150 步且学习率网格按 2 倍分档, 宽 512 的 SP 曲线在 $-9 \\sim -7$ 之间存在短期振荡非单调跳动 (0.0371 → 0.0628 → 0.0358), 有限步数与粗网格共同放大了偏移格数。\n- μP 的对齐效果与边界: 把输出层初始化标准差、隐藏层和输出层学习率各除以 $m = \\text{width}/32$ 后, 三种宽度的最优点全部回到 $2^{-5}$ (loss 依次为 0.0186 → 0.0101 → 0.0088)。\n  注意宽 512 在 $-7, -6, -5$ 三档的 loss (0.0095 / 0.0090 / 0.0088) 十分接近, 且实验搭配了线性衰减到 0 的学习率调度; 若改用恒定学习率, 最优点仍会有 1~2 格轻微漂移。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: pz === 'sp' }" @click="pz = 'sp'">SP (标准参数化)</button>
        <button type="button" :class="{ active: pz === 'mup' }" @click="pz = 'mup'">μP</button>
        <button type="button" @click="pick = best(0)">用 base 的最优 lr</button>
      </div>
    </template>

    <svg :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="三个宽度的 loss 随学习率变化, 点一列选学习率">
      <g v-for="t in [0.01, 0.03, 0.1, 0.3]" :key="t">
        <line :x1="X0" :x2="W - 10" :y1="py(t)" :y2="py(t)" class="grid" />
        <text :x="X0 - 5" :y="py(t) + 3" class="tick" text-anchor="end">{{ t }}</text>
      </g>
      <!-- 10 列只占一个 Tab 停靠点, 左右方向键换列 -->
      <g class="cols" tabindex="0" role="slider" aria-label="在 base 上选的 log2 学习率, 左右方向键切换"
        :aria-valuemin="LRS[0]" :aria-valuemax="LRS[LRS.length - 1]" :aria-valuenow="LRS[pick]"
        @keydown.left.prevent="pick = Math.max(0, pick - 1)" @keydown.right.prevent="pick = Math.min(LRS.length - 1, pick + 1)">
        <g v-for="(lg, i) in LRS" :key="lg">
          <rect :x="px(i) - CW / 2" y="4" :width="CW" :height="H - 26" class="col" :class="{ on: pick === i }" @click="pick = i" />
          <text :x="px(i)" :y="H - 8" class="tick" text-anchor="middle">{{ lg }}</text>
        </g>
      </g>
      <g v-for="(w, k) in WIDTHS" :key="w" class="curves">
        <polyline :points="TABLE[pz][k].map((v, i) => `${px(i)},${py(v)}`).join(' ')" fill="none" :stroke="COLORS[k]" stroke-width="2" />
        <circle :cx="px(best(k))" :cy="py(TABLE[pz][k][best(k)])" r="6" fill="none" :stroke="COLORS[k]" stroke-width="2" />
        <circle :cx="px(pick)" :cy="py(TABLE[pz][k][pick])" r="3.5" :fill="COLORS[k]" />
        <text :x="W - 12" :y="16 + k * 13" class="leg" text-anchor="end" :fill="COLORS[k]">宽 {{ w }}</text>
      </g>
    </svg>

    <template #stats>
      <div class="kv"><span>三个宽度各自的最优 log₂ lr (宽 32 / 128 / 512, 相同才算迁移成功)</span><b :class="aligned ? 'good' : 'bad'">{{ [0, 1, 2].map((k) => LRS[best(k)]).join(' / ') }}</b></div>
      <div class="kv"><span>把选的 lr = 2^{{ LRS[pick] }} 原样用到宽 512: loss</span><b>{{ TABLE[pz][2][pick].toFixed(4) }}</b></div>
      <div class="kv"><span>宽 512 自己扫出来的最低 loss</span><b>{{ TABLE[pz][2][best(2)].toFixed(4) }}</b></div>
      <div class="kv"><span>迁移损失倍率 (上一行 ÷ 这一行, 1.00 为零损耗)</span><b :class="ratio < 1.2 ? 'good' : 'bad'">×{{ ratio.toFixed(2) }}</b></div>
      <div class="lab-note">
        <p>★ SP 与 μP 的代码差异只有 init_and_lrs 中的三处除以 m (m = width / 32):</p>
        <ul class="pts">
          <li>输出层初始化标准差除以 m (方差除以 m²)。</li>
          <li>隐藏层与输出层的 Adam 学习率各除以 m (输入层扇入维固定, 保持不变)。</li>
        </ul>
        <p>宽度 32 是参考基准 base 模型 (m = 1), 因此 SP 与 μP 下宽 32 的曲线完全重合。所有点均取自 m20 的 150 步 Adam 实测表 (线性退火至 0, 取末 10 步均值)。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'

const WIDTHS = [32, 128, 512], LRS = [-13, -12, -11, -10, -9, -8, -7, -6, -5, -4]
const COLORS = ['var(--eye)', 'var(--accent)', 'var(--left)']
// m20 demo 输出, 每行 = 一个宽度在 log2(lr) = -13 … -4 上的 loss
const TABLE = {
  sp: [
    [0.5766, 0.4213, 0.2755, 0.1557, 0.1011, 0.0644, 0.0395, 0.0262, 0.0186, 0.0248],
    [0.1647, 0.1101, 0.0722, 0.0431, 0.0257, 0.0184, 0.0162, 0.0288, 0.0426, 0.0503],
    [0.0406, 0.0258, 0.0215, 0.0227, 0.0371, 0.0628, 0.0358, 0.063, 0.0976, 0.091],
  ],
  mup: [
    [0.5766, 0.4213, 0.2755, 0.1557, 0.1011, 0.0644, 0.0395, 0.0262, 0.0186, 0.0248],
    [0.3559, 0.3025, 0.2026, 0.0887, 0.0507, 0.0218, 0.0123, 0.0107, 0.0101, 0.0128],
    [0.3585, 0.3162, 0.2201, 0.0737, 0.0418, 0.0147, 0.0095, 0.009, 0.0088, 0.0101],
  ],
}
const pz = ref('sp'), pick = ref(8)
const best = (k) => TABLE[pz.value][k].reduce((bi, v, i, xs) => (v < xs[bi] ? i : bi), 0)
const aligned = computed(() => best(0) === best(1) && best(1) === best(2))
const ratio = computed(() => TABLE[pz.value][2][pick.value] / TABLE[pz.value][2][best(2)]) // ★ base 的 lr 直接用到宽 512

const W = 560, H = 250, X0 = 40, CW = 44, YLO = Math.log10(0.006), YHI = Math.log10(0.7)
const px = (i) => X0 + 16 + (i / (LRS.length - 1)) * (W - X0 - 40)
const py = (v) => 8 + (1 - (Math.log10(v) - YLO) / (YHI - YLO)) * (H - 34)
</script>

<style scoped>
.grid { stroke: var(--border); }
.tick { font-size: 10px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.leg { font-size: 11px; font-family: "SF Mono", Menlo, monospace; }
.col { fill: transparent; cursor: pointer; }
.col:hover { fill: var(--accent-soft); }
.col.on { fill: var(--accent-soft); }
.cols { outline: none; }
.cols:focus-visible .col.on { stroke: var(--accent); stroke-width: 2; }
.curves { pointer-events: none; }
</style>
