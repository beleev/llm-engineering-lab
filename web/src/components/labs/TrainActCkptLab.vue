<!--
  激活重算 (对应 llm_train/m07_activation_checkpointing:run)。
  只讲一件事: 峰值 ≈ L/k (常驻的段边界) + k (当前段重算出来的瞬时激活), k≈√L 时最小。
-->
<template>
  <LabFrame
    title="激活重算 — 只存段边界、反向时重跑, 段长 k 怎么选?"
    sub="- 模拟什么: 逐帧演示 $L$ 层网络在一次前向与反向过程中各层输入激活的分配与释放, 观察每隔 $k$ 层保存一份段边界激活能省下多少显存。
- 图上是什么: 上方是峰值显存曲线, 下方是各层激活的实时驻留状态:
  - 上方 U 形曲线: 横轴是分段间隔 $k$, 纵轴是单步训练中同时驻留显存的最大激活份数。绿色竖虚线标出理论最优点 $\sqrt{L}$, 黄色圆点代表当前选的 $k$。
  - 下方状态方格: 依次对应从入口 $a_0$ 到末尾 $a_L$ 的 $L + 1$ 份激活。
  - 方格颜色: 深色格是前向保留下来的段边界激活, 亮色格是反向回退到当前段时临时重算出的激活, 灰格表示此刻不在显存中; 外圈高亮框标出当前正在计算的层。
- 可以做什么: 调整分段间隔并单步回放:
  - 拖动「层数 L」和「段长 k」(或直接拖动曲线上的黄色圆点), 对比 $k = 1$ (每层全存)、$k = \sqrt{L}$ 和 $k = L$ (只存网络首层输入)。
  - 点击播放或单步按钮观察回放: 前向阶段只有段边界格依次点亮保留; 反向阶段每退入一段, 先点亮该段内的亮色临时格, 再随梯度回传逐格释放。每次改参数后都会自动停在峰值那一帧。
- 应该看到: 两端极端设置 $k = 1$ 和 $k = L$ 的峰值显存相同, 都占满 $L + 1$ 份: 每层全存自然占满; 只存首层输入时, 反向算最后一层梯度前必须从头把整条 $L$ 层链路全部重算出来, 峰值同样回到 $L + 1$ 份。
  取 $\sqrt{L}$ 附近时才落入曲线最低点, 而右侧「多出的计算量」始终不超过 +33%。"
    module="llm_train/m07"
    run="python -m llm_train.m07_activation_checkpointing.demo"
    :challenge="{
      ask: '对一个 36 层的网络, 分别测试 $k = 1$ (每层全存)、$k = 6$ 和 $k = 36$ (只存首层输入) 三种配置:\n显存里最多同时驻留几份激活? 哪一种最省?',
      answer: '结论: $k = 1$ 和 $k = 36$ 的峰值都是 37 份; $k = 6$ 时降到最低的 12 份, 节省约三分之二。\n- $k = 1$ (每层全存): 前向把 a0 到 a36 全部留在显存里, 共 37 份, 反向无需重算。\n- $k = 36$ (只存首层输入): 前向虽然只留了首尾 a0 和 a36 两份, 但反向第一步求第 35 层梯度时就需要 a35, 只能从 a0 出发一次性重算出前 35 层激活。\n  这 35 份临时激活必须同时留在显存里等待逐层回传, 峰值仍回到 37 份, 多算了一遍前向却没有省下显存。\n- $k = 6 = \\sqrt{36}$: 前向每隔 6 层存一份段边界 (a0、a6、…、a36, 共 7 个深色格); 反向退到最后一段时只需从 a30 重算出 a31~a35 (共 5 个亮色格), 峰值只有 $7 + 5 = 12$ 份。\n重点: 额外增加的计算量几乎与 $k$ 的取值无关。\n无论怎样分段, 除段边界外的其余层在反向期间都只重跑一次前向, 累计最多多算近 1 次前向 (占整步总算力不超过 +33%), 因此直接按显存最低点 $\\sqrt{L}$ 选取 $k$ 即可。',
    }"
  >
    <template #controls>
      <LabSlider v-model="L" label="层数 L" :min="4" :max="64" />
      <LabSlider v-model="k" label="段长 k (每 k 层存一次)" :min="1" :max="L" />
      <StepPlayer :stepper="stepper" :label="frame.label" />
    </template>

    <svg ref="svg" :viewBox="`0 0 ${W} ${H}`" role="group" aria-label="峰值激活随段长变化曲线, 曲线上的圆点可拖">
      <line :x1="X0" :x2="W - 10" :y1="H - 24" :y2="H - 24" class="axis" />
      <line :x1="X0" :x2="X0" :y1="10" :y2="H - 24" class="axis" />
      <text :x="X0 - 6" :y="py(L + 1) + 4" class="tick" text-anchor="end">{{ L + 1 }}</text>
      <text :x="X0 - 6" :y="py(best.peak) + 4" class="tick" text-anchor="end">{{ best.peak }}</text>
      <text :x="W - 10" :y="H - 8" class="tick" text-anchor="end">段长 k →</text>
      <text :x="X0 + 4" :y="14" class="tick">峰值激活份数</text>
      <line :x1="px(Math.sqrt(L))" :x2="px(Math.sqrt(L))" :y1="14" :y2="H - 24" class="sqrt" />
      <text :x="px(Math.sqrt(L)) + 4" :y="26" class="sqrt-t">√L = {{ Math.sqrt(L).toFixed(1) }}</text>
      <polyline :points="curve.map((c) => `${px(c.k)},${py(c.peak)}`).join(' ')" class="curve" />
      <circle
        :cx="px(k)" :cy="py(cur.peak)" r="8" class="handle draggable" tabindex="0" role="slider"
        aria-label="段长 k" :aria-valuenow="k"
        @pointerdown="start($event, { svg, onMove: ({ x }) => (k = Math.round(clamp(pxInv(x), 1, L))) })"
        @keydown.right.prevent="k = Math.min(L, k + 1)" @keydown.left.prevent="k = Math.max(1, k - 1)"
      />
    </svg>

    <div class="cells acts" :style="{ gridTemplateColumns: `repeat(${Math.min(L + 1, 22)}, minmax(18px, 1fr))` }">
      <span
        v-for="i in L + 1" :key="i" class="cell"
        :class="[frame.live[i - 1] === 'ckpt' ? 'on' : frame.live[i - 1] === 'tmp' ? 'hot' : 'dim', { now: frame.at === i - 1 }]"
        :title="`a${i - 1}: 第 ${i - 1} 层的输入` + (frame.live[i - 1] ? '' : ' (此刻不在显存里)')"
      >{{ i - 1 }}</span>
    </div>
    <p class="legend">
      <span class="cell on" /> 前向存下的段边界 <span class="cell hot" /> 反向时重算出来的 <span class="cell dim" /> 此刻不在显存里
    </p>

    <template #stats>
      <div class="kv"><span>此刻活着的激活 (当前帧显存里的份数)</span><b>{{ frame.count }}</b></div>
      <div class="kv"><span>峰值 (k = {{ k }} 时整个过程的最大值)</span><b :class="cur.peak === best.peak ? 'good' : cur.peak > L * 0.8 ? 'bad' : ''">{{ cur.peak }} 份</b></div>
      <div class="kv"><span>最优 k = {{ best.k }} 时的峰值</span><b>{{ best.peak }} 份</b></div>
      <div class="kv"><span>前向层调用 {{ cur.fwd }} 次 (不重算是 {{ L }} 次), 多出的计算量 (按前向:反向 = 1:2 折算)</span><b :class="{ bad: cur.extra > 0.3 }">+{{ (cur.extra * 100).toFixed(1) }}%</b></div>
      <Prose
        class="lab-note"
        text="★ 显存占用最高的一刻出现在反向刚刚重算完最后一段时: 前向保留的所有深色段边界格尚未释放, 又叠加上最后一段刚重算出的亮色临时格, 合计约 $L / k + k$ 份。
只要前向计算不含未固定种子的随机项, 临时重算出的激活就与前向原值完全相同, 求得的梯度与每层全存方案严格一致 (m07 实测误差为 0.0)。"
      />
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import Prose from '@/components/Prose.vue'
import StepPlayer from '@/components/lab/StepPlayer.vue'
import { useStepper } from '@/composables/useStepper.js'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, range } from '@/utils/labmath.js'

const L = ref(36), k = ref(6), svg = ref(null)
const { start } = useDrag()
watch(L, (v) => { if (k.value > v) k.value = v })

// 和 Python 的 run() 逐行对应: live 记录每个激活是 ckpt(前向存的) / tmp(重算出的) / 无
const simulate = (Ln, seg, wantFrames) => {
  const live = Array(Ln + 1).fill(null)
  let peak = 0, fwd = 0
  const frames = []
  const snap = (label, at) => {
    const count = live.filter(Boolean).length
    peak = Math.max(peak, count)
    if (wantFrames) frames.push({ label, at, live: [...live], count })
  }
  live[0] = 'ckpt'; snap('输入', 0)
  for (let i = 0; i < Ln; i++) {
    fwd++
    if ((i + 1) % seg === 0 || i + 1 === Ln) live[i + 1] = 'ckpt' // 只在段边界保存
    snap(`前向 层${i}`, i + 1)
  }
  for (let s0 = Math.floor((Ln - 1) / seg) * seg; s0 >= 0; s0 -= seg) {
    const end = Math.min(s0 + seg, Ln)
    for (let i = s0; i < end - 1; i++) { fwd++; live[i + 1] = 'tmp'; snap(`重算 层${i}`, i + 1) } // ★ 瞬时激活也占显存
    for (let i = end - 1; i >= s0; i--) { live[i + 1] = null; snap(`反向 层${i}`, i) }
  }
  return { peak, fwd, frames, extra: (fwd - Ln) / (3 * Ln) }
}

const curve = computed(() => range(L.value).map((i) => ({ k: i + 1, ...simulate(L.value, i + 1, false) })))
const best = computed(() => curve.value.reduce((a, b) => (b.peak < a.peak ? b : a)))
const cur = computed(() => simulate(L.value, k.value, true))
const stepper = useStepper(() => cur.value.frames.length, { interval: 160 })
const frame = computed(() => cur.value.frames[Math.min(stepper.step.value, cur.value.frames.length - 1)])
// 换参数后停在峰值那一帧: 先看到最挤的时刻
watch(cur, (c) => { stepper.pause(); stepper.step.value = c.frames.findIndex((f) => f.count === c.peak) }, { immediate: true })

const W = 460, H = 190, X0 = 40
const px = (kk) => X0 + ((kk - 1) / Math.max(1, L.value - 1)) * (W - X0 - 20)
const pxInv = (x) => 1 + ((x - X0) / (W - X0 - 20)) * (L.value - 1)
const py = (p) => 18 + (1 - p / (L.value + 1)) * (H - 46)
</script>

<style scoped>
.axis { stroke: var(--border-strong); }
.tick { font-size: 10px; fill: var(--text-dim); font-family: "SF Mono", Menlo, monospace; }
.curve { fill: none; stroke: var(--accent); stroke-width: 2; }
.sqrt { stroke: var(--left); stroke-dasharray: 4 3; }
.sqrt-t { font-size: 10px; fill: var(--left); }
.handle { fill: var(--warn); stroke: var(--bg-card); stroke-width: 2; }
.acts { margin-top: 12px; }
.acts .cell { min-width: 18px; }
.cell.now { outline: 2px solid var(--accent); outline-offset: 1px; }
.legend { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; margin-top: 8px; font-size: 11px; color: var(--text-dim); }
.legend .cell { min-width: 14px; width: 14px; height: 14px; }
</style>
