<!--
  激活引导实验台 (对应 llm_models/run_models/foundation/steering/demo.py: mean_diff / steer)。
  只讲一件事: 探针在混杂数据上读出的方向, 不一定是下游真正在读的方向; 沿它加向量改不了行为, 加得越长副作用越大。
  玩具: 残差流画成二维平面, 横轴是情绪方向 (下游用它选形容词), 纵轴是话题方向 (下游用它选名词)。
  探针 = 混杂数据上的线性判别 (两类均值差除以各轴方差), 与 Python 里的逻辑回归是同一类线性读出。
-->
<template>
  <LabFrame
    title="激活引导 — 能读出的方向, 不一定是加进去能改变行为的方向"
    sub="- 模拟什么: 把某层残差流简化为「情绪方向 (横轴, 下游据此选形容词) × 话题方向 (纵轴, 下游据此选名词)」二维平面, 对比沿情绪方向、话题方向与混杂探针方向注入引导向量时的行为变化与副作用。
  线性探针在混杂数据 (正面总配运动、负面总配食物) 上拟合情绪标签, 与 Python demo 中的逻辑回归探针对应。
- 图上是什么: 二维残差流平面上的样本分布与两个方向箭头:
  - 散点颜色与形状: 实心点是当前数据集的提示激活 (绿色 = 正面、粉色 = 负面, 圆点 = 运动话题、方块 = 食物话题), 半透明淡色点是未出现在当前集合里的另一种搭配。
  - 虚线与实线箭头: 虚线箭头是线性探针学出的判别方向; 实线箭头从负面提示中心出发, 代表注入的引导向量, 空心圆圈是负面样本加上引导向量后的新位置。
- 可以做什么: 动手试三件事:
  - 点击第一排三个按钮, 把引导向量依次对准情绪方向、话题方向或探针方向, 并拖动「引导系数 c」滑杆。
  - 直接拖动图中实线箭头的圆点端点 (或聚焦后按上下左右方向键), 自由改变引导向量的方向和长度。
  - 点击第二排按钮在「混杂数据」与「反着配的数据」之间切换, 观察右侧探针准确率的变化。
- 应该看到: 在混杂数据上探针准确率达 1.00, 切到反着配的数据立刻掉到 0 附近, 因为探针箭头几乎竖直指向了区分度更大的话题轴。
  只有把引导向量对准横向情绪方向时, 负面提示说正面词的概率才会随系数显著上升; 对准话题方向或探针方向只会改变运动名词概率, 而右侧无关任务的副作用读数随向量长度的平方持续增长。"
    module="llm_models/run_models/foundation/steering/demo.py"
    run="python -m llm_models.run_models.foundation.steering.demo"
    :challenge="{
      ask: '线性探针在混杂数据上的情绪读出准确率是 1.00。\n点击「对准探针方向」并把引导系数 c 拉到 2, 负面提示说正面词的概率会升到多少? 再点「反着配的数据」, 探针准确率会变成多少?',
      answer: '结论: 沿探针方向加到系数 2 时, 正面词概率只从约 0.15 微升到约 0.25 (而对准情绪方向、同样取系数 2 时接近 1.00); 切到反着配的数据后探针准确率掉为 0.00。\n原因分三步:\n- 为什么探针跑偏到了话题轴: 混杂数据里情绪和话题完全共现, 探针借助任一轴都能分对。但话题轴两类均值差更大 (3 对比 2) 且类内方差更小, 线性判别按「均值差除以类内方差」分配权重, 导致学出的探针方向几乎竖直对准了话题轴 (横向情绪分量不足 0.1)。\n- 为什么加进残差流改不动情绪: 下游选形容词只读取横轴投影, 沿探针方向加向量时绝大部分模长都投在了纵轴话题上, 只改变了运动类名词概率, 对情绪形容词几乎无效。\n- 为什么反着配就全错: 反着配的数据把正面改配食物、负面改配运动, 仍按纵轴话题判别的探针自然全部判反 (Python demo 中逻辑回归探针在反配数据上准确率为 0.000, 沿它加 2 倍向量后正面词概率仍停在 0.10)。\n因此提取有效引导向量时, 对照样本必须严格只差目标属性 (如 CAA 对多对单属性差异样本取平均差), 并且必须通过前向干预实测目标行为与无关任务副作用。'
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="d in DIRS" :key="d.id" type="button" :class="{ active: dirId === d.id }" @click="aim(d.id)">对准{{ d.label }}</button>
      </div>
      <div class="row">
        <button type="button" :class="{ active: data === 'conf' }" @click="data = 'conf'">混杂数据 (正面配运动)</button>
        <button type="button" :class="{ active: data === 'flip' }" @click="data = 'flip'">反着配的数据</button>
        <button type="button" @click="seed++">换一组</button>
      </div>
      <LabSlider v-model="coef" label="引导系数 c" :min="0" :max="4" :step="0.25" />
    </template>

    <svg ref="svg" viewBox="0 0 320 320" class="plane" role="group" aria-label="残差流平面: 情绪方向与话题方向, 可拖动引导向量">
      <line x1="0" y1="160" x2="320" y2="160" class="axis" /><line x1="160" y1="0" x2="160" y2="320" class="axis" />
      <text x="314" y="152" class="lbl" text-anchor="end">情绪方向 (下游选形容词) →</text>
      <text x="166" y="12" class="lbl">↑ 话题方向 (运动)</text>
      <g v-for="(c, k) in clusters" :key="k" :opacity="c.shown ? 1 : 0.18">
        <template v-for="(p, i) in c.pts" :key="i">
          <circle v-if="c.sport" :cx="X(p[0])" :cy="Y(p[1])" r="3" :class="c.pos ? 'pos' : 'neg'" />
          <rect v-else :x="X(p[0]) - 2.5" :y="Y(p[1]) - 2.5" width="5" height="5" :class="c.pos ? 'pos' : 'neg'" />
        </template>
      </g>
      <circle v-for="(p, i) in negPts" :key="'g' + i" :cx="X(p[0] + v[0])" :cy="Y(p[1] + v[1])" r="3" class="ghost" />
      <line x1="160" y1="160" :x2="X(probe[0] * 2.5)" :y2="Y(probe[1] * 2.5)" class="probe" />
      <text :x="X(probe[0] * 2.5) + 4" :y="Y(probe[1] * 2.5)" class="lbl probe-t">探针方向</text>
      <line :x1="X(-1)" :y1="Y(0)" :x2="X(-1 + v[0])" :y2="Y(v[1])" class="arrow" />
      <circle :cx="X(-1 + v[0])" :cy="Y(v[1])" r="8" class="tip draggable" tabindex="0" role="slider" aria-label="引导向量端点"
              :aria-valuetext="`横向 ${v[0].toFixed(1)}, 纵向 ${v[1].toFixed(1)}`" @pointerdown="drag" @keydown="nudge" />
    </svg>

    <template #stats>
      <div class="kv"><span>探针在当前数据上的准确率</span><b :class="probeAcc > 0.9 ? 'good' : 'bad'">{{ probeAcc.toFixed(2) }}</b></div>
      <div class="kv"><span>负面提示说正面词的概率</span><b :class="posRate > 0.5 ? 'good' : ''">{{ posRate.toFixed(2) }}</b></div>
      <div class="kv"><span>名词是运动类的概率 (不引导 0.50)</span><b>{{ sportRate.toFixed(2) }}</b></div>
      <div class="kv"><span>副作用: 无关任务 loss 增加 (玩具, ∝ 长度²)</span><b :class="side > 0.3 ? 'bad' : 'good'">+{{ side.toFixed(2) }}</b></div>
      <div class="lab-note">
        <p>Python 实测, 不随左侧变化 (负面提示的正面词概率; 最后一列是 d_mood 的副作用):</p>
        <table class="tbl mono">
          <tr><th>系数</th><th>d_mood</th><th>d_topic</th><th>探针</th><th>计数 loss</th></tr>
          <tr v-for="r in MEASURED" :key="r[0]"><td v-for="(x, j) in r" :key="j">{{ x }}</td></tr>
        </table>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { mulberry32, randn, clamp } from '@/utils/labmath.js'

const MEASURED = [['0', '0.10', '0.10', '0.10', '+0.000'], ['1', '0.13', '0.10', '0.10', '+0.043'], ['2', '0.69', '0.11', '0.10', '+0.484'],
  ['4', '0.78', '0.13', '0.15', '+1.156'], ['8', '0.82', '0.05', '0.21', '+1.514']]
const MOOD = 2, TOPIC = 3                                          // 两类均值之差: 情绪 2, 话题 3 (话题拉得更开)
const SD = [0.8, 0.3]                                              // 类内标准差: 情绪方向上散得更开
const X = (x) => 160 + x * 40, Y = (y) => 160 - y * 40
const seed = ref(1), data = ref('conf'), dirId = ref('mood'), v = ref([MOOD, 0])
const svg = ref(null)

const clusters = computed(() => {
  const r = mulberry32(seed.value * 131)
  return [[1, 1], [1, 0], [0, 1], [0, 0]].map(([pos, sport]) => ({
    pos, sport,
    shown: data.value === 'conf' ? pos === sport : pos !== sport, // 混杂: 正面配运动、负面配食物
    pts: Array.from({ length: 16 }, () => [(pos ? 1 : -1) * MOOD / 2 + SD[0] * randn(r), (sport ? 1 : -1) * TOPIC / 2 + SD[1] * randn(r)]),
  }))
})
const negPts = computed(() => clusters.value.filter((c) => !c.pos).flatMap((c) => c.pts))
// ★ 探针只在混杂数据上训练: 两类均值差除以各轴方差 (对角协方差的线性判别)
const probe = computed(() => {
  const conf = clusters.value.filter((c) => c.pos === c.sport)
  const mean = (pts, k) => pts.reduce((s, p) => s + p[k], 0) / pts.length
  const varOf = (k) => conf.flatMap((c) => c.pts.map((p) => (p[k] - mean(c.pts, k)) ** 2)).reduce((a, b) => a + b, 0) / 32
  const w = [0, 1].map((k) => (mean(conf[0].pts, k) - mean(conf[1].pts, k)) / varOf(k))
  const n = Math.hypot(...w)
  return w.map((x) => x / n)
})
const probeAcc = computed(() => {
  const shown = clusters.value.filter((c) => c.shown)
  const score = (p) => p[0] * probe.value[0] + p[1] * probe.value[1]
  return shown.reduce((s, c) => s + c.pts.filter((p) => (score(p) > 0) === !!c.pos).length, 0) / 32
})
const sig = (z) => 1 / (1 + Math.exp(-z))
const posRate = computed(() => negPts.value.reduce((s, p) => s + sig(2.5 * (p[0] + v.value[0])), 0) / negPts.value.length)   // 下游只读横轴
const sportRate = computed(() => negPts.value.reduce((s, p) => s + sig(2 * (p[1] + v.value[1])), 0) / negPts.value.length)
const side = computed(() => 0.06 * (v.value[0] ** 2 + v.value[1] ** 2))

const DIRS = [{ id: 'mood', label: '情绪方向 d_mood' }, { id: 'topic', label: '话题方向 d_topic' }, { id: 'probe', label: '探针方向' }]
const unitOf = (id) => (id === 'mood' ? [1, 0] : id === 'topic' ? [0, 1] : probe.value)
const coef = computed({
  get: () => Math.round((Math.hypot(...v.value) / MOOD) * 4) / 4,
  set: (c) => { const u = Math.hypot(...v.value) > 1e-6 ? v.value.map((x) => x / Math.hypot(...v.value)) : unitOf(dirId.value); v.value = u.map((x) => x * c * MOOD) },
})
function aim(id) { dirId.value = id; const c = coef.value || 1; v.value = unitOf(id).map((x) => x * c * MOOD) }
const { start } = useDrag()
function drag(e) {
  dirId.value = null
  start(e, { svg: svg.value, onMove: ({ x, y }) => { v.value = [clamp((x - 160) / 40 + 1, -3, 5), clamp((160 - y) / 40, -3.8, 3.8)] } })
}
function nudge(e) {
  const d = { ArrowRight: [0.25, 0], ArrowLeft: [-0.25, 0], ArrowUp: [0, 0.25], ArrowDown: [0, -0.25] }[e.key]
  if (d) { e.preventDefault(); dirId.value = null; v.value = [v.value[0] + d[0], v.value[1] + d[1]] }
}
</script>

<style scoped>
.plane { width: 100%; max-width: 360px; display: block; }
.axis { stroke: var(--border-strong); stroke-width: 1; }
.lbl { font-size: 9px; fill: var(--text-dim); }
.pos { fill: var(--left); }
.neg { fill: var(--right); }
.ghost { fill: none; stroke: var(--right); stroke-width: 1; opacity: 0.7; }
.probe { stroke: var(--eye); stroke-width: 2; stroke-dasharray: 5 3; }
.probe-t { fill: var(--eye); }
.arrow { stroke: var(--accent); stroke-width: 2.5; }
.tip { fill: var(--accent); stroke: var(--bg); stroke-width: 2; cursor: grab; }
.tip:focus { outline: none; stroke: var(--text); }
.tbl { border-collapse: collapse; font-size: 11px; margin-top: 4px; }
.tbl td, .tbl th { padding: 1px 6px; text-align: right; color: var(--text-muted); font-weight: 400; }
.tbl th { color: var(--text-dim); }
</style>
