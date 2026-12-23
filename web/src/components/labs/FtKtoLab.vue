<!--
  KTO 实验台。公式与 llm_finetune/methods/kto.py:KTOLoss 相同 (β=0.5, z0 = 0 —— 本例 z0 全程被 clamp 成 0)。
  只讲一件事: 单条 👍 / 👎 也能训, 但好坏不均时, 两类样本的总推力 λ·n 必须拉平。
  曲线和推力是前端实时算的; 右侧表格是 python -m llm_finetune.run_finetune.kto.train_kto 的输出, 不随控件变化。
-->
<template>
  <LabFrame
    title="KTO — 单条 👍/👎 也能训, 但好坏 1:9 时 λ 必须跟着调"
    sub="- 模拟什么: 展示 KTO 在非成对单边反馈下的单样本梯度推力 $|\partial v/\partial r| = \lambda\beta\sigma(1-\sigma)$ 与整批正负总推力对比 (固定 $\beta = 0.5, z_0 = 0, \lambda_D = 1$)。
  当批内好坏样本条数失衡时, 必须调节坏样本权重 $\lambda_U$ 使有效总权重 $\lambda_D n_D$ 与 $\lambda_U n_U$ 拉平。
- 图上是什么: 从上到下由四部分联动组成 (右侧附带 train_kto.py 留出集固定实测表):
  - 顶部 10 格样本条: 表示单个 batch 内好样本 (绿色 👍) 与坏样本 (红色 👎) 的条数比例。
  - 中部推力曲线与紫色竖线: 绿线和红线分别是单条好样本与单条坏样本在不同隐式奖励 $r$ 处的梯度推力; 紫色竖线标出当前考察的 $r$ 位置。
  - 底部两根对比横条: 当前 $r$ 位置上整批好样本与整批坏样本各自叠加后的总推力。
- 可以做什么: 动手试三步:
  - 点击「好:坏 = 1:1」或「好:坏 = 1:9」预设按钮, 或拖动「好样本条数 n_D」滑杆改变正负配比。
  - 拖动「坏样本权重 λ_U」滑杆调整坏样本曲线高度, 观察右侧「两者之比」何时进入推荐区间并显示为绿色。
  - 左右拖动图中的紫色竖线 (或聚焦后按左右方向键), 查看不同隐式奖励 $r$ 下的推力衰减。
- 应该看到: 切换到「好:坏 = 1:9」且保持 $\lambda_U = 1$ 时, 底部坏样本总推力达到好样本的 9 倍; 将 $\lambda_U$ 拖到约 0.11 ($1/9$) 后两根总推力横条重新拉平, 对应右侧实测表中生成 EM 从 0.000 恢复到 0.254。"
    module="llm_finetune/methods/kto.py"
    run="python -m llm_finetune.run_finetune.kto.train_kto"
    :challenge="{
      ask: '点击「好:坏 = 1:9」并保持 $\\lambda_U = 1.00$ 不变:\n1. 此时坏样本的总梯度推力是好样本的几倍? 在这种失衡合力下模型输出分布会发生什么退化?\n2. 拖动 $\\lambda_U$ 滑杆把两类总推力重新拉平, $\\lambda_U$ 应调到多少?',
      answer: '结论: 坏样本总推力是好样本的 9 倍, 会无差别压低所有常规回复的概率导致生成崩溃; 把 $\\lambda_U$ 调到 0.11 (约 $1/9$) 即可恢复平衡。\n- 样本条数放大合力: 当 $\\lambda_D = \\lambda_U = 1$ 时单样本梯度幅值相同, 批内 9 条坏样本叠加出的下压合力是 1 条好样本上推力的 9 倍。\n- 全面压低引发崩溃: 缺乏正向拉力制衡时, 优化器会把概率质量挤向异常 token 以压低所有回复的 $r = \\log(\\pi/\\pi_{\\text{ref}})$。\n  本仓库实测「KTO 1:9, 不调 λ」配置下, $\\log\\pi(\\text{chosen})$ 从 -4.03 骤降至 -30.02, 偏好准确率退回 0.492, 贪心 EM 跌至 0.000。\n- 配平公式与实测恢复: 按 $\\lambda_D n_D \\approx \\lambda_U n_U$ 代入 $1 \\times 1 = \\lambda_U \\times 9$, 解得 $\\lambda_U \\approx 0.11$ (论文建议比值落在 1 至 $4/3$ 之间); 调权后留出集偏好准确率恢复到 0.988, 贪心 EM 达 0.254。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: nD === 5 }" @click="nD = 5">好:坏 = 1:1</button>
        <button type="button" :class="{ active: nD === 1 }" @click="nD = 1">好:坏 = 1:9</button>
      </div>
      <LabSlider v-model="nD" label="好样本条数 n_D" :min="1" :max="5" unit=" / 10" />
      <LabSlider v-model="lamU" label="坏样本权重 λ_U" :min="0.05" :max="1.2" :step="0.01" :format="(v) => v.toFixed(2)" />
    </template>

    <div class="cells batch" style="grid-template-columns: repeat(10, 26px);">
      <span v-for="i in 10" :key="i" class="cell" :class="i <= nD ? 'ok' : 'bad'">{{ i <= nD ? '👍' : '👎' }}</span>
    </div>

    <svg ref="svgEl" viewBox="0 0 560 170" role="group" aria-label="单条样本的推力曲线">
      <line x1="30" y1="140" x2="550" y2="140" class="axis" />
      <line :x1="RX(0)" y1="20" :x2="RX(0)" y2="140" class="axis" />
      <text :x="RX(0) + 4" y="156" class="t">r = z0 = 0</text>
      <path :d="curve(LAM_D)" fill="none" stroke="var(--left)" stroke-width="2" />
      <path :d="curve(lamU)" fill="none" stroke="var(--danger)" stroke-width="2" />
      <text x="34" y="30" class="t" style="fill: var(--left)">好: λ_D·β·σ(1−σ)  (λ_D = 1)</text>
      <text x="34" y="46" class="t" style="fill: var(--danger)">坏: λ_U·β·σ(1−σ)  (λ_U = {{ lamU.toFixed(2) }})</text>
      <!-- 拖竖线 = 改隐式奖励 r -->
      <line :x1="RX(r)" y1="16" :x2="RX(r)" y2="140" stroke="var(--accent)" stroke-width="2" />
      <rect
        class="draggable focus-inset" :x="RX(r) - 8" y="8" width="16" height="136" fill="transparent"
        tabindex="0" role="slider" aria-label="隐式奖励 r" :aria-valuenow="r.toFixed(1)" aria-valuemin="-10" aria-valuemax="10"
        @pointerdown="start($event, { svg: svgEl, onMove: ({ x }) => setR((x - 290) / 26) })"
        @keydown.right.prevent="setR(r + 0.5)" @keydown.left.prevent="setR(r - 0.5)"
      />
      <text :x="RX(r) + 5" y="20" class="t">r = {{ r.toFixed(1) }}</text>
    </svg>

    <div class="push">
      <div v-for="b in pushes" :key="b.id" class="prow">
        <span class="pl">{{ b.name }}</span>
        <i class="pbar" :style="{ width: (b.v / pmax) * 100 + '%', background: b.color }" />
        <span class="mono pv">{{ b.v.toFixed(3) }}</span>
      </div>
    </div>

    <template #stats>
      <div class="kv"><span>好样本总权重 λ_D·n_D</span><b>{{ (LAM_D * nD).toFixed(2) }}</b></div>
      <div class="kv"><span>坏样本总权重 λ_U·n_U</span><b>{{ (lamU * nU).toFixed(2) }}</b></div>
      <div class="kv"><span>两者之比 (论文建议 1 到 1.33)</span><b :class="inBand ? 'good' : 'bad'">{{ balance.toFixed(2) }}</b></div>
      <div class="kv"><span>整批净推力</span><b :class="inBand ? 'good' : 'bad'">{{ balance > 4 / 3 ? '偏向推高' : balance < 0.99 ? '偏向压低' : '大致拉平' }}</b></div>
      <p class="tcap">train_kto.py 留出集 (实测, 不随左侧变化)</p>
      <table class="cmp mono">
        <thead><tr><th>配置</th><th>偏好准确率</th><th>log π(chosen)</th><th>贪心 EM</th></tr></thead>
        <tbody>
          <tr v-for="m in MEASURED" :key="m.name"><td>{{ m.name }}</td><td>{{ m.acc }}</td><td>{{ m.lpc }}</td><td>{{ m.em }}</td></tr>
        </tbody>
      </table>
      <p class="lab-note">前向算力代价: 相同模型前向预算下, DPO 每步可处理 128 条带标签回复, 而 KTO 仅处理 64 条。另一半前向算力用于错配样本对以估计 KL 参考点 z0 (本例中 z0 经截断后恒为 0)。</p>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, range } from '@/utils/labmath.js'

const BETA = 0.5, LAM_D = 1
// train_kto.py 输出表, 原样抄录
const MEASURED = [
  { name: 'SFT 起点', acc: '0.965', lpc: '−4.03', em: '0.332' },
  { name: 'DPO 成对', acc: '0.996', lpc: '−4.25', em: '0.121' },
  { name: 'KTO 1:1', acc: '0.992', lpc: '−3.73', em: '0.324' },
  { name: 'KTO 1:9, λ_U = 1/9', acc: '0.988', lpc: '−4.12', em: '0.254' },
  { name: 'KTO 1:9, 不调 λ', acc: '0.492', lpc: '−30.02', em: '0.000' },
]
const nD = ref(5), lamU = ref(1), r = ref(0)
const svgEl = ref(null)
const { start } = useDrag()
const setR = (v) => { r.value = clamp(Math.round(v * 2) / 2, -10, 10) }

const nU = computed(() => 10 - nD.value)
// ★ 要拉平的量是 λ·n, 不是 λ: λ_D·n_D / (λ_U·n_U)
const balance = computed(() => (LAM_D * nD.value) / (lamU.value * nU.value))
const inBand = computed(() => balance.value >= 0.99 && balance.value <= 4 / 3)   // 0.99: 滑杆步长 0.01 凑不出精确的 1/9

const sig = (x) => 1 / (1 + Math.exp(-x))
// |∂v/∂r|: 好 v = λ_D σ(β(r − z0)), 坏 v = λ_U σ(β(z0 − r)); 两者导数的大小形状一样, 只差 λ
const grad = (lam, x) => { const s = sig(BETA * x); return lam * BETA * s * (1 - s) }
const RX = (x) => 290 + x * 26
const GY = (g) => 140 - g * 800
const curve = (lam) => range(81).map((i) => {
  const x = -10 + i * 0.25
  return `${i ? 'L' : 'M'} ${RX(x).toFixed(1)} ${GY(grad(lam, x)).toFixed(1)}`
}).join(' ')
const pushes = computed(() => [
  { id: 'd', name: `好样本 × ${nD.value}`, v: nD.value * grad(LAM_D, r.value), color: 'var(--left)' },
  { id: 'u', name: `坏样本 × ${nU.value}`, v: nU.value * grad(lamU.value, r.value), color: 'var(--danger)' },
])
const pmax = computed(() => Math.max(...pushes.value.map((b) => b.v), 1e-9))
</script>

<style scoped>
.batch { margin-bottom: 12px; }
.batch .cell { width: 26px; height: 26px; font-size: 13px; }
.t { font-size: 11px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.axis { stroke: var(--border-strong); stroke-dasharray: 3 3; }
.push { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
.prow { display: grid; grid-template-columns: 90px 1fr 56px; gap: 8px; align-items: center; font-size: 12px; color: var(--text-muted); }
.pbar { display: block; height: 12px; border-radius: 2px; }
.pv { text-align: right; color: var(--text); }
.tcap { font-size: 11px; color: var(--text); margin-top: 4px; }
.cmp { width: 100%; border-collapse: collapse; font-size: 10px; }
.cmp th, .cmp td { border: 1px solid var(--border); padding: 3px 4px; text-align: left; color: var(--text-muted); }
.cmp th { color: var(--text); background: var(--bg-elev); }
</style>
