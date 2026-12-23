<!--
  推理时计算实验台 · 并行采样 (对应 llm_infer/m23_test_time_compute/tts.py:best_of_n / majority_vote / prm_beam_search)。
  一件事: 多采样之后"靠什么挑"决定上限 —— 投票只能消随机错, 外部判分器才能越过模型自己的众数。
  图 ① 的四条线和图 ② 是 demo 实测的静态数据; 只有公式那条线跟着 p、K 现算。
-->
<template>
  <LabFrame
    title="Test-time compute — 采 N 条之后靠什么挑, 决定能涨到多高"
    sub="- 模拟什么: 在 200 道 4 步算术题上对比并行采样 $N$ 条解答后的不同挑选策略; 其中 32.5% 的题目含有看错运算符的「陷阱步」(错误候选概率 0.56 高于正确候选 0.34)。
      图 ① 四条实测曲线与图 ② 柱状图取自 m23 脚本评测输出, 粉色「公式」曲线按 $1-(1-p^K)^N$ 在前端实时计算。
    - 图上是什么: 上方图 ① 为准确率随采样条数 $N$ ($1 \dots 64$) 的变化曲线, 下方图 ② 为相同 token 预算下的策略对比:
      - 灰色虚线 pass@N 与绿色曲线 BoN + ORM: pass@N 代表 $N$ 条中至少有一条正确的理想上界; BoN + ORM 由带高斯噪声 ($\sigma = 0.5$) 的外部结果判分器挑最高分。
      - 紫色曲线与红色曲线: 紫色为多数投票在全部 200 题上的准确率, 红色为多数投票在含陷阱步子集上的准确率; 粉色虚线为理论公式曲线。
      - 图 ② 对比柱: 相同总 token 预算下, 橙色柱为按步打分剪枝的 PRM beam (width×expand), 绿色柱为跑完再选的 best-of-N + ORM; 绿色短横线标出无噪声 ($\sigma = 0$) PRM 在 4×4 下的准确率 0.970。
    - 可以做什么: 改变采样规模与理论参数:
      - 拖动「采样条数 N」滑杆、拖动图 ① 黄色游标或点击节点改变 $N$; 点击图例按钮可单独隐藏或显示某条曲线。
      - 拖动「单步正确率 p」与「链长 K」滑杆, 观察粉色理论曲线与达到 95% 所需最小条数的变化。
      - 点击图 ② 中的任意一组柱子, 在右侧查看该 token 预算档位的详细对比读数。
    - 应该看到: 增大 $N$ 时 pass@N 与 BoN + ORM 持续上升, 而多数投票在总体 0.71 附近饱和, 在陷阱题子集上超过 $N = 16$ 后反而调头下降 (进入退化区间时右侧读数显示为红色)。
      图 ② 中小预算下 PRM beam 明显领先 (占优时显示为绿色), 52 token 起受判分噪声影响与 best-of-N 接近。"
    module="llm_infer/m23"
    run="python -m llm_infer.m23_test_time_compute.demo"
    :challenge="{
      ask: '当采样条数 N 从 16 增加到 64 时, 多数投票在含陷阱步的题目子集上准确率会上升还是下降?',
      answer: '结论: 准确率反而下降, 从 $N = 16$ 时的 0.254 跌至 $N = 64$ 时的 0.108。\n原因在于陷阱步的输出分布本身偏向错误答案:\n1. 在陷阱步上, 模型生成系统性误解的概率 (0.56) 高于生成正确答案的概率 (0.34), 导致最终答案分布的真实众数就是错解。\n2. 多数投票本质上是用样本众数估计分布众数; $N$ 较小时样本波动偶尔还能让正确答案占多数, $N$ 越大样本众数就越稳定地收敛到错误众数上。\n对比两类挑选策略的能力边界:\n- 多数投票: 完全依赖生成模型自身的概率分布, 只能抹平零均值的随机粗心错, 无法纠正模型分布占优的系统性偏差。\n- best-of-N + ORM: 借助独立于生成分布的外部验证信号打分, 不看候选出现频次, 能从低频少数派中挑出正确解答 ($N = 64$ 时总体准确率达 0.970)。\n理想无噪判分器下 best-of-N 等于 $\\text{pass@}N = 1-(1-p^K)^N$: 取 $p = 0.75$、$K = 4$ 时单条全对概率为 $0.75^4 \\approx 0.316$, 采样 8 条即可达到 $1 - 0.684^8 \\approx 0.952$ (对应右侧「要到 95% 需要几条」显示为 8)。',
    }"
  >
    <template #controls>
      <LabSlider v-model="ni" label="采样条数 N" :min="0" :max="6" :format="(i) => NS[i]" />
      <div class="row">
        <button v-for="s in series" :key="s.key" type="button" :class="{ active: shown[s.key] }" :aria-pressed="shown[s.key]" @click="shown[s.key] = !shown[s.key]">
          <span class="sw" :style="{ background: s.c }" />{{ s.name }}
        </button>
      </div>
      <LabSlider v-model="p" label="单步正确率 p (公式)" :min="0.5" :max="0.95" :step="0.05" :format="(v) => v.toFixed(2)" />
      <LabSlider v-model="K" label="链长 K (公式)" :min="1" :max="8" />
    </template>

    <svg ref="svg" viewBox="0 0 560 192" role="group" aria-label="正确率随 N 的曲线: 四条实测线和一条公式线">
      <text x="4" y="12" class="cap">① 正确率 vs N (横轴按 log₂ N)。实测的四条不随 p、K 变化</text>
      <line v-for="v in [0, 0.25, 0.5, 0.75, 1]" :key="v" x1="44" x2="550" :y1="cy(v)" :y2="cy(v)" class="grid" />
      <text v-for="v in [0, 0.5, 1]" :key="`t${v}`" x="38" :y="cy(v) + 3" class="tick end">{{ v }}</text>
      <template v-for="s in series" :key="s.key">
        <g v-if="shown[s.key]">
          <polyline :points="s.data.map((v, i) => `${cx(i)},${cy(v)}`).join(' ')" class="line" :class="s.key" />
          <g v-for="(v, i) in s.data" :key="i" class="pt" @click="ni = i">
            <circle :cx="cx(i)" :cy="cy(v)" r="9" class="hit" />
            <circle :cx="cx(i)" :cy="cy(v)" :r="i === ni ? 4.5 : 3" class="dot" :class="s.key" />
          </g>
        </g>
      </template>
      <text v-for="(n, i) in NS" :key="`n${i}`" :x="cx(i)" y="186" class="tick">{{ n }}</text>
      <g class="draggable knob" tabindex="0" role="slider" aria-label="拖动改变 N" aria-valuemin="1" aria-valuemax="64" :aria-valuenow="NS[ni]"
        @pointerdown="start($event, { svg, onMove })"
        @keydown.right.prevent="ni = Math.min(6, ni + 1)" @keydown.left.prevent="ni = Math.max(0, ni - 1)">
        <rect :x="cx(ni) - 8" y="18" width="16" height="158" class="grab" />
        <line :x1="cx(ni)" :x2="cx(ni)" y1="18" y2="176" class="cursor" />
        <rect :x="cx(ni) - 5" y="16" width="10" height="14" rx="3" class="handle" />
      </g>
    </svg>

    <p class="blk">② 实测, 不随滑杆变化: 同样的 token 预算下, PRM beam (width×expand) 对 best-of-N (+ORM); 点一组柱子看数字</p>
    <svg viewBox="0 0 560 142" role="group" aria-label="同 token 下 PRM beam 与 best-of-N 的对比">
      <g v-for="(r, i) in BEAM" :key="r.cfg" class="grp" tabindex="0" role="button" :aria-label="`预算 ${r.tok} token`" :aria-pressed="i === bi" @click="bi = i" @keydown.enter="bi = i">
        <rect :x="gx(i) - 6" y="4" width="104" height="136" class="hit" :class="{ sel: i === bi }" />
        <rect :x="gx(i)" :y="by(r.beam)" width="40" :height="by(0) - by(r.beam)" class="bar beam" />
        <rect :x="gx(i) + 46" :y="by(r.bon)" width="40" :height="by(0) - by(r.bon)" class="bar bon" />
        <text :x="gx(i) + 20" :y="by(r.beam) - 3" class="tick">{{ r.beam.toFixed(2) }}</text>
        <text :x="gx(i) + 66" :y="by(r.bon) - 3" class="tick">{{ r.bon.toFixed(2) }}</text>
        <text :x="gx(i) + 43" y="136" class="tick">{{ r.tok }} tok</text>
      </g>
      <line :x1="gx(3) - 2" :x2="gx(3) + 42" :y1="by(0.97)" :y2="by(0.97)" class="ideal" />
      <text :x="gx(3) + 44" :y="by(0.97) + 3" class="tick start">σ=0</text>
    </svg>
    <p class="legend"><span class="sw beam" /> PRM beam <span class="sw bon" /> best-of-N + ORM</p>

    <template #stats>
      <div class="kv"><span>N = {{ NS[ni] }}: best-of-N + ORM / pass@N 的正确率</span><b :class="BON[ni] > 0.9 ? 'good' : ''">{{ BON[ni].toFixed(3) }} / {{ PASS[ni].toFixed(3) }}</b></div>
      <div class="kv"><span>多数投票的正确率 (全部题 / 只看陷阱题)</span><b :class="ni > PEAK && VOTE_TRAP[ni] < VOTE_TRAP[PEAK] ? 'bad' : ''">{{ VOTE[ni].toFixed(3) }} / {{ VOTE_TRAP[ni].toFixed(3) }}</b></div>
      <div class="kv"><span>公式 <Tex text="$1-(1-p^K)^N$" /> 的值 / 要到 95% 需要几条</span><b>{{ passN.toFixed(3) }} / {{ n95 }}</b></div>
      <div class="kv"><span>② PRM beam {{ BEAM[bi].cfg }} 对 best-of-{{ BEAM[bi].n }} ({{ BEAM[bi].tok }} token)</span><b :class="BEAM[bi].beam > BEAM[bi].bon ? 'good' : 'bad'">{{ BEAM[bi].beam.toFixed(3) }} 对 {{ BEAM[bi].bon.toFixed(3) }}</b></div>
      <div class="lab-note">
        <p>图 ① 的四条实测线和图 ② 的数字来自 demo 的 [1] [2] 段输出。「公式」那条按单条正确率 <Tex :text="`$q = p^K = ${q.toFixed(3)}$`" /> 在前端现算。</p>
        <p>图 ② 的读法:</p>
        <ul class="pts">
          <li>token 预算小时 PRM beam 赢 (28 token: 0.865 对 0.747): 错的一步当场被剪掉, 省下的 token 花在别的候选上。</li>
          <li>52 token 起打平甚至略输。</li>
          <li>PRM 判分无噪声时 4×4 能到 0.970 (绿色短横线), 差距来自判分噪声 σ = 0.5: 候选变多后更容易有错步被正噪声抬高。</li>
        </ul>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, reactive, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import Tex from '@/components/Tex.vue'
import { useDrag } from '@/composables/useDrag.js'
import { argmax, clamp } from '@/utils/labmath.js'

// 数据: python -m llm_infer.m23_test_time_compute.demo 的 [1] 段 (每题 64 条切成互不重叠的 N 条一组)
const NS = [1, 2, 4, 8, 16, 32, 64]
const PASS = [0.275, 0.471, 0.701, 0.876, 0.973, 1.0, 1.0]
const BON = [0.275, 0.439, 0.628, 0.775, 0.865, 0.94, 0.97]
const VOTE = [0.275, 0.277, 0.388, 0.569, 0.706, 0.725, 0.71]
const VOTE_TRAP = [0.151, 0.154, 0.169, 0.246, 0.254, 0.2, 0.108]
// 同一 demo 的 [2] 段: PRM beam 的 token = expand + (K−1)·width·expand, BoN 取同 token 数的 N
const BEAM = [
  { cfg: '1×2', tok: 8, beam: 0.575, n: 2, bon: 0.442 },
  { cfg: '2×2', tok: 14, beam: 0.68, n: 4, bon: 0.623 },
  { cfg: '2×4', tok: 28, beam: 0.865, n: 7, bon: 0.747 },
  { cfg: '4×4', tok: 52, beam: 0.83, n: 13, bon: 0.849 },
  { cfg: '4×8', tok: 104, beam: 0.92, n: 26, bon: 0.932 },
]
const SERIES = [
  { key: 'pass', name: 'pass@N', data: PASS, c: 'var(--text-muted)' },
  { key: 'bon', name: 'BoN + ORM', data: BON, c: 'var(--left)' },
  { key: 'vote', name: '多数投票', data: VOTE, c: 'var(--accent)' },
  { key: 'trap', name: '投票 · 陷阱题', data: VOTE_TRAP, c: 'var(--danger)' },
]
const PEAK = argmax(VOTE_TRAP)   // 陷阱题上投票的拐点 (N=16): 过了它, N 再大反而变差

const ni = ref(4), bi = ref(2), p = ref(0.75), K = ref(4)
const shown = reactive({ pass: true, bon: true, vote: true, trap: true, form: true })
const svg = ref(null)
const { start } = useDrag()

const cx = (i) => 60 + i * 80
const cy = (v) => 176 - v * 150
const gx = (i) => 14 + i * 110
const by = (v) => 124 - v * 100
const onMove = ({ x }) => { ni.value = clamp(Math.round((x - 60) / 80), 0, 6) }

// ★ 完美判分器下 best-of-N 就是 pass@N: 只要 N 条里有一条对
const q = computed(() => p.value ** K.value)
const passN = computed(() => 1 - (1 - q.value) ** NS[ni.value])
const n95 = computed(() => (q.value >= 0.95 ? 1 : Math.ceil(Math.log(0.05) / Math.log(1 - q.value))))
// 公式曲线和实测线画在同一张图里: 拖 p、K 时只有它动
const series = computed(() => [...SERIES, { key: 'form', name: '公式 (跟 p、K 变)', data: NS.map((n) => 1 - (1 - q.value) ** n), c: 'var(--right)' }])
</script>

<style scoped>
svg { min-width: 540px; touch-action: pan-x pan-y; }
.cap { font-size: 10px; fill: var(--text-muted); }
.grid { stroke: var(--border); }
.tick { font-size: 9px; fill: var(--text-dim); text-anchor: middle; }
.tick.end { text-anchor: end; }
.tick.start { text-anchor: start; fill: var(--left); }
polyline.line { fill: none; stroke-width: 2; }
.pass { stroke: var(--text-muted); fill: var(--text-muted); }
.bon { stroke: var(--left); fill: var(--left); }
.vote { stroke: var(--accent); fill: var(--accent); }
.trap { stroke: var(--danger); fill: var(--danger); }
.form { stroke: var(--right); fill: var(--right); }
.line.pass { stroke-dasharray: 4 3; }
.line.form { stroke-dasharray: 7 3; }
.pt { cursor: pointer; }
.hit { fill: transparent; cursor: pointer; }
.hit.sel { fill: var(--accent-soft); }
.grp { outline: none; }
.grp:focus-visible .hit { stroke: var(--warn); }
.cursor { stroke: var(--warn); stroke-dasharray: 3 3; }
.grab { fill: transparent; }
.knob { cursor: ew-resize; outline: none; }
.handle { fill: var(--warn); stroke: var(--bg-card); }
.knob:focus-visible .handle { stroke: var(--text); stroke-width: 2; }
.blk { font-size: 12px; color: var(--text-muted); margin: 14px 0 4px; }
.legend { font-size: 11px; color: var(--text-dim); margin-top: 4px; }
.sw.beam { background: var(--eye); }
.sw.bon { background: var(--left); opacity: 0.7; }
.bar.beam { fill: var(--eye); }
.bar.bon { fill: var(--left); opacity: 0.7; }
.ideal { stroke: var(--left); stroke-width: 2; }
.sw { display: inline-block; width: 10px; height: 10px; margin-right: 4px; border-radius: 2px; vertical-align: -1px; }
</style>
