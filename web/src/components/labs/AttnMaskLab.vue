<!--
  注意力掩码实验台 (窗口 + sink 对应 llm_infer/m16_attention_sinks)。
  只讲一件事: 同一套 QKV 投影, 换一张 mask 就是另一个模型。
  矩阵的行是 query (在看的位置), 列是 key (被看的位置)。
-->
<template>
  <LabFrame
    title="注意力掩码实验台 — 每个位置能看见哪些历史位置?"
    sub="- 模拟什么: 把全因果 (LLaMA)、滑动窗口 (Mistral)、窗口加 sink (StreamingLLM) 与 top-k 动态稀疏 (DSA) 四类注意力掩码画成二维可见性网格, 对比它们的注意力计算量与单层 KV cache 条目上限。
  被掩码屏蔽的位置在进入 softmax 前置为 $-\infty$, 归一化后权重严格为 0。
- 图上是什么: 一张 $T \times T$ 的注意力可见性矩阵, 第 $i$ 行是第 $i$ 个 query, 第 $j$ 列是第 $j$ 个 key:
  - 主色方格: 当前掩码允许该 query 访问的可见 key。
  - sink 专属色列: sink 模式下序列开头永久保留的汇聚点 token。
  - 灰色方格与右上空白区: 灰色是被窗口或稀疏策略裁掉的历史位置; 右上三角是被因果约束屏蔽的未来位置。
  - 细线行框: 当前鼠标或键盘选中的目标 query 行。
- 可以做什么: 动手试三件事:
  - 点击顶部按钮切换 4 种掩码模式, 再拖动「序列长度 T」观察着色面积怎样随长度变化。
  - 按当前模式拖动「窗口 W」「sink 数 S」或「稀疏候选 top-k」滑杆, 改变单行可见范围。
  - 鼠标悬停或点击矩阵任意一行 (或聚焦后按上下方向键), 在右侧查看该 query 实际可见的 key 数。
- 应该看到: 拉长序列长度 $T$ 时, 全因果掩码的着色格数按 $O(T^2)$ 增长, 而其余三种模式都按线性级增长。
  但看右侧「生成时每层要存的 KV cache 条目上限」: 滑动窗口封顶为 $W$, sink 模式封顶为 $S+W$, 而 top-k 动态稀疏虽然省了计算量, 却仍需保留全部 $T$ 条历史 K/V, 因为后续新 query 随时可能重新选中早期位置。"
    module="llm_infer/m16"
    run="python -m llm_infer.m16_attention_sinks.demo"
    :challenge="{
      ask: '固定滑动窗口大小 $W = 6$, 把序列长度 $T$ 从 24 调大到 48 时, 可见格子数会变成原来的几倍? KV cache 条目上限怎么变?\n再切到全因果模式做同样操作对比。',
      answer: '结论: 滑动窗口下可见格子数约变为 2 倍、KV cache 上限保持 6 不变; 全因果下可见格子数约变为 4 倍、KV cache 上限翻倍到 48。\n两组模式的具体变化如下:\n- 滑动窗口 ($W = 6$): 可见格子数从 129 增至 273 (约 2.1 倍), 随 $T$ 线性增长; 除开头不足窗口宽度的几行外, 每行最多只看 6 个 key。解码时显存只需滚动保留最近 6 个 token 的 K/V。\n- 全因果模式: 可见格子数从 300 增至 1176 (约 3.9 倍), 按 $T(T+1)/2$ 呈平方级增长; KV cache 条目上限从 24 涨到 48, 随 $T$ 线性增长。\n代价与边界: 滑动窗口把计算量从 $O(T^2)$ 降到 $O(T \\cdot W)$、把缓存压到 $O(W)$, 代价是单层无法直接读取窗口外的早期位置, 远距离信息只能靠多层堆叠逐层接力传递 ($L$ 层理论感受野上界为 $1 + L(W-1)$)。',
    }"
  >
    <template #controls>
      <div class="row" role="group" aria-label="选择注意力掩码模式">
        <button
          v-for="m in modes" :key="m.id" type="button"
          :class="{ active: mode === m.id }" :aria-pressed="mode === m.id" @click="mode = m.id"
        >{{ m.label }}</button>
      </div>
      <LabSlider v-model="T" label="序列长度 T (矩阵的行数和列数)" :min="8" :max="48" :step="4" />
      <LabSlider v-if="mode === 'swa' || mode === 'sink'" v-model="W" label="窗口 W (每个 query 能回看最近几个)" :min="2" :max="16" />
      <LabSlider v-if="mode === 'sink'" v-model="S" label="sink 数 S (开头永久保留几个)" :min="1" :max="4" />
      <LabSlider v-if="mode === 'topk'" v-model="K" label="稀疏候选 top-k (每个 query 最多挑几个 key)" :min="2" :max="16" />
    </template>

    <svg :viewBox="`0 0 ${size + M} ${size + M}`" class="mask-grid" role="group" :aria-label="maskAriaLabel">
      <text :x="M" :y="M * 0.6" class="ax" :font-size="fs">列 = key j (被看的位置) →  0 … {{ T - 1 }}</text>
      <text :transform="`translate(${M * 0.4}, ${M}) rotate(90)`" class="ax" :font-size="fs">行 = query i (在看的位置) →  0 … {{ T - 1 }}</text>
      <g v-for="(row, i) in grid" :key="i" @mouseenter="q = i" @click="q = i">
        <rect
          v-for="(c, j) in row" :key="j"
          :x="M + j * cell" :y="M + i * cell" :width="cell - 0.6" :height="cell - 0.6" :class="'cell ' + c"
        />
      </g>
      <rect
        class="qrow" :x="M - 1" :y="M + q * cell - 0.8" :width="size + 1" :height="cell + 1"
        tabindex="0" role="slider" aria-label="选中的 query 行" :aria-valuenow="q" aria-valuemin="0" :aria-valuemax="T - 1"
        @keydown.up.prevent="q = Math.max(0, q - 1)" @keydown.down.prevent="q = Math.min(T - 1, q + 1)"
      />
    </svg>
    <ul class="mask-legend" aria-label="矩阵颜色图例">
      <li><span class="swatch visible" aria-hidden="true"></span>这个 query 能看见的 key</li>
      <li v-if="mode === 'sink'"><span class="swatch sink" aria-hidden="true"></span>永久保留的 sink (开头几个 token)</li>
      <li><span class="swatch evicted" aria-hidden="true"></span>被当前策略裁掉的历史</li>
      <li><span class="swatch future" aria-hidden="true"></span>未来 token (因果屏蔽, 永远看不见)</li>
    </ul>

    <template #stats>
      <div aria-live="polite" aria-atomic="true" class="live">
        <div class="mode-summary">
          <span>当前机制</span>
          <strong>{{ currentModeLabel }}</strong>
          <p>{{ modeSummary }}</p>
        </div>
        <div class="kv"><span>可见格子数 (正比于注意力计算量 FLOPs)</span><b>{{ visibleCount }}</b></div>
        <div class="kv"><span>相对全因果的计算量</span><b :class="{ good: pctOfFull < 100 }">{{ pctOfFull }}%</b></div>
        <div class="kv"><span>生成时每层要存的 KV cache 条目上限</span><b :class="{ good: kv.n < T }">{{ kv.n }} = {{ kv.o }}</b></div>
        <div class="kv"><span>query {{ q }} 看得见的 key 数 / 它和之前的位置数</span><b>{{ qSeen }} / {{ q + 1 }}</b></div>
        <p class="lab-note"><Tex :text="modeNote" /></p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import Tex from '@/components/Tex.vue'
import { range, sum } from '@/utils/labmath.js'

const modes = [
  { id: 'full', label: '全因果 (LLaMA)' },
  { id: 'swa', label: '滑动窗口 (Mistral)' },
  { id: 'sink', label: '窗口+sink (StreamingLLM)' },
  { id: 'topk', label: 'top-k 稀疏 (DSA)' },
]

const mode = ref('swa')
const T = ref(24)
const W = ref(6)
const S = ref(2)
const K = ref(6)
const q = ref(23)          // 选中的 query 行, 默认最后一行
const cell = 12
watch(T, (t) => { q.value = t - 1 })

// 画布随 T 缩放, 边距和字号按比例取, 渲染出来的字大小基本不变
const size = computed(() => T.value * cell)
const M = computed(() => size.value * 0.07)
const fs = computed(() => size.value * 0.03)

// top-k 稀疏: 确定性伪随机挑历史位置 (模拟 indexer 选中的 token)
const hash = (i, j) => {
  const h = (i * 2654435761 + j * 40503) % 2147483647
  return (h ^ (h >> 7)) % 997
}

// ★ 整张 mask 一次算完: grid[i][j] 是 query i 对 key j 的状态
const grid = computed(() => range(T.value).map((i) => {
  // topk: 保留对角附近 2 个 + 按 hash 选出的 k-2 个
  const keep = mode.value === 'topk'
    ? new Set(range(Math.max(0, i - 1)).map((p) => [hash(i, p), p]).sort((a, b) => a[0] - b[0]).slice(0, Math.max(0, K.value - 2)).map(([, p]) => p))
    : null
  return range(T.value).map((j) => {
    if (j > i) return 'future'                       // 因果性永远成立
    if (mode.value === 'full') return 'visible'
    if (mode.value === 'topk') return i - j <= 1 || keep.has(j) ? 'visible' : 'evicted'
    if (j > i - W.value) return 'visible'
    return mode.value === 'sink' && j < S.value ? 'sink' : 'evicted'
  })
}))

const seen = (row) => row.filter((c) => c === 'visible' || c === 'sink').length
const visibleCount = computed(() => sum(grid.value.map(seen)))
const pctOfFull = computed(() => Math.round((visibleCount.value / ((T.value * (T.value + 1)) / 2)) * 100))
const qSeen = computed(() => seen(grid.value[q.value] ?? []))

const kv = computed(() => ({
  full: { n: T.value, o: 'O(T)' },
  swa: { n: Math.min(T.value, W.value), o: 'O(W)' },
  sink: { n: Math.min(T.value, W.value + S.value), o: 'O(S+W)' },
  topk: { n: T.value, o: 'O(T)' },
}[mode.value]))

const modeNote = computed(() => ({
  full: '每个位置读取全部历史。计算量 $O(T^2)$、KV cache $O(T)$, 是长上下文的双重瓶颈。',
  swa: '只读取最近 $W$ 个位置。更远的信息靠多层堆叠接力传递, $L$ 层感受野上界为 $1 + L(W-1)$。源码: mistral.py',
  sink: '滑动窗口 + 永久保留开头 $S$ 个注意力汇聚点 (attention sink)。源码: llm_infer/m16_attention_sinks',
  topk: 'DSA: 历史缓存全量保留 ($O(T)$ 显存), 但每步只对 indexer 选出的 $k$ 个位置算注意力, 省计算而不省显存。',
}[mode.value]))

const currentModeLabel = computed(() => modes.find((item) => item.id === mode.value)?.label || mode.value)

const modeSummary = computed(() => ({
  full: `第 ${T.value} 个 token 可以回看全部 ${T.value} 个历史位置; 上下文越长, 计算与 KV 都持续增长。`,
  swa: `每个 query 只保留最近 ${Math.min(T.value, W.value)} 个位置; 旧信息必须跨层逐步传递。`,
  sink: `最近 ${Math.min(T.value, W.value)} 个位置负责局部信息, 开头 ${Math.min(T.value, S.value)} 个 sink 一直保留, 接住多余的注意力。`,
  topk: `全部 ${T.value} 个 KV 仍被保存, 但每个 query 只选择最多 ${Math.min(T.value, K.value)} 个位置参与注意力计算。`,
}[mode.value]))

const maskAriaLabel = computed(() =>
  `${currentModeLabel.value} 的 ${T.value}×${T.value} 因果掩码, 行是 query, 列是 key。${visibleCount.value} 个历史关系可见, 占全因果计算的 ${pctOfFull.value}%。${modeSummary.value}`
)
</script>

<style scoped>
.mask-grid { width: 100%; max-width: 440px; border-radius: var(--radius-sm); background: var(--code-bg); padding: 4px; }
.ax { fill: var(--text-muted); }
.qrow { fill: none; stroke: var(--text); stroke-width: 0.8; pointer-events: none; }
.qrow:focus-visible { outline: none; stroke: var(--accent); stroke-width: 1.6; }
.mask-legend { display: flex; flex-wrap: wrap; gap: 6px 12px; margin-top: 8px; list-style: none; color: var(--text-muted); font-size: 10.5px; }
.mask-legend li { display: inline-flex; align-items: center; gap: 5px; }
.swatch { width: 10px; height: 10px; border-radius: 2px; border: 1px solid var(--border-strong); }
.swatch.visible { background: var(--accent); }
.swatch.sink { background: var(--eye); }
.swatch.evicted { background: var(--border); }
.swatch.future { background: transparent; }

.cell.visible { fill: var(--accent); }
.cell.sink { fill: var(--eye); }
.cell.evicted { fill: var(--border); }
.cell.future { fill: transparent; }

.live { display: flex; flex-direction: column; gap: 10px; }
.mode-summary { padding: 11px 13px; border: 1px solid color-mix(in srgb, var(--accent) 38%, var(--border)); border-radius: var(--radius-sm); background: var(--accent-soft); }
.mode-summary span { display: block; color: var(--accent); font-size: 9.5px; font-weight: 700; letter-spacing: 0.7px; }
.mode-summary strong { display: block; margin-top: 2px; font-size: 13px; }
.mode-summary p { margin-top: 4px; color: var(--text-muted); font-size: 11.5px; line-height: 1.65; text-wrap: pretty; }
</style>
