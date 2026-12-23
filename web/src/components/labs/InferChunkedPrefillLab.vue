<!-- Chunked prefill 实验台 (llm_infer/m06): token 预算 B 是 TBT 与 TTFT 之间的旋钮。代价模型与 Python CostModel 相同。 -->
<template>
  <LabFrame
    title="Chunked prefill — 长 prompt 切块混进 decode, 用 token 预算封顶卡顿"
    sub="- 模拟什么: 当前有 D 个在线用户正在逐 token 解码, 第 3 步新到达一条长度为 P 的长 prompt, 对比「整段 prefill 优先」与「分块混批 (Sarathi)」两种调度对流式延迟的影响。
      这里沿用 m06 的线性代价模型估算单步耗时 ($20\text{ ms} + 0.25\text{ ms} \times \text{本步总 token 数}$), 并非真卡实测。
    - 图上是什么: 上方为每步前向耗时柱状图, 下方为真实物理时间轴 (ms):
      - 上方耗时柱: 灰色底座是每步固定的 20 ms 开销, 绿色段是活跃 decode 配额, 黄色段是新请求 prefill 配额; 红色水平虚线标出分块模式下的单步耗时上限 ($20 + 0.25 \times B$)。
      - 下方时间轴: 绿色圆点是在线 decode 用户收到每个新 token 的时刻, 相邻两点间距即步间延迟 TBT, 红色粗线段标出全程最大 TBT; 黄色横线段标出新到达长请求的首 token 延迟 TTFT。
    - 可以做什么: 切换混批策略并调节预算旋钮:
      - 点击「prefill 优先 (整段)」或「分块混批 (Sarathi)」切换策略。
      - 拖动「token 预算 B」、「长 prompt 长度 P」与「正在 decode 的用户 D」滑杆改变单步配额与负载。
      - 用步进播放器回放或直接点击任意柱子, 查看该步混跑的 decode 与 prefill token 明细。
    - 应该看到: 整段 prefill 模式下会出现一根极高的耗时柱, 导致所有在线 decode 用户出现长停顿空白; 切到分块混批后所有柱高都被压在红色虚线以内, 最大 TBT 大幅下降, 代价是新请求的黄色 prefill 分散到多步完成、自身 TTFT 变长。
      右侧对比读数中, 分块模式比整段模式低 10% 以上时显示为绿色, 高 10% 以上时显示为红色。"
    module="llm_infer/m06"
    run="python -m llm_infer.m06_chunked_prefill.demo"
    :challenge="{
      ask: '把单步 token 预算 B 从 128 一路拖到 1024: 是否存在某个预算值 B, 能让在线用户的最大 TBT 与新请求的 TTFT 同时达到最优?',
      answer: '结论: 不存在, 压低其中一项必然推高另一项。\n在默认参数 ($P = 1024$、$D = 4$) 下对比三档读数:\n- $B = 128$: 在线用户最大 TBT 压低至 52 ms, 但新请求 TTFT 升至 445 ms。\n- $B = 1024$: 最大 TBT 回升至 276 ms, 新请求 TTFT 缩短至 298 ms。\n- 整段 prefill 基线: 最大 TBT 高达 297 ms, 新请求 TTFT 最短, 为 276 ms。\n预算 B 越小, 单步耗时上限 $20 + 0.25 \\cdot B$ 越低, 在线 decode 请求遭遇的最大停顿就越小; 但同时会从两方面拉长新请求的 TTFT:\n1. 长 prompt 被切成更多分块, 每多跨一步就要多付一次 20 ms 的固定启动与权重读取开销。\n2. 每个混批步都要先扣掉 D 个活跃 decode 请求的配额, 实际留给 prefill 推进的容量只有 $B - D$ 个 token。\n因此单步预算 B (对应 vLLM 的 max_num_batched_tokens 或 SGLang 的 chunked_prefill_size) 本质上是在线流式平滑度 (TBT) 与新请求首字响应 (TTFT) 之间的权衡旋钮。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: mode === 'whole' }" @click="mode = 'whole'">prefill 优先 (整段)</button>
        <button type="button" :class="{ active: mode === 'chunk' }" @click="mode = 'chunk'">分块混批 (Sarathi)</button>
      </div>
      <LabSlider v-model="budget" label="token 预算 B" :min="32" :max="1024" :step="32" />
      <LabSlider v-model="P" label="长 prompt 长度 P" :min="256" :max="2048" :step="128" />
      <LabSlider v-model="D" label="正在 decode 的用户 D" :min="1" :max="16" />
      <StepPlayer :stepper="stepper" :label="`第 ${stepper.step.value} 步`" />
    </template>

    <svg class="tl" :viewBox="`0 0 ${W} 264`" role="group" aria-label="每步耗时与 token 到达时间轴">
      <line :x1="0" :x2="W" :y1="yOf(capMs)" :y2="yOf(capMs)" class="cap" />
      <text :x="W - 4" :y="yOf(capMs) - 4" text-anchor="end" class="lbl">{{ mode === 'chunk' ? `预算上限 20 + 0.25×${budget} = ${capMs} ms` : `无上限: 整段 prefill ${capMs} ms` }}</text>
      <!-- 整排柱子只有一个 Tab 停靠点, 左右方向键换步 -->
      <g
        class="bars" tabindex="0" role="slider" aria-label="当前步" aria-valuemin="0" :aria-valuemax="cur.steps.length - 1"
        :aria-valuenow="stepper.step.value" :aria-valuetext="`第 ${stepper.step.value} 步 ${now.ms} ms`"
        @keydown.left.prevent="stepper.prev()" @keydown.right.prevent="stepper.next()"
      >
        <g
          v-for="(s, i) in cur.steps" :key="i" class="bar"
          :class="{ dim: i > stepper.step.value, now: i === stepper.step.value }" @click="stepper.step.value = i"
        >
          <rect :x="i * bw" y="0" :width="bw" height="180" class="bg" />
          <rect :x="i * bw + gap" :y="yOf(20)" :width="bw - 2 * gap" :height="180 - yOf(20)" class="fixed" />
          <rect :x="i * bw + gap" :y="yOf(20 + 0.25 * s.dec)" :width="bw - 2 * gap" :height="yOf(20) - yOf(20 + 0.25 * s.dec)" class="dec" />
          <rect :x="i * bw + gap" :y="yOf(s.ms)" :width="bw - 2 * gap" :height="yOf(20 + 0.25 * s.dec) - yOf(s.ms)" class="pre" />
        </g>
      </g>
      <!-- 时间轴: 横坐标是真实时间 (ms) -->
      <line x1="0" :x2="W" y1="212" y2="212" class="axis" />
      <line :x1="xT(cur.maxGap.from)" :x2="xT(cur.maxGap.to)" y1="212" y2="212" class="maxgap" />
      <text :x="(xT(cur.maxGap.from) + xT(cur.maxGap.to)) / 2" y="229" text-anchor="middle" class="lbl bad">最大 TBT {{ cur.maxTbt.toFixed(0) }} ms</text>
      <circle v-for="(t, i) in cur.emits" :key="i" :cx="xT(t)" cy="212" r="3" class="tok" />
      <line :x1="xT(cur.arriveT)" :x2="xT(cur.firstT)" y1="244" y2="244" class="ttft" />
      <text :x="xT(cur.arriveT)" y="260" class="lbl">新请求 TTFT {{ cur.ttft.toFixed(0) }} ms</text>
      <text x="0" y="200" class="lbl">● decode 用户收到 token 的时刻 (ms)</text>
    </svg>
    <p class="legend">
      <span class="sw fixed" />固定开销 20 ms <span class="sw dec" />decode token <span class="sw pre" />prefill token · 点柱子看这一步
    </p>

    <template #stats>
      <div class="kv head"><span></span><span class="mono">整段 → 分块</span></div>
      <div class="kv"><span>decode 用户的最大 TBT (最长停顿)</span><b :class="cmp(sims.whole.maxTbt, sims.chunk.maxTbt)">{{ sims.whole.maxTbt.toFixed(0) }} → {{ sims.chunk.maxTbt.toFixed(0) }} ms</b></div>
      <div class="kv"><span>新请求的 TTFT (首 token 延迟)</span><b :class="cmp(sims.whole.ttft, sims.chunk.ttft)">{{ sims.whole.ttft.toFixed(0) }} → {{ sims.chunk.ttft.toFixed(0) }} ms</b></div>
      <div class="kv"><span>prefill 切成几块</span><b>1 → {{ sims.chunk.nChunks }}</b></div>
      <div class="kv"><span>第 {{ stepper.step.value }} 步耗时</span><b>{{ now.ms.toFixed(1) }} ms</b></div>
      <div class="lab-note">
        <p>这一步算了 {{ now.dec }} 个 decode token 和 {{ now.pre }} 个 prefill token, 耗时 20 + 0.25 × {{ now.dec + now.pre }} = {{ now.ms.toFixed(2) }} ms。</p>
        <p>分块 prefill 在数学上与整段一次计算完全等价: 因果掩码下每个位置的 token 只关注自身及前文, 前序位置的 K/V 完全不依赖后续尚未送入的 token。</p>
        <p>因此把长输入拆成多步递推前向, 得到的 K/V 与末尾 logits 和单步整段前向一致 (m06 demo 实测最大差异为 0 或 1e-6 浮点舍入量级)。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import StepPlayer from '@/components/lab/StepPlayer.vue'
import { useStepper } from '@/composables/useStepper.js'

const W = 720, WARM = 3, TAIL = 4
const stepMs = (n) => 20 + 0.25 * n // 与 m06 CostModel 相同: decode 访存受限 ≈ 固定开销, prefill 计算受限 ∝ token 数

const mode = ref('chunk')
const budget = ref(128)
const P = ref(1024)
const D = ref(4)

const simulate = (chunked) => {
  const steps = []
  const push = (dec, pre) => steps.push({ dec, pre, ms: stepMs(dec + pre) })
  for (let i = 0; i < WARM; i++) push(D.value, 0)
  let left = P.value
  if (!chunked) { push(0, left); left = 0 } // prefill 优先: 这一步只跑整段 prefill, 所有 decode 停一步
  // ★ 分块: 每步先给每个 decode 用户 1 个 token, 剩下的预算 B − D 才切给 prefill
  while (left > 0) { const c = Math.min(budget.value - D.value, left); push(D.value, c); left -= c }
  const lastPrefill = steps.length - 1
  for (let i = 0; i < TAIL; i++) push(D.value + 1, 0) // 新请求也进入 decode
  let t = 0
  const ends = steps.map((s) => (t += s.ms))
  const emits = ends.filter((_, i) => steps[i].dec > 0) // decode 用户在每个含 decode 的步末收到 1 个 token
  const gaps = emits.slice(1).map((e, i) => ({ from: emits[i], to: e, d: e - emits[i] }))
  const maxGap = gaps.reduce((a, b) => (b.d > a.d ? b : a))
  const arriveT = ends[WARM - 1]
  return { steps, ends, emits, maxGap, maxTbt: maxGap.d, arriveT, firstT: ends[lastPrefill], ttft: ends[lastPrefill] - arriveT,
    total: t, nChunks: lastPrefill - WARM + 1 }
}
const sims = computed(() => ({ whole: simulate(false), chunk: simulate(true) }))
// 颜色跟数值走: 分块比整段低 10% 以上才绿, 高 10% 以上才红, 差不多就不上色
const cmp = (whole, chunk) => (chunk < whole * 0.9 ? 'good' : chunk > whole * 1.1 ? 'bad' : '')
const cur = computed(() => sims.value[mode.value === 'chunk' ? 'chunk' : 'whole'])
const capMs = computed(() => (mode.value === 'chunk' ? stepMs(budget.value) : stepMs(P.value)))

const bw = computed(() => W / cur.value.steps.length)
const gap = computed(() => Math.min(2, bw.value * 0.15))
const yMax = computed(() => Math.max(capMs.value, 60) * 1.15)
const yOf = (ms) => 180 - (ms / yMax.value) * 170
const xT = (t) => (t / cur.value.total) * W

const stepper = useStepper(() => cur.value.steps.length, { interval: 250 })
const now = computed(() => cur.value.steps[stepper.step.value] || cur.value.steps[0])
watch(cur, (c) => { stepper.pause(); stepper.step.value = c.steps.length - 1 }, { immediate: true })
</script>

<style scoped>
.tl { min-width: 560px; } /* 窄屏: 图保持可读, 由 .lab-viz 横向滚动 */
.bars { outline: none; }
.bar { cursor: pointer; }
.bar.dim { opacity: 0.3; }
.bg { fill: transparent; }
.bar.now .bg { fill: var(--accent-soft); }
.bars:focus-visible .bar.now .bg { stroke: var(--accent); }
.fixed { fill: var(--border-strong); background: var(--border-strong); }
.dec { fill: var(--left); background: var(--left); }
.pre { fill: var(--warn); background: var(--warn); }
.cap { stroke: var(--danger); stroke-dasharray: 4 3; }
.axis { stroke: var(--border-strong); }
.maxgap { stroke: var(--danger); stroke-width: 4; }
.ttft { stroke: var(--warn); stroke-width: 3; }
.tok { fill: var(--left); }
.lbl { font-size: 12px; fill: var(--text-muted); }
.lbl.bad { fill: var(--danger); }
.legend { font-size: 11px; color: var(--text-dim); margin-top: 6px; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 4px 0 10px; }
.kv.head { border: 0; padding: 0; font-size: 11px; color: var(--text-dim); }
</style>
