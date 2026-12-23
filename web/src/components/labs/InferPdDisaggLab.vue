<!-- P/D 分离实验台 (llm_infer/m15): 同卡混跑的 ITL 尖刺 vs 分离后要付的 KV 传输。全部时间来自代价模型。 -->
<template>
  <LabFrame
    title="P/D 分离 — 把 prefill 搬到另一台机器, 用一次 KV 传输换掉 decode 卡顿"
    sub="- 模拟什么: 对比「同卡混跑」与「P/D 分离」在一条长 prompt 插入时的时间线, 核算消除 decode 停顿需要付出多少跨网 KV 传输时间。
      本实验台耗时均由代价模型算出 (decode 每步固定 25 ms, prefill 吞吐率 8000 tok/s), 并非真机实测。
    - 图上是什么: 五条对齐的时间轴 (竖直虚线为长 prompt 到达时刻), 第一条为同卡基线, 下方四条为分离部署:
      - 同卡 GPU: 绿色小格为正常 decode 步 (25 ms), 中间黄色段为长 prompt 的 prefill, 期间所有在途 decode 被迫中断。
      - 分离 · D 节点与 P 节点: D 节点的绿色 decode 步全程均匀推进不受干扰; P 节点专职执行黄色 prefill 段并产出第 1 个输出 token。
      - 分离 · 链路与新请求 @ D: 红色段为整段 prompt 的 KV cache 跨网传输耗时; 传输完成后新请求才在 D 节点开始蓝色 decode 段。
    - 可以做什么: 调节模型 KV 体积与网络速率:
      - 点击顶部模型预设切换单 token KV 大小 (LLaMA-3-8B GQA 为 128 KiB, LLaMA-2-7B MHA 为 512 KiB)。
      - 拖动「prompt 长度」、「链路带宽」(或点 10 GbE ~ NVLink 预设) 与「链路固定延迟」滑杆。
      - 点击「把 Gbps 当成 GB/s」复现漏除以 8 导致传输时间被低估 8 倍的常见换算错误; 悬停或点击任意色段查看具体毫秒数。
    - 应该看到: 同卡混跑的最大步间间隔 (ITL) 等于整段 prefill 加一步 decode, 随 prompt 拉长线性恶化; 分离部署下 D 节点的最大 ITL 恒为 25 ms。
      右侧「新请求的第 2 个 token 推迟」短于同卡 prefill 阻塞时间时显示为绿色, 更长时显示为红色; 「盈亏带宽」给出传输耗时恰好等于该次 prefill 耗时的临界网速。"
    module="llm_infer/m15"
    run="python -m llm_infer.m15_pd_disaggregation.demo"
    :challenge="{
      ask: '将「链路固定延迟」设为 0, 把「prompt 长度」从 1K 一路拖到 16K, 「盈亏带宽」会怎么变化?\n为什么?',
      answer: '结论: 盈亏带宽完全不变, 在 LLaMA-3-8B 预设下恒为约 8.4 Gbps。\n零固定延迟下, 待传 KV 体积与 prefill 计算耗时都与 prompt 长度成严格正比:\n- 待传 KV 字节数 = token 数 × 单 token KV 体积 (128 KiB)。\n- prefill 计算耗时 = token 数 ÷ 吞吐率 (8000 tok/s)。\n令「KV 字节数 ÷ 链路带宽 = prefill 耗时」, 等式两边的 token 数直接约掉, 得到盈亏带宽只取决于单 token KV 体积与 prefill 吞吐率的乘积:\n$128\\text{ KiB} \\times 8000\\text{ tok/s} \\approx 1.05\\text{ GB/s}$, 乘 8 换算成比特率即约 8.4 Gbps (切到 512 KiB/token 的 LLaMA-2-7B 则翻 4 倍至约 33.6 Gbps, 仍远低于数据中心常见的 100 GbE / 400G IB)。\n工程核算要注意两处细节:\n- 比特与字节换算: 网卡带宽按 Gbps (bit/s) 标称, KV 按字节算, 漏除以 8 会把传输时间低估 8 倍。\n- 推迟的是第 2 个 token: 第 1 个输出 token 在 P 节点算完 prefill 时就已经产出, 跨网搬运 KV 只推迟该请求在 D 节点生成的第 2 个 token。\n当链路固定延迟大于 0 时, prompt 越短固定延迟占比越高, 盈亏带宽会随 prompt 变短而升高。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="(m, i) in MODELS" :key="m.name" type="button" :class="{ active: model === i }" @click="model = i">{{ m.name }} · {{ m.kib }} KiB/token</button>
      </div>
      <LabSlider v-model="kTok" label="prompt 长度" :min="1" :max="16" unit="K tok" />
      <LabSlider v-model="bwIdx" label="链路带宽" :min="0" :max="LINKS.length - 1" :format="() => `${gbps} Gbps`" />
      <div class="row">
        <span class="unit mono">= {{ gbps }} × 10⁹ ÷ 8 = <b>{{ (gbps / 8).toFixed(2) }} GB/s</b></span>
        <button v-for="p in PRESETS" :key="p.name" type="button" :class="{ active: gbps === p.gbps }" @click="bwIdx = LINKS.indexOf(p.gbps)">{{ p.name }}</button>
      </div>
      <LabSlider v-model="latency" label="链路固定延迟" :min="0" :max="20" unit=" ms" />
      <div class="row">
        <button type="button" :class="{ active: wrongUnit }" :aria-pressed="wrongUnit" @click="wrongUnit = !wrongUnit">把 Gbps 当成 GB/s (常见错误)</button>
      </div>
    </template>

    <svg class="tl" :viewBox="`0 0 ${W} 190`" role="group" aria-label="同卡与分离两种部署的时间线">
      <g v-for="(lane, li) in lanes" :key="lane.name">
        <text x="0" :y="lane.y + 15" class="lbl">{{ lane.name }}</text>
        <!-- decode 格子成百上千, 不进 Tab 序列; prefill 和传输这几段可以聚焦 -->
        <rect
          v-for="(s, i) in lane.segs" :key="i" :x="X0 + s.t0 * sx" :y="lane.y" :width="Math.max(1, (s.t1 - s.t0) * sx - 1)" height="22" rx="2"
          :class="['seg', s.kind, { hov: shown === `${li}-${i}` }]"
          :tabindex="s.steps ? undefined : 0" :role="s.steps ? undefined : 'button'" :aria-label="`${s.label} ${(s.t1 - s.t0).toFixed(1)} ms`"
          @mouseenter="hov = `${li}-${i}`" @mouseleave="hov = ''" @focus="hov = `${li}-${i}`" @blur="hov = ''"
          @click="pin = pin === `${li}-${i}` ? '' : `${li}-${i}`" @keydown.enter="pin = pin === `${li}-${i}` ? '' : `${li}-${i}`"
        />
      </g>
      <line :x1="X0 + arrive * sx" :x2="X0 + arrive * sx" y1="0" y2="168" class="arr" />
      <text :x="X0 + arrive * sx + 4" y="182" class="lbl">长 prompt 到达</text>
    </svg>
    <p class="lab-note hovline">{{ hovText }}</p>
    <p class="legend"><span class="sw dec" />已有用户的 decode 步 (每步 25 ms) <span class="sw pre" />长 prompt 的 prefill <span class="sw xfer" />KV 传输 <span class="sw neo" />新请求在 D 节点的 decode</p>

    <template #stats>
      <div class="kv"><span>最大 ITL (相邻两个输出 token 的最长间隔): 同卡 → 分离</span><b :class="STEP < coloItl ? 'good' : ''">{{ fmtMs(coloItl) }} → {{ fmtMs(STEP) }}</b></div>
      <div class="kv"><span>传 {{ kvGB.toFixed(2) }} GB 的 KV 要多久, 新请求的第 2 个 token 推迟</span><b :class="xfer < prefillMs ? 'good' : 'bad'">+{{ fmtMs(xfer) }}</b></div>
      <div v-if="wrongUnit" class="kv"><span>错算的传输时间 (忘了 ÷8)</span><b :class="xferWrong < xfer ? 'bad' : ''">{{ fmtMs(xferWrong) }}</b></div>
      <div class="kv"><span>盈亏带宽 (传输时间恰好等于那次 prefill 卡顿)</span><b>{{ isFinite(breakEven) ? breakEven.toFixed(1) + ' Gbps' : '∞' }}</b></div>
      <div class="lab-note">
        <p>同卡的最大 ITL = 整段 prefill ({{ fmtMs(prefillMs) }}) + 一步 decode (25 ms)。上一个 token 出来后:</p>
        <ol class="pts">
          <li>要等 prefill 算完。</li>
          <li>再算一步 decode。</li>
          <li>下一个 token 才出来。</li>
        </ol>
        <p>采用 P/D 分离后, D 节点的自回归迭代不受新请求 prefill 干扰, 最大 ITL 恒等于单步 decode 耗时。</p>
        <p>盈亏带宽: 传输耗时恰好等于它换掉的那次 prefill 卡顿 ({{ fmtMs(prefillMs) }}) 时的网速。当前链路是它的 {{ (gbps / breakEven).toFixed(1) }}×, 大于 1 就说明搬 KV 比让大家等 prefill 划算。</p>
        <p>两种部署架构下的 TTFT (首 token 延迟) 相同: 首 token 在 P 节点完成 prefill 时即已生成, 跨网传输 KV 仅推迟第 2 个输出 token。</p>
        <p v-if="wrongUnit">忘了 ÷8 会把传输时间低估 8 倍: 错算 {{ fmtMs(xferWrong) }} vs 真实 {{ fmtMs(xfer) }}。网卡和 InfiniBand 都按 bit 标速, KV 按 byte 算。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { range } from '@/utils/labmath.js'

const W = 720, X0 = 104, STEP = 25, PREFILL_TPS = 8000, WARM = 3, USERS_AFTER = 5
const MODELS = [{ name: 'LLaMA-3-8B (GQA)', kib: 128 }, { name: 'LLaMA-2-7B (MHA)', kib: 512 }]
const LINKS = [10, 25, 50, 100, 200, 400, 800, 3600]
const PRESETS = [{ name: '10 GbE', gbps: 10 }, { name: '100 GbE', gbps: 100 }, { name: '400G IB', gbps: 400 }, { name: 'NVLink ≈3600', gbps: 3600 }]
const fmtMs = (ms) => (ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : ms.toFixed(ms < 10 ? 1 : 0) + ' ms')

const model = ref(0)
const kTok = ref(4)
const bwIdx = ref(3)
const latency = ref(1)
const wrongUnit = ref(false)
const hov = ref(''), pin = ref('')
const shown = computed(() => hov.value || pin.value)   // 悬停优先; 点一下固定, 触屏和键盘也能看

const gbps = computed(() => LINKS[bwIdx.value])
const kvBytes = computed(() => kTok.value * 1024 * MODELS[model.value].kib * 1024)
const kvGB = computed(() => kvBytes.value / 1e9)
const prefillMs = computed(() => (kTok.value * 1024 / PREFILL_TPS) * 1e3)
// ★ 单位: 带宽标的是 bit/s, KV 是 byte → bytes/s = Gbps · 1e9 / 8 (与 m15 KVLink.transfer_ms 相同)
const xfer = computed(() => latency.value + (kvBytes.value / (gbps.value * 1e9 / 8)) * 1e3)
const xferWrong = computed(() => latency.value + (kvBytes.value / (gbps.value * 1e9)) * 1e3)
const coloItl = computed(() => prefillMs.value + STEP) // 上一个 token → (整段 prefill) → 下一个 decode 步结束
const breakEven = computed(() => (prefillMs.value > latency.value ? (kvBytes.value * 8) / ((prefillMs.value - latency.value) / 1e3) / 1e9 : Infinity))

const arrive = WARM * STEP
const pEnd = computed(() => arrive + prefillMs.value)
const xEnd = computed(() => pEnd.value + xfer.value)
const nD = computed(() => Math.ceil((xEnd.value + USERS_AFTER * STEP) / STEP))   // D 节点那一行最长, 它定横轴
const sx = computed(() => (W - X0) / (nD.value * STEP))
const lanes = computed(() => {
  const name = (kind) => (kind === 'neo' ? '新请求 decode 步' : 'decode 步')
  // 一格不到 3px 就看不清也点不中: 合并成一条色带
  const dec = (t0, n, kind = 'dec') => (STEP * sx.value < 3
    ? [{ t0, t1: t0 + n * STEP, kind, steps: n, label: `${n} 个 ${name(kind)}, 每步 ${STEP} ms, 合计` }]
    : range(n).map((i) => ({ t0: t0 + i * STEP, t1: t0 + (i + 1) * STEP, kind, steps: 1, label: name(kind) })))
  return [
    { name: '同卡 GPU', y: 6, segs: [...dec(0, WARM), { t0: arrive, t1: pEnd.value, kind: 'pre', label: 'prefill (所有 decode 停住)' }, ...dec(pEnd.value, USERS_AFTER)] },
    { name: '分离 · D 节点', y: 50, segs: dec(0, nD.value) },
    { name: '分离 · P 节点', y: 80, segs: [{ t0: arrive, t1: pEnd.value, kind: 'pre', label: 'prefill → 首 token' }] },
    { name: '分离 · 链路', y: 110, segs: [{ t0: pEnd.value, t1: xEnd.value, kind: 'xfer', label: `KV 传输 ${kvGB.value.toFixed(2)} GB` }] },
    { name: '新请求 @ D', y: 140, segs: dec(xEnd.value, 3, 'neo') },
  ]
})
// 悬停文字从当前 lanes 现算: 拖滑杆后不会留下过期的数字
const hovText = computed(() => {
  const [li, i] = shown.value.split('-').map(Number), lane = lanes.value[li], s = lane?.segs[i]
  return s ? `${lane.name} · ${s.label}: ${(s.t1 - s.t0).toFixed(1)} ms` : '悬停或点时间线上的任一段, 这里显示它是什么、用了多少毫秒。'
})
</script>

<style scoped>
.tl { min-width: 560px; } /* 窄屏: 图保持可读, 由 .lab-viz 横向滚动 */
.seg { stroke: var(--bg-card); outline: none; }
.seg.hov, .seg:focus-visible { stroke: var(--text); stroke-width: 1.5; }
.dec { fill: color-mix(in srgb, var(--left) 60%, transparent); background: var(--left); }
.pre { fill: var(--warn); background: var(--warn); }
.xfer { fill: var(--danger); background: var(--danger); }
.neo { fill: var(--accent); background: var(--accent); }
.arr { stroke: var(--text-dim); stroke-dasharray: 3 3; }
.lbl { font-size: 12px; fill: var(--text-muted); }
.unit { font-size: 12px; color: var(--text-muted); }
.unit b { color: var(--accent); }
.hovline { margin-top: 8px; min-height: 1.7em; }
.legend { font-size: 11px; color: var(--text-dim); margin-top: 6px; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 4px 0 10px; }
</style>
