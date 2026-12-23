<!--
  Flash-Decoding 实验台 (对应 llm_infer/m26_flash_decoding/flash_decoding.py:decode_latency_us)。
  一件事: decode 只有 1 个 query, 并行单位只剩 B×H; 沿 KV 长度切 S 段, 把闲着的 SM 用上。
  延迟用与 Python 完全相同的代价模型在前端现算 (A100 参数), 不是实测。
-->
<template>
  <LabFrame
    title="Flash-Decoding — decode 的 Q 只有 1 行切不动, 就把 KV 切成段并行"
    sub="- 模拟什么: 在 A100 (108 个物理 SM, H = 32 个头) 上可视化单步 decode 时把长度为 T 的历史 KV 切成 S 段并行的 split-K 策略, 观察并行线程块数 $B \times H \times S$ 如何填满原本闲置的 SM。
      这里的单层算子延迟按 m26 的解析代价模型实时估算, 并非真卡实测。
    - 图上是什么: 上方为 108 个物理 SM 的负载阵列, 下方为单层延迟随切分段数 S 的变化曲线:
      - 上方 108 格 SM 阵列: 空白格代表闲置的 SM; 着色越深代表该 SM 需要串行排队执行的波次 (wave) 越多 (单波最多并行驻留 108 个 block)。
      - 下方延迟折线图: 各节点标出对应切分段数 S 的单层估算延迟 (μs); 绿色实心圆点标出延迟最低的最优切分段数, 粗描边圆点为当前选中的 S。
    - 可以做什么: 切换并发批大小与上下文长度:
      - 点击 B = 1 / 4 / 16 / 64 预设按钮切换并发解码批大小。
      - 拖动「切分段数 S」(或直接点击折线节点) 与「上下文长度 T」滑杆, 观察 SM 占用率与波次变化。
    - 应该看到: 单请求长上下文 ($B = 1$, T = 32k) 下把 S 从 1 增至 64, 108 个 SM 从七成空白变为满载, 估算延迟从 909.0 μs 降至 275.5 μs (提速 3.30×)。
      切到大批次 ($B = 64$) 后不切分也已占满全部 SM, 继续增大 S 只会多出归约核开销, 延迟反而微升。"
    module="llm_infer/m26"
    run="python -m llm_infer.m26_flash_decoding.demo"
    :challenge="{
      ask: '当 $B = 1$、上下文长度 T = 32k 时, 把切分段数 S 从 2 增加到 4 能带来多少延迟缩减?',
      answer: '结论: 延迟完全没有缩减, $S = 2$ 与 $S = 4$ 的单层估算耗时同为 459.0 μs。\n原因在于 GPU 硬件波次 (wave) 的离散阶跃:\n- $S = 2$: 共派出 $1 \\times 32 \\times 2 = 64$ 个 block, 少于 108 个 SM, 1 个波次即可跑完, 每个 block 读取 T/2 长度的 KV。\n- $S = 4$: 并行块翻倍到 128 个, 超过 108 个 SM 的单波上限, 被迫分成 2 个波次串行执行; 虽然每块读取量减半为 T/4, 但跑两波的总耗时与单波读 T/2 完全抵消。\n因此切分段数应让总块数 $B \\cdot H \\cdot S$ 接近 108 的整数倍, 避免最后一波大半空置。取 $S = 64$ 时共 2048 个块分 19 波跑完, SM 利用率接近 100%, 加速比达 3.30× (接近理论上限 $108 / 32 = 3.38$×); 而当 $B = 64$ 时不切分已有 2048 个块, 最优加速比仅为 1.00×。\n边界: 代价模型假设单个 SM 最多只分到总显存带宽的 1/108; 真实 GPU 上少量活跃 SM 也能占用更高比例的 HBM 带宽, 真卡加速比通常会低于该理论上界。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="b in BS" :key="b" type="button" :class="{ active: B === b }" :aria-pressed="B === b" @click="B = b">B = {{ b }}</button>
      </div>
      <LabSlider v-model="si" label="切分段数 S" :min="0" :max="7" :format="(i) => 2 ** i" />
      <LabSlider v-model="ti" label="上下文长度 T" :min="0" :max="3" :format="(i) => TS[i].toLocaleString()" />
    </template>

    <div class="sms" role="img" :aria-label="`108 个 SM, ${cur.waves} 波`">
      <span v-for="i in N_SM" :key="i" class="sm" :style="{ background: smFill(i - 1) }" :title="`SM ${i - 1}: ${smWaves(i - 1)} 波`" />
    </div>

    <svg viewBox="0 0 560 190" role="group" :aria-label="`延迟随 S 的曲线, 当前 S=${cur.S}: ${cur.t.toFixed(1)} μs`">
      <line x1="40" x2="550" y1="160" y2="160" class="axis" />
      <polyline :points="rows.map((r, i) => `${sx(i)},${ly(r.t)}`).join(' ')" class="line" />
      <g v-for="(r, i) in rows" :key="i" class="pt" tabindex="0" role="button" :aria-label="`S=${r.S}: ${r.t.toFixed(1)} μs`" :aria-pressed="i === si" @click="si = i" @keydown.enter="si = i">
        <circle :cx="sx(i)" :cy="ly(r.t)" r="10" class="hit" />
        <circle :cx="sx(i)" :cy="ly(r.t)" :r="i === si ? 5 : 3.5" :class="{ cur: i === si, best: i === bestI }" />
        <text :x="sx(i)" :y="ly(r.t) - 9" class="tick">{{ r.t.toFixed(0) }}</text>
        <text :x="sx(i)" y="174" class="tick">S={{ r.S }}</text>
      </g>
      <text x="4" y="12" class="cap">一层 decode attention 的估算延迟 (μs), 绿色圆点 = 最优 S</text>
    </svg>

    <template #stats>
      <div class="kv"><span>并行单位 B·H·S (block 数) / 要跑几波</span><b>{{ cur.units }} / {{ cur.waves }}</b></div>
      <div class="kv"><span>SM 利用率 (108 个 SM 平均用满几成)</span><b :class="cur.util < 0.5 ? 'bad' : cur.util > 0.9 ? 'good' : ''">{{ (cur.util * 100).toFixed(0) }}%</b></div>
      <div class="kv"><span>当前 S 的估算延迟</span><b>{{ cur.t.toFixed(1) }} μs</b></div>
      <div class="kv"><span>相对 S=1 的加速 (括号里是最优 S={{ rows[bestI].S }} 的)</span><b :class="speed > 1.5 ? 'good' : ''">{{ speed.toFixed(2) }}× ({{ (rows[0].t / rows[bestI].t).toFixed(2) }}×)</b></div>
      <div class="lab-note">
        <p>加速上限 <Tex text="$N_{\text{SM}} / (B \cdot H)$" /> = {{ B * H < N_SM ? `${(N_SM / (B * H)).toFixed(2)}×` : '— (不切 SM 就已经满了)' }}: 最多把闲着的 SM 全用上。</p>
        <p><Tex text="★ 解析代价模型: 主注意力阶段耗时为 $t = 3 + \text{waves} \cdot (T/S) \cdot 512\,\text{B} / (2000\,\text{GB/s} / 108)$; 当切分段数 $S \gt 1$ 时额外叠加归约内核耗时 $3 + \text{units} \cdot 129 \cdot 4\,\text{B} / 2000\,\text{GB/s}$。" /></p>
        <p>其中:</p>
        <ul class="pts">
          <li>每个 kernel 3 μs 固定开销。</li>
          <li>每 token 每 head 的 KV 是 512 B (fp16, head_dim 128)。</li>
          <li>显存带宽 2000 GB/s 平分给 108 个 SM。</li>
          <li>每波每个 block 要读 T/S 个 token 的 KV。</li>
        </ul>
        <p>前端估算公式与脚本中的 decode_latency_us 函数完全一致, 可直接对照 demo 的 [2] 与 [3] 段输出: 当 $B = 1$、上下文长度 T 为 32k 时, $S = 1$ 耗时为 909.0 μs, $S = 64$ 降至 275.5 μs (加速比为 3.30×)。</p>
        <p>分段结果按 <Tex text="$\exp(\mathrm{lse}_s - \mathrm{lse})$" /> 加权合并 (每段按它占的 softmax 质量加权), 与普通 attention 数学相等 (13 组配置最坏误差 2.06e-07)。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import Tex from '@/components/Tex.vue'
import { argmax, range } from '@/utils/labmath.js'

// 与 flash_decoding.py 的常量一致: A100, 108 SM, 2000 GB/s, 每 token 每 head 512 B, 每个 kernel 3 μs
const N_SM = 108, HBM = 2000, KV_B = 512, LAUNCH = 3, H = 32
const BS = [1, 4, 16, 64], TS = [512, 4096, 32768, 131072]

const B = ref(1), si = ref(0), ti = ref(2)

// ★ decode_latency_us 的逐行翻译
const latency = (b, T, S) => {
  const units = b * H * S, waves = Math.ceil(units / N_SM)
  let t = LAUNCH + waves * (T / S) * KV_B / (HBM * 1e3 / N_SM)
  if (S > 1) t += LAUNCH + units * (128 + 1) * 4 / (HBM * 1e3)
  return { S, units, waves, t, util: units / (waves * N_SM) }
}
const rows = computed(() => range(8).map((i) => latency(B.value, TS[ti.value], 2 ** i)))
const cur = computed(() => rows.value[si.value])
const bestI = computed(() => argmax(rows.value.map((r) => -r.t)))
const speed = computed(() => rows.value[0].t / cur.value.t)

// 每个 SM 分到几波: units 按轮转分给 108 个 SM
const smWaves = (i) => Math.floor(cur.value.units / N_SM) + (i < cur.value.units % N_SM ? 1 : 0)
const smFill = (i) => {
  const w = smWaves(i)
  return w === 0 ? 'transparent' : `color-mix(in srgb, var(--accent) ${Math.round(30 + 70 * w / cur.value.waves)}%, transparent)`
}

const sx = (i) => 60 + i * 68
const maxT = computed(() => Math.max(...rows.value.map((r) => r.t)) * 1.1)   // B 大时 S 越大越慢, 最高点不在 S=1
const ly = (t) => 160 - (t / maxT.value) * 130
</script>

<style scoped>
svg { min-width: 540px; }
.sms { display: grid; grid-template-columns: repeat(27, 1fr); gap: 2px; max-width: 540px; margin-bottom: 10px; }
.sm { aspect-ratio: 1; border: 1px solid var(--border); border-radius: 2px; }
.cap { font-size: 10px; fill: var(--text-muted); }
.axis { stroke: var(--border-strong); }
.tick { font-size: 9px; fill: var(--text-dim); text-anchor: middle; }
.line { fill: none; stroke: var(--accent); stroke-width: 2; }
.pt { cursor: pointer; }
.pt circle:not(.hit) { fill: var(--bg-elev); stroke: var(--accent); stroke-width: 1.5; }
.pt circle.best { fill: var(--left); stroke: var(--left); }
.pt circle.cur { stroke: var(--text); stroke-width: 2.5; }
.hit { fill: transparent; stroke: none; }
</style>
