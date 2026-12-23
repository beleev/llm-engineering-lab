<!--
  batch 等价实验台 (对应 llm_train/m01_gradient_accumulation + m02_data_parallel)。
  只讲一件事: 梯度累积和 DDP 算出来的是同一个梯度, 区别只在拿时间换显存还是拿卡换时间。
  唯一能打破等价的是"各卡样本数不等" —— 那一个开关比其余控件加起来都重要。
-->
<template>
  <LabFrame
    title="一个 batch 的三种切法 — 梯度累积与 DDP 算出的梯度相同, 付出的代价不同"
    sub="- 模拟什么: 把 24 个样本的全局 batch 按不同卡数 $P$ 与 micro-batch 数 $K$ 拆分, 逐步对比本地累积与跨卡 all-reduce 同步后的平均梯度。
  这里用一个固定随机标量代表单个样本的梯度, 通信字节数按 1.3B 参数的 fp32 梯度折算。
- 图上是什么: 每一行代表一张计算卡 ($P=1$ 时只显示「单卡」):
  - 样本小格: 格内数字表示所属的 micro-batch 序号; 亮色表示已算完, 带描边表示正在计算, 暗色表示尚未开始。
  - 右侧数字与底部横条: 每行最右侧是该卡的梯度累加缓冲区; 多卡模式下底部横条在 all-reduce 完成后显示为绿色, 给出同步后的全局平均梯度。
- 可以做什么: 动手试三件事:
  - 点击上方四个预设按钮, 或拖动「卡数 P」与「每卡 micro-batch 数 K」改变切分组合, 按「▶ 播放」逐步观察累加与同步。
  - 悬停或点击任意样本小格 (也可用左右方向键切换), 查看该样本落在哪张卡、第几个 micro-batch 以及它的单样本梯度。
  - 多卡模式下点击「各卡样本数不等」, 观察卡 0 样本偏多、其余卡偏少时同步结果会发生什么变化。
- 应该看到: 各卡等分样本时, 无论怎么切分, 同步后梯度与单卡整批基线的差值 $|\Delta|$ 都只有 $10^{-17}$ 量级的浮点舍入误差:
  - 增大卡数 $P$: 「激活峰值」与「步时间」同时除以 $P$, 代价是单卡每步通信量从 0 涨到 $2(P-1)/P$ 份梯度体积。
  - 增大 $K$: 只有「激活峰值」除以 $K$, 「步时间」与通信量都不变。
  - 开启「各卡样本数不等」: all-reduce 对各卡局部均值做简单平均不再等于全局均值, $|\Delta|$ 跳到 $10^{-1}$ 量级并显示叉号。"
    module="llm_train/m01+m02"
    run="python -m llm_train.m02_data_parallel.demo"
    :challenge="{
      ask: '依次做三步操作, 每一步动手前先预测右侧四项读数的变化:\n1. 把卡数 P 从 1 拖到 8, 哪些读数会变?\n2. 再把每卡 micro-batch 数 K 从 1 拖到 4, 哪些读数会变?\n3. 最后切到「各卡样本数不等」, 哪一项会立刻报错失准?',
      answer: '结论: 增大卡数 $P$ 同时降低激活峰值与步时间但增加跨卡通信; 增大 $K$ 只降激活峰值不降步时间; 各卡样本数不等会破坏梯度等价性。\n逐项机制:\n- 卡数 $P$ 从 1 到 8: 每张卡只处理 $24 / 8 = 3$ 个样本, 「激活峰值」和「步时间」都从 24 降到 3。\n  代价是单卡通信量从 0 B 升到 $2(P-1)/P = 1.75$ 份梯度 (1.3B 参数 × 4 B × 1.75 ≈ 8.5 GiB), 与基线的差值 $|\\Delta|$ 仍保持在 $10^{-17}$ 量级。\n- micro-batch 数 $K$ 从 1 到 4: 每张卡把本地样本分 4 轮串行算完, 单次「激活峰值」降为 1/4, 但串行总样本数不变、最后也只同步一次, 因此「步时间」和通信量都不变。\n- 开启「各卡样本数不等」: 8 张卡下卡 0 分到 10 个样本、其余 7 张卡各分到 2 个样本。\n  all-reduce(mean) 把 8 个局部均值直接相加除以 8, 导致卡 0 每个样本权重只有 $1/80$、其余卡样本权重变成 $1/16$, 不再等于全局等权的 $1/24$, $|\\Delta|$ 立刻跳到 $10^{-1}$ 量级。\n工程解法: 用 DistributedSampler 补齐或丢弃尾部样本保证各卡等分; 若各卡有效样本数确实不同 (如动态 packing 后有效 token 数不同), 需在同步前给各卡 loss 乘上重加权系数 $n_r \\cdot P / N$。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: mode === 'single' }" @click="preset(0, 1)">单卡整 batch</button>
        <button type="button" :class="{ active: mode === 'accum' }" @click="preset(0, 4)">梯度累积</button>
        <button type="button" :class="{ active: mode === 'ddp' }" @click="preset(3, 1)">DDP</button>
        <button type="button" :class="{ active: mode === 'both' }" @click="preset(3, 2)">累积 + DDP</button>
        <span class="sep" />
        <button type="button" :class="{ active: !uneven }" :disabled="P === 1" @click="uneven = false">各卡等分</button>
        <button type="button" class="warnbtn" :class="{ active: uneven }" :disabled="P === 1" @click="uneven = true">各卡样本数不等</button>
      </div>
      <LabSlider v-model="pIdx" label="卡数 P" :min="0" :max="5" :format="(i) => PS[i]" />
      <LabSlider v-model="k" label="每卡 micro-batch 数 K" :min="1" :max="kMax" />
      <StepPlayer :stepper="stepper" :label="phase" />
    </template>

    <!-- 整张表只占一个 Tab 停靠点: 悬停临时看, 点击固定, 左右方向键按样本编号移动 -->
    <div class="cells beq" :style="{ gridTemplateColumns: `46px repeat(${maxCols}, minmax(18px, 1fr)) 76px` }"
         tabindex="0" role="group" aria-label="24 个样本的分配表, 左右方向键换一个样本"
         @keydown.left.prevent="move(-1)" @keydown.right.prevent="move(1)">
      <template v-for="(row, r) in rows" :key="r">
        <span class="row-label mono">{{ P === 1 ? '单卡' : '卡 ' + r }}</span>
        <span
          v-for="(c, ci) in row" :key="ci"
          class="cell" :class="[cellClass(c), { sel: c && cur && c.gi === cur.gi }]"
          :title="c ? `样本 #${c.gi} · 卡 ${r} 的第 ${c.m + 1} 个 micro-batch · 这一个样本的梯度 ${g[c.gi].toFixed(3)}` : ''"
          @mouseenter="hoverGi = c ? c.gi : -1" @mouseleave="hoverGi = -1" @click="c && (pinGi = pinGi === c.gi ? -1 : c.gi)"
        >{{ c && K > 1 ? c.m + 1 : '' }}</span>
        <span class="buf mono" :class="{ done: reduced }">{{ bufs[r].toFixed(3) }}</span>
      </template>
    </div>

    <div v-if="P > 1" class="ar" :class="{ live: reduced }">
      <span class="mono">all-reduce(mean) · {{ reduced ? `${P} 张卡现在持有同一份全局梯度 ${synced.toFixed(3)}` : '等待各卡累积完成后再同步' }}</span>
    </div>

    <p class="lab-note msg" aria-live="polite">
      <template v-if="cur">
        样本 #{{ cur.gi }} 在卡 {{ cur.r }} 的第 {{ cur.m + 1 }} 个 micro-batch 里, 它自己的梯度是 {{ g[cur.gi].toFixed(3) }}。
      </template>
      <template v-else>{{ phaseText }}</template>
      <br />
      <span class="mono dimtext">单卡整 batch 基线 = {{ baseline.toFixed(6) }}　当前方案同步后 = {{ synced.toFixed(6) }}</span>
    </p>

    <template #stats>
      <div class="kv">
        <span>与单卡基线的差 |Δ| (assert |Δ| &lt; 1e-6 才算等价)</span>
        <b :class="equiv ? 'good' : 'bad'">{{ delta.toExponential(2) }} {{ equiv ? '✓' : '✗' }}</b>
      </div>
      <div class="kv"><span>激活峰值 (一次前向同时处理的样本数, 决定显存; 括号内是相对单卡整 batch)</span><b :class="{ good: peak < 24 }">{{ peak }} · {{ (peak / 24).toFixed(2) }}×</b></div>
      <div class="kv"><span>步时间 (一张卡串行要算的样本数, 决定耗时)</span><b :class="{ good: slow < 24 }">{{ slow }} · {{ (slow / 24).toFixed(2) }}×</b></div>
      <div class="kv"><span>每步通信 / 卡 (为 all-reduce 发出去的字节)</span><b :class="commBytes > 0 ? 'bad' : 'good'">{{ commBytes > 0 ? fmtBytes(commBytes) : '0 B' }}</b></div>
      <div class="lab-note">
        <ul class="pts">
          <li><b>等分样本:</b> <Tex text="各卡样本数相等时, 对各卡局部均值再取平均严格等于 24 个样本的全局均值, $|\Delta|$ 只剩浮点求和顺序差异 (前端 float64 下约 $10^{-17}$, m01/m02 的 float32 实测分别为 2.98e-08 与 3.73e-09)。" /></li>
          <li><b>不等分样本:</b> 各卡局部均值的简单平均不再等于全局均值, |Δ| 从 1e-17 跳到 1e-1, 而且框架本身不会抛错。</li>
        </ul>
        <p>
          <Tex text="通信量折算: 按 $\Psi = 1.3\text{B}$ 参数、fp32 梯度 (每参数 4 B) 计算, 单卡每步发送 $\Psi \times 4\text{B} \times 2(P-1)/P$, 上界恒为 2 份梯度体积 ($2\Psi \times 4\text{B}$)。" />
        </p>
        <p>这里的 2(P−1)/P 系数来自 ring all-reduce 的分块传递机制, 详见「通信与 full_loop」一章。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import StepPlayer from '@/components/lab/StepPlayer.vue'
import { useStepper } from '@/composables/useStepper.js'
import { fmtBytes, mulberry32, randn, range, sum } from '@/utils/labmath.js'

const N = 24                     // 全局 batch: 24 个样本
const PS = [1, 2, 3, 4, 6, 8]    // 只取能整除 24 的卡数
const PSI = 1.3e9                // 参数量, 用来把通信量换算成看得见的字节

const pIdx = ref(3)
const k = ref(1)
const uneven = ref(false)
const hoverGi = ref(-1), pinGi = ref(-1)   // 悬停的 / 点击固定的样本编号; 只记编号, 换切法后仍然指向同一个样本

const P = computed(() => PS[pIdx.value])
const K = computed(() => k.value)
const mode = computed(() => (P.value === 1 ? (K.value === 1 ? 'single' : 'accum') : K.value === 1 ? 'ddp' : 'both'))
const preset = (pi, kk) => { pIdx.value = pi; k.value = kk; if (pi === 0) uneven.value = false }

// 每个样本自己的梯度 (标量代表整棵梯度树): 固定 seed, 拖滑杆时数字不乱跳
const g = computed(() => { const r = mulberry32(7); return range(N).map(() => randn(r)) })
const baseline = computed(() => sum(g.value) / N)   // ★ 单卡整 batch 的答案, 一切都要跟它对

// 各卡拿几个样本。不等分时把 0 号卡撑大, 其余等量缩小, 总数仍是 N
const sizes = computed(() => {
  const p = P.value
  if (p === 1) return [N]
  const base = N / p
  if (!uneven.value) return Array(p).fill(base)
  const d = Math.max(1, Math.floor(base / 3))
  return range(p).map((r) => (r === 0 ? base + d * (p - 1) : base - d))
})
const kMax = computed(() => Math.min(6, Math.min(...sizes.value)))
watch(kMax, (m) => { if (k.value > m) k.value = m }, { immediate: true })

// 每卡: 把自己的样本切成 K 个 micro-batch, 各自算均值, 再按 n_k/n_rank 加权累进缓冲区
const plan = computed(() => {
  const kk = K.value
  let off = 0
  return sizes.value.map((n) => {
    const micros = range(kk).map((i) => {
      const a = off + Math.floor((n * i) / kk)
      const idx = range(off + Math.floor((n * (i + 1)) / kk) - a).map((j) => a + j)
      const mean = idx.length ? sum(idx.map((j) => g.value[j])) / idx.length : 0
      return { idx, n: idx.length, mean, w: idx.length / n }   // ★ 权重是样本数占比, 不是 1/K
    })
    off += n
    return { n, micros, local: sum(micros.map((m) => m.w * m.mean)) }
  })
})

// all-reduce(mean) = 各卡局部均值的简单平均。等分时 == baseline, 不等分时不是
const synced = computed(() => sum(plan.value.map((r) => r.local)) / P.value)
const delta = computed(() => Math.abs(synced.value - baseline.value))
const equiv = computed(() => delta.value < 1e-6)

const frames = computed(() => K.value + (P.value > 1 ? 1 : 0) + 1)
const stepper = useStepper(frames, { interval: 700 })
const f = computed(() => Math.min(stepper.step.value, frames.value - 1))
const doneK = computed(() => Math.min(f.value, K.value))
const active = computed(() => (f.value >= 1 && f.value <= K.value ? f.value - 1 : -1))
const reduced = computed(() => P.value > 1 && f.value > K.value)

const maxCols = computed(() => Math.max(...sizes.value))
const rows = computed(() => plan.value.map((r) => {
  const cells = r.micros.flatMap((m, mi) => m.idx.map((gi) => ({ gi, m: mi })))
  while (cells.length < maxCols.value) cells.push(null)
  return cells
}))
// 样本编号 → 它落在哪张卡 r 的第几个 micro-batch m
const where = computed(() => rows.value.flatMap((row, r) => row.filter(Boolean).map((c) => ({ ...c, r }))))
const cur = computed(() => {
  const gi = hoverGi.value >= 0 ? hoverGi.value : pinGi.value
  return gi < 0 ? null : where.value.find((c) => c.gi === gi)
})
const move = (d) => { pinGi.value = Math.min(N - 1, Math.max(0, (cur.value ? cur.value.gi + d : 0))); hoverGi.value = -1 }
const bufs = computed(() => plan.value.map((r) =>
  (reduced.value ? synced.value : sum(r.micros.slice(0, doneK.value).map((m) => m.w * m.mean)))))

const cellClass = (c) => {
  if (!c) return 'pad'
  if (reduced.value || c.m < active.value) return 'ok'
  if (c.m === active.value) return 'on now'
  return 'dim'
}

const peak = computed(() => Math.max(...plan.value.flatMap((r) => r.micros.map((m) => m.n))))
const slow = computed(() => Math.max(...sizes.value))
const commBytes = computed(() => (PSI * 4 * 2 * (P.value - 1)) / P.value)

const phase = computed(() => (reduced.value ? 'all-reduce' : f.value === 0 ? '未开始' : `micro ${f.value}/${K.value}`))
const phaseText = computed(() => {
  if (f.value === 0) return '每卡的梯度缓冲区都是 0。按「▶ 播放」, 或点「下一步 ›」一步一步走。'
  if (reduced.value) return `all-reduce(mean): 每卡把自己那份梯度发出去再收回平均值。${P.value} 张卡现在逐位相同, 可以各自 optimizer.step()。`
  const n = plan.value.map((r) => r.micros[active.value].n).join(' / ')
  return `第 ${f.value} 个 micro-batch: 各卡分别完成 ${n} 个样本的前向和反向计算, 梯度乘 n_k/n_rank 后累进右侧缓冲区。`
})

watch([P, K, uneven], () => { stepper.pause(); stepper.step.value = frames.value - 1 }, { immediate: true })
</script>

<style scoped>
.row-label { font-size: 11px; color: var(--text-dim); align-self: center; }
.beq .cell { height: 24px; font-size: 9px; cursor: pointer; }
.cell.sel { outline: 2px solid var(--text); outline-offset: -2px; }
.cell.pad { border: none; background: none; }
.cell.now { outline: 2px solid var(--accent); outline-offset: 1px; }
.buf {
  align-self: center; text-align: right; font-size: 12px;
  color: var(--text-muted); font-variant-numeric: tabular-nums; padding-left: 6px;
}
.buf.done { color: var(--left); }
.ar {
  margin-top: 8px; padding: 5px 10px; border-radius: var(--radius-sm); font-size: 11px;
  border: 1px dashed var(--border-strong); color: var(--text-dim); overflow: hidden;
}
.ar.live { border: 1px solid var(--left); color: var(--text); background: color-mix(in srgb, var(--left) 14%, transparent); }
.ar.live span { display: inline-block; animation: sweep 0.7s ease-out; }
@keyframes sweep { from { transform: translateX(-24px); opacity: 0.2; } to { transform: none; opacity: 1; } }
.sep { width: 1px; height: 18px; background: var(--border-strong); }
.warnbtn.active { border-color: var(--danger); color: var(--danger); }
.msg { margin-top: 12px; min-height: 3.4em; }
.dimtext { color: var(--text-dim); font-size: 11px; }
</style>
