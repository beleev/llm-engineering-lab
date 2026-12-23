<!--
  Ring all-reduce 步进器 (对应 llm_train/core/collectives.py:ring_all_reduce_sum)。
  只讲一件事: 张量切 N 块沿环传, 每卡只发 2(N-1)/N·S 字节, 与 N 几乎无关。
-->
<template>
  <LabFrame
    title="Ring all-reduce — 梯度沿环传递求和, 卡数翻倍, 单卡发送量却几乎不变"
    sub="- 模拟什么: 把大小为 $S$ 的梯度张量均切成 $N$ 块, 在 $N$ 张卡组成的单向环上按步演示前 $N-1$ 步 reduce-scatter 与后 $N-1$ 步 all-gather 的完整流转过程。
  每一步的分块收发下标与仓库 `core/collectives.py:ring_all_reduce_sum` 完全一致。
- 图上是什么: 每一行代表一张计算卡 (卡 0 ~ 卡 $N-1$), 每一列代表一个梯度分块 (块 0 ~ 块 $N-1$):
  - 格内数字与底色: `2/4` 表示该格已累加了 4 张卡中 2 张卡的梯度; 紫色越深汇入卡数越多, 集齐 $N/N$ 后显示为绿色格子。
  - 黄色描边: 本步正在向外发送的源格子带黄色虚线框, 正在接收数据的目标格子带黄色实线框。
- 可以做什么: 动手试三件事:
  - 拖动「卡数 N」(2~8) 与「张量大小 S」, 按「▶ 播放」或「下一步 ›」观察两阶段共 $2(N-1)$ 步的并发传递。
  - 点击任意列标题「块 c」, 单独高亮追踪这一个分块沿环走一圈求满总和、再走一圈覆盖全环的路线。
  - 悬停或点击任意单元格 (支持方向键移动), 在图下方查看该分块当前已经汇入了哪几张卡的梯度。
- 应该看到: 前 $N-1$ 步 (reduce-scatter) 结束时, 每行恰好出现唯一一个绿色格子, 即每张卡各拿到一个分块的全局总和; 后 $N-1$ 步 (all-gather) 结束时整张表全部变成绿色格子。
  固定 $S = 512\text{ MB}$, 把卡数从 4 翻倍到 8 时, ring 方案单卡全程发送量只从 768 MB 微增到 896 MB, 而汇总到 0 号卡的朴素做法会让 0 号卡收发总量从 3.00 GB 涨到 7.00 GB。"
    module="llm_train/core"
    run="python -m llm_train.m09_collectives.demo"
    :challenge="{
      ask: '保持张量大小 S = 512 MB, 把卡数 N 从 4 拖到 8。\nring 方案下单张卡走完全程发出的总字节数会翻倍吗? 它付出的另一项代价是什么?',
      answer: '结论: 单卡发送总字节数不会翻倍, 只从 768 MB ($1.5S$) 微增到 896 MB ($1.75S$), 上界恒不超过 $2S$; 代价是串行通信步数从 6 步增加到 14 步。\n原因拆解:\n- 为什么单卡字节数有 $2S$ 上界: 张量被均分为 $N$ 块, 每块体积为 $S/N$。\n  reduce-scatter 与 all-gather 各走 $N-1$ 步, 每步每卡只发 1 块, 全程发出 $2(N-1) \\times (S/N) = 2(N-1)/N \\cdot S$。步数变多的同时单块体积按 $1/N$ 变小, 两者相抵后渐近收敛到 $2S$。\n- 对比中心化汇总: 所有卡发给 0 号卡求和再广播回来时, 0 号卡独自收发 $2(N-1)S$ ($N=4$ 为 3.00 GB, $N=8$ 为 7.00 GB), 其余网卡闲置, 0 号卡带宽成为单点瓶颈。\n- 代价与边界: 本实验台只统计传输字节数 (带宽项), 没有计入每步同步固定的握手启动延迟 $\\alpha$。\n  ring 全程要串行走 $2(N-1)$ 步, 固定延迟随卡数线性累积; 因此小梯度张量需要先合并进通信桶 (bucket) 再同步, 超大规模节点上的小消息则常由 NCCL 切换为对数步数的树形 (tree) 归约。',
    }"
  >
    <template #controls>
      <LabSlider v-model="n" label="卡数 N" :min="2" :max="8" />
      <LabSlider v-model="sizeMB" label="张量大小 S" :min="64" :max="2048" :step="64" unit=" MB" />
      <StepPlayer :stepper="stepper" :label="phaseLabel" />
    </template>

    <!-- 格子: 悬停临时看, 点击固定, 方向键移动固定的格子 -->
    <div class="cells ring" :style="{ gridTemplateColumns: `52px repeat(${n}, minmax(34px, 1fr))` }"
         tabindex="0" role="group" aria-label="卡 × 块 的累加进度表, 方向键移动选中的格子"
         @keydown.left.prevent="move(0, -1)" @keydown.right.prevent="move(0, 1)" @keydown.up.prevent="move(-1, 0)" @keydown.down.prevent="move(1, 0)">
      <span />
      <button
        v-for="c in n" :key="'h' + c" type="button" class="col-head mono"
        :class="{ active: trace === c - 1 }" title="只看这一块沿环走的路线, 别的列变暗; 再点一次取消" @click="trace = trace === c - 1 ? -1 : c - 1"
      >块 {{ c - 1 }}</button>
      <template v-for="(row, r) in frame.state" :key="r">
        <span class="row-label mono">卡 {{ r }}</span>
        <span
          v-for="(mask, c) in row" :key="c"
          class="cell"
          :class="[cellClass(r, c, mask), { dim: trace >= 0 && trace !== c, sel: cur && cur.r === r && cur.c === c }]"
          :style="{ background: heat(bits(mask) / n * 0.8, bits(mask) === n ? 'var(--left)' : 'var(--accent)') }"
          :title="`卡 ${r} 的块 ${c}: 含卡 {${members(mask).join(',')}} 的梯度`"
          @mouseenter="hover = { r, c }" @mouseleave="hover = null" @click="pin = { r, c }"
        >{{ bits(mask) }}/{{ n }}</span>
      </template>
    </div>
    <p class="lab-note msg" aria-live="polite">
      <template v-if="frame.msgs.length">本步各卡同时发: {{ frame.msgs.map((m) => `卡${m.src}→卡${m.dst} 发块${m.c}`).join(' · ') }}</template>
      <template v-else>初始: 每张卡的每一块都只含自己的梯度 (每格 1/{{ n }})。按「▶ 播放」, 或点「下一步 ›」一步一步走; 悬停或点击格子看它含哪些卡。</template>
      <br />
      <span v-if="cur">卡 {{ cur.r }} 的块 {{ cur.c }} 已含卡 { {{ members(frame.state[cur.r][cur.c]).join(', ') }} } 的梯度。</span>
    </p>

    <template #stats>
      <div class="kv"><span>阶段 (前一半边传边加, 后一半传一圈拷贝)</span><b>{{ frame.k <= n - 1 ? (frame.k === 0 ? '—' : 'reduce-scatter') : 'all-gather' }}</b></div>
      <div class="kv"><span>每卡已发送 (到这一步为止, 每步加 S/N)</span><b>{{ fmtMB(frame.k * sizeMB / n) }}</b></div>
      <div class="kv"><span><Tex text="走完全程的总量: ring 每卡发送 $\frac{2(N-1)}{N} S$ / 朴素做法 0 号卡收发合计 $2(N-1) S$" /></span><b class="pair">{{ fmtMB(2 * (n - 1) / n * sizeMB) }} / {{ fmtMB(2 * (n - 1) * sizeMB) }}</b></div>
      <div class="kv"><span>已拿到完整和的格子 (绿色格子数, 走完是 N×N)</span><b :class="{ good: doneCells === n * n }">{{ doneCells }} / {{ n * n }}</b></div>
      <div class="lab-note">
        <p><Tex text="★ 分块路由规则: reduce-scatter 第 1 步卡 $r$ 发出块 $r$; 之后每一步发出的恰好是上一步刚从左邻居收到并累加完的分块 $(r - t) \bmod N$ ($t$ 为当前阶段已走步数)。" /></p>
        <p><Tex text="前 $N-1$ 步结束时, 卡 $r$ 恰好拿到块 $(r+1) \bmod N$ 的完整总和 (每行唯一的绿色格子)。" /></p>
        <p>把前半段单独拿出来用就是 ZeRO-2 的梯度归约: 每张卡只拿自己负责那 $1/N$ 分片的总梯度直接更新参数, 后半段 all-gather 移到更新之后广播新参数。</p>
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
import { heat, range } from '@/utils/labmath.js'

const n = ref(4)
const sizeMB = ref(512)
const trace = ref(-1)
const hover = ref(null), pin = ref(null)     // 悬停的 / 点击固定的格子 { r, c }
const cur = computed(() => hover.value || pin.value)
const move = (dr, dc) => {
  const p = cur.value || { r: 0, c: 0 }, hi = n.value - 1
  pin.value = { r: Math.min(hi, Math.max(0, p.r + dr)), c: Math.min(hi, Math.max(0, p.c + dc)) }
  hover.value = null
}

const bits = (m) => { let k = 0; for (; m; m >>= 1) k += m & 1; return k }
const members = (m) => range(8).filter((i) => m & (1 << i))
const fmtMB = (mb) => (mb >= 1024 ? (mb / 1024).toFixed(2) + ' GB' : mb.toFixed(0) + ' MB')

// 逐帧状态: state[r][c] 是一个位掩码, 记录卡 r 的块 c 已经累加了哪些卡的梯度。与 Python 实现同一套下标。
const frames = computed(() => {
  const N = n.value
  let state = range(N).map((r) => range(N).map(() => 1 << r))
  const out = [{ k: 0, state, msgs: [] }]
  for (const phase of ['reduce', 'gather']) {
    for (let t = 0; t < N - 1; t++) {
      const shift = phase === 'reduce' ? 0 : 1
      // ★ 同一步内所有卡同时发: 先取快照再写, 否则后发的卡会读到本步刚收到的数据
      const msgs = range(N).map((r) => ({ src: r, dst: (r + 1) % N, c: (((r + shift - t) % N) + N) % N }))
      const next = state.map((row) => [...row])
      for (const { src, dst, c } of msgs) next[dst][c] = phase === 'reduce' ? state[dst][c] | state[src][c] : state[src][c]
      state = next
      out.push({ k: out.length, state, msgs, phase })
    }
  }
  return out
})

const stepper = useStepper(() => frames.value.length, { interval: 800 })
const frame = computed(() => frames.value[Math.min(stepper.step.value, frames.value.length - 1)])
const doneCells = computed(() => frame.value.state.flat().filter((m) => bits(m) === n.value).length)
const phaseLabel = computed(() => `第 ${frame.value.k} / ${2 * (n.value - 1)} 步`)
watch(n, () => { stepper.reset(); trace.value = -1; hover.value = null; pin.value = null })

const cellClass = (r, c, mask) => {
  const m = frame.value.msgs
  if (m.some((x) => x.dst === r && x.c === c)) return 'recv'
  if (m.some((x) => x.src === r && x.c === c)) return 'send'
  return bits(mask) === n.value ? 'full' : ''
}
</script>

<style scoped>
.ring .cell { height: 30px; font-size: 11px; color: var(--text); cursor: pointer; }
.cell.sel { box-shadow: inset 0 0 0 2px var(--text); }
.pair { font-size: 13px !important; }
.row-label { font-size: 11px; color: var(--text-dim); align-self: center; }
.col-head { font-size: 11px; min-height: 26px; padding: 2px 4px; }
.cell.send { outline: 2px dashed var(--warn); outline-offset: 1px; }
.cell.recv { outline: 2px solid var(--warn); outline-offset: 1px; }
.cell.full { border-color: var(--left); }
.msg { margin-top: 12px; min-height: 3.4em; }
</style>
