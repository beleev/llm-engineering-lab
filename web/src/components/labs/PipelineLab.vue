<!--
  流水线并行调度实验台 (对应 llm_train/m04_pipeline_parallel)。
  这个文件同时是"怎么写一个 lab"的范例:
    LabFrame 负责版式, LabSlider 负责滑杆, useStepper + StepPlayer 负责时间轴,
    纯计算放在 computed 里, 模板只管画。
-->
<template>
  <LabFrame
    title="流水线并行调度 — GPipe 和 1F1B 的时间表: 气泡在哪, 显存差在哪"
    sub="- 模拟什么: 把 GPipe 与 1F1B 两种流水线调度的离散事件排程画成时空甘特图, 对比空闲气泡比例与每张卡的在途激活显存峰值。
  每个 micro-batch 先从卡 0 流向卡 $\text{PP}-1$ 做前向 (F), 再从末卡传回首卡做反向 (B), 未完成反向前激活必须留在显存里。
- 图上是什么: 每一行代表一张计算卡 (stage), 每一列代表一个时间槽:
  - 紫色格与绿色格: 紫色格为前向 F, 绿色格为反向 B (宽度由「B 耗时」倍率决定), 格内数字为 micro-batch 编号。
  - 空白格与高亮列: 空白格就是设备等待上下游依赖的流水线气泡; 带高亮框的列是当前播放到的时间槽。
- 可以做什么: 动手试三件事:
  - 在「GPipe」与「1F1B」之间切换, 观察反向绿色格切入的时机以及右侧「各卡激活峰值」的变化。
  - 拖动「流水线级数 PP」、「micro-batch 数 M」与「B 耗时」, 看首尾三角形空白占比怎么变。
  - 点击播放或单步推进时间槽, 观察「当前时间槽各卡的在途激活」如何随 F 增加、随 B 释放。
- 应该看到: 两种调度的「总时间槽」与「气泡比例」$(\text{PP}-1)/(\text{PP}-1+M)$ 完全相等, 增大 $M$ 能把气泡占比压低。
  差别在显存: GPipe 各卡激活峰值全等于 $M$; 1F1B 把第 $s$ 张卡的在途激活峰值封顶在 $\text{PP}-s$ (卡 0 为 $\text{PP}$), 与 $M$ 开多大无关。"
    module="llm_train/m04"
    run="python -m llm_train.m04_pipeline_parallel.demo"
    :challenge="{
      ask: '保持 PP = 4, 把 micro-batch 数 M 从 4 拖到 16。动手前先预测:\n- 两种调度的气泡比例会从多少降到多少?\n- 卡 0 的在途激活峰值在 GPipe 与 1F1B 下分别怎么变?',
      answer: '结论: 两种调度的气泡比例都从 42.9% ($3/7$) 降到 15.8% ($3/19$); 卡 0 的在途激活峰值在 GPipe 下从 4 份涨到 16 份, 在 1F1B 下始终保持 4 份不变。\n原因拆解:\n- 气泡比例相同: 首尾启动和排空固定需要 $\\text{PP}-1$ 个等待槽位, 中间满载段随 $M$ 变长, 气泡公式均为 $(\\text{PP}-1)/(\\text{PP}-1+M)$。\n- GPipe 显存随 $M$ 线性增长: 它必须先把全部 $M$ 个前向算完才开始做第一个反向, 期间卡 0 必须同时保留全部 $M$ 份中间激活。\n- 1F1B 显存与 $M$ 解耦: 第 $s$ 张卡一旦攒够 $\\text{PP}-s$ 份在途激活, 就立刻交替执行一次反向释放一份激活, 因此卡 0 峰值恒为 $\\text{PP}=4$。\n工程意义: 1F1B 本身不缩短单步时间表, 但它挡住了激活显存随 $M$ 上涨, 让训练系统能放心把 $M$ 开大, 间接把气泡占比压下来。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: mode === 'gpipe' }" @click="mode = 'gpipe'">GPipe (先全 F 再全 B)</button>
        <button type="button" :class="{ active: mode === '1f1b' }" @click="mode = '1f1b'">1F1B (一前一后交替)</button>
      </div>
      <LabSlider v-model="pp" label="流水线级数 PP" :min="2" :max="6" />
      <LabSlider v-model="m" label="micro-batch 数 M" :min="1" :max="16" />
      <LabSlider v-model="bCost" label="B 耗时 (F = 1)" :min="1" :max="3" unit="×" />
      <StepPlayer :stepper="stepper" :label="`t = ${stepper.step.value}`" />
    </template>

    <div class="cells" :style="{ gridTemplateColumns: `48px repeat(${sched.T}, 22px)` }">
      <template v-for="(row, s) in sched.grid" :key="s">
        <span class="row-label mono">卡 {{ s }}</span>
        <span
          v-for="(c, t) in row" :key="t"
          class="cell"
          :class="[c && (c.type === 'F' ? 'on' : 'ok'), { dim: t > stepper.step.value, now: t === stepper.step.value }]"
          :title="c ? `${c.type === 'F' ? '前向' : '反向'} 第 ${c.m} 个 micro-batch, 卡 ${s}, 时间槽 ${t}` : '气泡: 这张卡在等上游的前向或下游的反向'"
        >{{ c && c.head ? c.type + c.m : '' }}</span>
      </template>
    </div>
    <p class="lab-note" style="margin-top: 10px;">{{ nowText }}</p>

    <template #stats>
      <div class="kv"><span>总时间槽 (跑完一个 batch 要多久)</span><b>{{ sched.T }}</b></div>
      <div class="kv"><span>气泡比例 (空格 / 总格, 公式 (PP−1)/(PP−1+M))</span><b>{{ (sched.bubble * 100).toFixed(1) }}%</b></div>
      <div class="kv">
        <span>各卡激活峰值 (同时保留的在途激活份数, 卡 0 在前)</span>
        <b :class="Math.max(...sched.peaks) > pp ? 'bad' : 'good'">[{{ sched.peaks.join(', ') }}]</b>
      </div>
      <div class="kv"><span>当前时间槽各卡的在途激活</span><b>[{{ liveNow.join(', ') }}]</b></div>
      <div class="lab-note">
        <p><Tex text="1F1B 的调度规则: 限制第 $s$ 张卡上「已算前向但未算反向」的 micro-batch 数量不超过 $\text{PP} - s$。" /></p>
        <p>一旦达到这个上限就优先执行一次反向并立即释放对应激活, 再接纳下一个前向; 去掉这条上限约束就会退化回 GPipe。</p>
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
import { range } from '@/utils/labmath.js'

const mode = ref('1f1b')
const pp = ref(4)
const m = ref(8)
const bCost = ref(2)

// 离散事件模拟: 每个时间槽, 每张空闲的卡挑一个"依赖已满足"的任务开工
const sched = computed(() => {
  const PP = pp.value, M = m.value, FB = { F: 1, B: bCost.value }
  const fEnd = range(PP).map(() => Array(M).fill(Infinity)) // fEnd[s][k]: F_k 在卡 s 上的完成时刻
  const bEnd = range(PP).map(() => Array(M).fill(Infinity))
  const fNext = Array(PP).fill(0), bNext = Array(PP).fill(0) // 每张卡下一个要做的 F / B 编号
  const busyUntil = Array(PP).fill(0)
  const grid = range(PP).map(() => [])

  for (let t = 0; bNext.some((b) => b < M) && t < 400; t++) {
    for (let s = 0; s < PP; s++) {
      if (busyUntil[s] > t) continue
      const k = bNext[s], j = fNext[s]
      // B_k 的依赖: 下游卡已反传完 (最后一张卡则是自己的 F_k 做完)
      const bReady = k < M && (s === PP - 1 ? fEnd[s][k] : bEnd[s + 1][k]) <= t
      // F_j 的依赖: 上游卡已前向完
      const fReady = j < M && (s === 0 || fEnd[s - 1][j] <= t)
      // ★ 1F1B 的全部秘密: 在途 (已 F 未 B) 不超过 PP - s; GPipe 没有这个上限, 但要求 F 全做完才开始 B
      const inflight = fNext[s] - bNext[s]
      const canF = fReady && (mode.value === 'gpipe' || inflight < PP - s)
      const canB = bReady && (mode.value === '1f1b' || fNext[s] === M)

      const type = canB ? 'B' : canF ? 'F' : null
      if (!type) continue
      const idx = type === 'B' ? k : j
      for (let d = 0; d < FB[type]; d++) grid[s][t + d] = { type, m: idx, head: d === 0 }
      busyUntil[s] = t + FB[type]
      if (type === 'B') { bEnd[s][idx] = busyUntil[s]; bNext[s]++ } else { fEnd[s][idx] = busyUntil[s]; fNext[s]++ }
    }
  }

  const T = Math.max(...grid.map((r) => r.length))
  grid.forEach((r) => { for (let t = 0; t < T; t++) r[t] = r[t] || null })
  const work = M * (FB.F + FB.B)
  // live[s][t]: 时刻 t 卡 s 上保留的激活份数 = 已开始的 F − 已完成的 B
  const live = range(PP).map((s) => range(T).map((t) =>
    fEnd[s].filter((e) => e - FB.F <= t).length - bEnd[s].filter((e) => e <= t).length))
  return { grid, T, bubble: 1 - work / T, peaks: live.map((r) => Math.max(...r)), live }
})

const stepper = useStepper(() => sched.value.T, { interval: 350 })
const liveNow = computed(() => sched.value.live.map((r) => r[stepper.step.value] ?? 0))
// 当前时间槽每张卡在干什么: F3 = 第 3 个 micro-batch 的前向, 气泡 = 这张卡在等
const nowText = computed(() => {
  const t = stepper.step.value
  const cards = sched.value.grid.map((row, s) => `卡 ${s} ${row[t] ? row[t].type + row[t].m : '气泡'}`)
  const idle = sched.value.grid.filter((row) => !row[t]).length
  return `t = ${t}: ${cards.join(', ')}。${idle ? `${idle} 张卡在等上游的前向或下游的反向。` : '所有卡都在干活。'}`
})
// 换参数后直接跳到末尾, 先看到完整时间表, 再按播放重看过程
watch(sched, (s) => { stepper.pause(); stepper.step.value = s.T - 1 }, { immediate: true })
</script>

<style scoped>
.row-label { font-size: 11px; color: var(--text-dim); align-self: center; }
.cell.now { outline: 2px solid var(--accent); outline-offset: 1px; }
</style>
