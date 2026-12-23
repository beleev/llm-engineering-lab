<!-- 连续批处理实验台 (llm_infer/m03): 同一条请求轨迹, 静态 batch vs iteration-level 调度。 -->
<template>
  <LabFrame
    title="连续批处理 — 静态 batch 整批进出, 连续批每一步重组"
    sub="- 模拟什么: 固定 12 条长短不一的请求及其到达时间序列 (每条请求含 1 步 prefill 加若干步 decode), 在相同并发槽位数 B 下重放两种组批策略:
      - 静态 batch: 整批进入、整批退出, 必须等批内生成最长的那条请求结束, 全部槽位才统一释放接纳下一批。
      - 连续批 (continuous batching): 每走完 1 个迭代步就立即回收已完成请求的槽位, 并当场填入等待队列中的新请求。
    - 图上是什么: 网格每一行代表 batch 内的一个并发槽位, 每一列代表一个前向迭代步 (从左向右推进):
      - 彩色实心格: 该槽位在本步有效执行某条请求, 请求编号标在它的起始首格。
      - 虚线空心格: 短请求已提前结束, 但因等待同批最长请求收尾而被迫占用槽位空转 (仅在静态 batch 下出现)。
      - 空白格与下方状态栏: 空白格为无请求占用的空闲槽位; 底部状态栏显示当前选中请求的到达、启动、结束与排队步数。
    - 可以做什么: 切换调度策略并改变流量形态:
      - 点击「静态 batch」与「连续批」对比同一组请求的时间网格, 或点击「换一组请求」重抽长度与到达时刻。
      - 拖动「到达率」与「batch 槽位数 B」滑杆, 观察不同负载密度和并发度下的利用率变化。
      - 用播放器逐步回放, 或点击 R 编号按钮 / 网格方格高亮追踪单条请求的完整生命周期。
    - 应该看到: 静态 batch 网格中充满虚线空转格, 已到达的新请求只能在批次外排队; 切到连续批后虚线空转格彻底消失, 跑完 12 条请求的总步数显著缩短。
      右侧并列对比两者的槽位利用率、平均延迟、完成总步数与每步吞吐, 连续批表现更优时显示为绿色。"
    module="llm_infer/m03"
    run="python -m llm_infer.m03_continuous_batching.demo"
    :challenge="{
      ask: '把到达率拖到最大 (所有请求在初始时刻就已全部到达), 静态 batch 仍然会输给连续批吗?\n两者的差距来自哪里?',
      answer: '结论: 仍然明显输给连续批。\n当所有请求在第 0 步全部就绪时, 静态 batch 虽然省去了凑批等待外部到达的时间, 但同一批内各条请求的输出长度依然长短不一:\n- 静态 batch 的同步屏障浪费: 批内短请求提前生成完毕后槽位不能提前释放, 必须一直空转等到同批最长的请求跑完 (即图中的虚线格), 下一批请求才能进场。\n- 连续批的逐步补位: 每个迭代步一结束就立刻把空出的槽位补给等待队列头部的请求, 请求充足时槽位利用率接近 100%, 平均排队与端到端延迟同步大幅下降。\n两者的核心差距来自同批请求输出长度的差异, 而非到达时刻的疏密: 只要各请求生成长度不一致, 静态批处理就必然产生同步等待空转。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: mode === 'static' }" @click="mode = 'static'">静态 batch (整批进, 整批出)</button>
        <button type="button" :class="{ active: mode === 'cont' }" @click="mode = 'cont'">连续批 (每步重组)</button>
        <button type="button" @click="seed++">换一组请求</button>
      </div>
      <LabSlider v-model="rate" label="到达率 (请求/步)" :min="0.1" :max="3" :step="0.1" />
      <LabSlider v-model="slots" label="batch 槽位数 B" :min="2" :max="6" />
      <StepPlayer :stepper="stepper" :label="`t = ${stepper.step.value}`" />
      <div class="row reqs">
        <button
          v-for="r in reqs" :key="r.id" type="button" class="req" :class="{ active: sel === r.id }"
          :style="{ borderColor: color(r.id) }" @click="sel = sel === r.id ? -1 : r.id"
        >R{{ r.id }}</button>
      </div>
    </template>

    <div class="cells" :style="{ gridTemplateColumns: `44px repeat(${cur.T}, 20px)` }">
      <template v-for="(row, s) in cur.grid" :key="s">
        <span class="row-label mono">槽 {{ s }}</span>
        <span
          v-for="(c, t) in row" :key="t" class="cell"
          :class="{ dim: t > stepper.step.value || (sel >= 0 && c?.id !== sel), held: c?.held, now: t === stepper.step.value }"
          :style="c ? { background: c.held ? 'transparent' : fill(c.id), borderColor: color(c.id) } : null"
          :title="c ? `R${c.id}${c.held ? ' 已结束, 槽位空转' : ''} · t=${t}` : '空闲'"
          @mouseenter="pick(c)" @click="pick(c)"
        >{{ c && c.head ? c.id : '' }}</span>
      </template>
    </div>
    <p class="lab-note info">
      <template v-if="selReq">R{{ selReq.id }}: 第 {{ selReq.arrive }} 步到达, 需要 {{ selReq.dur }} 步 (1 步 prefill + {{ selReq.dur - 1 }} 步 decode);
        第 {{ cur.start[selReq.id] }} 步开始, 第 {{ cur.finish[selReq.id] }} 步结束, 从到达到结束共 {{ cur.finish[selReq.id] - selReq.arrive }} 步
        (其中排队 {{ cur.start[selReq.id] - selReq.arrive }} 步)</template>
      <template v-else>悬停或点格子, 或点上面的 R 按钮, 高亮一条请求的全部格子, 这里会显示它的到达、开始、结束时间。</template>
    </p>

    <template #stats>
      <div class="kv head"><span></span><span class="mono">静态 → 连续</span></div>
      <div class="kv"><span>槽位利用率 (实心格 ÷ 全部格)</span><b :class="cmp(sims.cont.util, sims.static.util)">{{ pct(sims.static.util) }} → {{ pct(sims.cont.util) }}</b></div>
      <div class="kv"><span>平均延迟 (从到达到结束, 步)</span><b :class="cmp(sims.static.lat, sims.cont.lat)">{{ sims.static.lat.toFixed(1) }} → {{ sims.cont.lat.toFixed(1) }}</b></div>
      <div class="kv"><span>12 条全部完成用了几步</span><b>{{ sims.static.T }} → {{ sims.cont.T }}</b></div>
      <div class="kv"><span>吞吐 (平均每步算几个 token)</span><b>{{ sims.static.thr.toFixed(2) }} → {{ sims.cont.thr.toFixed(2) }}</b></div>
      <div class="lab-note">
        <p>连续批处理只改了一件事: 把组批决策从「整批请求生命周期」缩细到「单个前向迭代步」, 每步结束后立即回收已终止请求的槽位并补入等待队列队首请求。</p>
        <p>真实推理引擎的并发上限不由固定槽位数决定, 而是受物理 KV block 池剩余容量与单步最大 token 预算双重动态约束 (见「mini-vLLM 引擎」一章的实验台)。</p>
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
import { mulberry32, range, sum } from '@/utils/labmath.js'

const N = 12
const PALETTE = ['var(--accent)', 'var(--left)', 'var(--eye)', 'var(--right)', 'var(--warn)', 'var(--danger)']
const color = (id) => PALETTE[id % PALETTE.length]
const fill = (id) => `color-mix(in srgb, ${color(id)} ${id % 12 < 6 ? 55 : 28}%, transparent)`
const pct = (x) => (x * 100).toFixed(0) + '%'

const mode = ref('cont')
const rate = ref(1)
const slots = ref(4)
const seed = ref(1)
const sel = ref(-1)

// 随机数只跟 seed 走: 拖到达率时每条请求的长度不变, 只是到达时刻整体伸缩
const draws = computed(() => {
  const rand = mulberry32(seed.value * 7919)
  return range(N).map(() => ({ gap: -Math.log(1 - rand()), dur: 2 + Math.floor(rand() ** 2 * 13) })) // 长度偏斜: 多数短, 少数很长
})
const reqs = computed(() => {
  let t = 0
  return draws.value.map((d, id) => { t += d.gap / rate.value; return { id, arrive: Math.floor(t), dur: d.dur } })
})

const simulate = (kind) => {
  const B = slots.value, R = reqs.value
  const grid = range(B).map(() => []), slotOf = Array(B).fill(null) // slotOf[s] = { id, left }
  const start = {}, finish = {}
  let next = 0, batchEnd = 0
  for (let t = 0; Object.keys(finish).length < N && t < 400; t++) {
    const free = range(B).filter((s) => !slotOf[s])
    // ★ 唯一的区别: 静态 batch 要等整批都结束才接人; 连续批每一步都把空槽补上
    const mayAdmit = kind === 'cont' || (free.length === B && t >= batchEnd)
    if (mayAdmit) for (const s of free) {
      if (next >= N || R[next].arrive > t) break
      slotOf[s] = { id: R[next].id, left: R[next].dur, head: true }
      start[R[next].id] = t
      next++
    }
    if (kind === 'static' && mayAdmit) batchEnd = t + Math.max(0, ...slotOf.filter(Boolean).map((x) => x.left))
    for (let s = 0; s < B; s++) {
      const x = slotOf[s]
      if (!x) { grid[s][t] = null; continue }
      grid[s][t] = { id: x.id, head: x.head, held: x.left <= 0 }
      x.head = false
      if (--x.left === 0) finish[x.id] = t + 1
      if (x.left <= 0 && (kind === 'cont' || t + 1 >= batchEnd)) slotOf[s] = null
    }
  }
  const T = grid[0].length
  const busy = sum(R.map((r) => r.dur))
  return { grid, T, start, finish, util: busy / (B * T), thr: busy / T, lat: sum(R.map((r) => finish[r.id] - r.arrive)) / N }
}
const sims = computed(() => ({ static: simulate('static'), cont: simulate('cont') }))
const cur = computed(() => sims.value[mode.value])
const selReq = computed(() => reqs.value.find((r) => r.id === sel.value))
// 颜色跟数值走: 连续批那一侧更好才绿, 更差才红, 打平不上色
const cmp = (better, worse) => (better > worse ? 'good' : better < worse ? 'bad' : '')
const pick = (c) => { if (c) sel.value = c.id }

const stepper = useStepper(() => cur.value.T, { interval: 300 })
watch(cur, (c) => { stepper.pause(); stepper.step.value = c.T - 1 }, { immediate: true })
</script>

<style scoped>
.row-label { font-size: 11px; color: var(--text-dim); align-self: center; }
.cell { min-width: 20px; }
.cell.held { border-style: dashed; }
.cell.now { outline: 2px solid var(--accent); outline-offset: 1px; }
.reqs .req { min-height: 28px; padding: 2px 8px; border-width: 2px; }
.info { margin-top: 10px; min-height: 3.4em; }
.kv.head { border: 0; padding: 0; font-size: 11px; color: var(--text-dim); }
</style>
