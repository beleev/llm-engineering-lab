<!--
  Prompt caching 回放 (对应 llm_agent/m19_prompt_caching/demo.py 的 PromptCache.request / bill / replay / session)。
  只讲一件事: 缓存按前缀字节匹配 + TTL。时间戳放错位置一次也命中不了; 两轮之间停太久, 缓存就过期了。
-->
<template>
  <LabFrame
    title="Prompt caching — 同一段会话 12 次模型调用的账单, 缓存命中和没命中差多少"
    sub="- 模拟什么: 回放 m19 demo 的 6 轮检索会话 (每轮 2 次调用相隔 15 秒、共 12 次模型请求), 对比动态时间戳放置位置与轮间停顿时长对前缀缓存命中和总费用的影响。
- 图上是什么: 每行对应一次模型请求, 按发送时间从上到下排列:
  - 中间三色分段横条: 绿色为命中缓存读取部分 (单价 ×0.1), 黄色为首次写入或重写缓存部分 (单价 ×1.25), 灰色为未开启缓存的常规输入 (单价 ×1)。
  - 行末数字与底部明细: 行末显示当次折算费用 (以 1 个全价输入 token 记为 1); 点击任意一行可查看距上次写入的间隔秒数、TTL 是否过期、三档 token 明细与首 token 延迟 (TTFT)。
- 可以做什么: 动手试两项控制:
  - 切换「不缓存」「缓存 · 时间戳在 system 开头」与「缓存 · 时间戳在用户消息末尾」三种策略。
  - 在第三种策略下拖动「轮间停顿」(30~600 s), 寻找触发 300 秒 TTL 过期的临界点。
- 应该看到: 时间戳放在用户消息末尾且停顿 30 秒时, 除首次冷启动外 11/12 命中缓存, 总成本降至 15267 (不缓存基线 73826 的 0.21 倍); 右侧倍数小于 1 时显示为绿色, 大于 1 时显示为红色。
  一旦把动态时间戳改放到 system 开头, 12 行全部变成黄色写入, 0 次命中且次次空付写入溢价, 总成本反而升至同批无缓存基线的 1.25 倍。"
    module="llm_agent/m19"
    run="python -m llm_agent.m19_prompt_caching.demo"
    :challenge="{
      ask: '在「缓存 · 时间戳在用户消息末尾」模式下, 把「轮间停顿」滑杆从 30 秒慢慢向右拖。\n停顿达到多少秒时总成本会发生阶跃跳涨? 跳涨后的总成本是多少?',
      answer: '结论: 当「轮间停顿」拖到 285 秒时发生阶跃跳涨, 总成本从 15267 直接升至 50380, 命中次数从 11/12 跌到 6/12。\n- 过期临界点计算: 每轮内部两次调用相隔 15 秒; 从每轮首次调用计时, 到下一轮首次调用到达时共经过「轮内 15 秒 + 轮间停顿」。当轮间停顿增至 285 秒时, 累计间隔达到 $15 + 285 = 300\\text{ s}$, 恰好触发 300 秒 TTL 过期, 每轮第 1 次调用都必须重新写入整段前缀。\n- 剩余 6 次命中的来源: 每轮内部的第 2 次调用距同轮第 1 次写入仅隔 15 秒, 仍在 TTL 有效期内, 6 轮共保住 6/12 次命中。\n长周期任务要保住缓存命中, 一是控制相邻请求间隔不超过 TTL, 二是改用支持更长存活期的扩展 TTL 档位 (相应承担更高的首次写入单价)。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="m in MODES" :key="m.id" type="button" :class="{ active: mode === m.id }" @click="mode = m.id">{{ m.label }}</button>
      </div>
      <LabSlider v-if="mode === 'user'" v-model="pause" label="轮间停顿 (每轮之间等多久)" :min="30" :max="600" :step="15" unit=" s" />
      <p v-else class="tip">「轮间停顿」已隐藏: {{ mode === 'none' ? '不缓存时每次都按全价算' : '前缀每次都变, 一次也命中不了' }}, 停多久账单都一样。</p>
    </template>

    <div class="calls">
      <button v-for="(c, k) in calls" :key="k" type="button" class="call" :class="{ sel: sel === k }" @click="sel = k">
        <span class="mono t">{{ k % 2 ? '' : `轮 ${k / 2 + 1}` }}</span>
        <span class="bar">
          <i class="rd" :style="{ width: c.read / MAXTOK * 100 + '%' }" />
          <i class="wr" :style="{ width: c.write / MAXTOK * 100 + '%' }" />
          <i class="in" :style="{ width: c.input / MAXTOK * 100 + '%' }" />
        </span>
        <span class="mono cost">{{ Math.round(c.cost) }}</span>
      </button>
    </div>
    <p v-if="mode === 'user'" class="detail mono" :class="{ expired: calls[sel].gap >= TTL }">
      {{ sel ? `距上次写入 ${calls[sel].gap}s / TTL ${TTL}s → ${calls[sel].gap < TTL ? '还没过期, 能读缓存' : '已过期, 整段重新写入'}` : `第 1 次调用: 还没有缓存可读。之后每次写入或命中, 过期时刻都推到那一刻 + ${TTL}s` }}
    </p>
    <p class="detail mono">调用 {{ sel + 1 }} · t={{ calls[sel].now }}s · read {{ calls[sel].read }} · write {{ calls[sel].write }} · input {{ calls[sel].input }} → cost {{ Math.round(calls[sel].cost) }}, TTFT ≈ {{ Math.round(calls[sel].ms) }}ms</p>

    <template #stats>
      <div class="kv"><span>总成本 (12 次相加, 单位: 全价 token)</span><b :class="tot.cost < tot.base ? 'good' : tot.cost > tot.base ? 'bad' : ''">{{ Math.round(tot.cost) }}</b></div>
      <div class="kv"><span>同批请求不缓存的费用</span><b>{{ tot.base }}</b></div>
      <div class="kv"><span>倍数 (总成本 / 不缓存)</span><b :class="tot.cost < tot.base ? 'good' : tot.cost > tot.base ? 'bad' : ''">{{ (tot.cost / tot.base).toFixed(2) }}x</b></div>
      <div class="kv"><span>命中 (读到了缓存的调用数)</span><b>{{ tot.hits }}/12</b></div>
      <div class="kv"><span>平均 TTFT (首 token 延迟, 示意)</span><b>{{ Math.round(tot.ms) }}ms</b></div>
      <div class="lab-note">
        <p>在「缓存 · 时间戳在 system 开头」模式下, 只在顶层 system 维护一份时间戳, 未向每轮用户消息追加时间后缀, 因此原始输入总 token 数 (69116) 略低于其余两种模式 (73826)。</p>
        <p>对应的「同批请求不缓存」基线也随之不同, 横向比较缓存收益应以「倍数」为准。计费倍率 (读取 ×0.1、写入 ×1.25) 与 TTFT 均为教学示意值, 实际费率以厂商官方定价为准。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'

const MODES = [{ id: 'none', label: '不缓存' }, { id: 'system', label: '缓存 · 时间戳在 system 开头' }, { id: 'user', label: '缓存 · 时间戳在用户消息末尾' }]
const mode = ref('user')
const pause = ref(30)
const sel = ref(2)

const PRICE = { input: 1, write: 1.25, read: 0.1 }
const TTL = 300, LOOKBACK = 20, SYS = 2 // 前 2 个 block 是工具, 下标 2 是 system (第一个断点)
// 来自 m19 demo 的 session("user"): 最后一次调用的每个 block 的 estimate_tokens; 每次调用的请求都是它的前缀 (已在 Python 里核对)
const TOK = [62, 56, 5302, 25, 29, 41, 56, 35, 69, 24, 29, 40, 56, 33, 67, 24, 29, 40, 56, 32, 66, 25, 29, 41, 56, 35, 69, 24, 29, 40, 56, 33, 67, 24, 29, 40, 56, 32]
const NB = [4, 8, 10, 14, 16, 20, 22, 26, 28, 32, 34, 38] // 12 次调用各自的 block 数
// session("system") 在 system 开头现拼时间戳后, 每次调用的总 token; 前缀每次都变, 永远不命中
const SYS_TOTAL = [5446, 5513, 5562, 5626, 5672, 5734, 5781, 5848, 5897, 5961, 6007, 6069]
const MAXTOK = 6100
const sumTok = (a, b) => TOK.slice(a, b).reduce((x, y) => x + y, 0)
const timeOf = (k) => Math.floor(k / 2) * (30 + pause.value) + (k % 2) * 15 // 每次调用 15s, 每轮后停 pause 秒 (RecordingLLM)

const calls = computed(() => {
  const entries = new Map() // 前缀长度 → 过期时刻。前缀是逐次追加的, 所以"前 i+1 个 block"就能当哈希的身份
  return NB.map((n, k) => {
    const now = timeOf(k)
    let u
    if (mode.value === 'none') u = { read: 0, write: 0, input: sumTok(0, n) }
    else if (mode.value === 'system') u = { read: 0, write: SYS_TOTAL[k], input: 0 }
    else {
      let hit = 0
      for (const bp of [SYS, n - 1]) {
        for (let i = bp; i > Math.max(-1, bp - LOOKBACK); i--) {
          if ((entries.get(i) ?? -1) > now) { hit = Math.max(hit, i + 1); break } // ★ 往回找最长的未过期前缀
        }
      }
      if (hit) entries.set(hit - 1, now + TTL) // 命中刷新 TTL
      for (const bp of [SYS, n - 1]) if (bp + 1 > hit) entries.set(bp, now + TTL)
      u = { read: sumTok(0, hit), write: sumTok(hit, n), input: 0 }
    }
    const cost = u.input * PRICE.input + u.write * PRICE.write + u.read * PRICE.read
    const ms = 300 + (u.input + u.write) * 0.2 + u.read * 0.02
    return { ...u, now, gap: k ? now - timeOf(k - 1) : 0, cost, ms }
  })
})
const tot = computed(() => {
  const c = calls.value
  const base = mode.value === 'system' ? SYS_TOTAL.reduce((a, b) => a + b, 0) : NB.reduce((a, n) => a + sumTok(0, n), 0)
  return { cost: c.reduce((a, x) => a + x.cost, 0), base, hits: c.filter((x) => x.read > 0).length, ms: c.reduce((a, x) => a + x.ms, 0) / c.length }
})
</script>

<style scoped>
.calls { display: flex; flex-direction: column; gap: 3px; }
.call { display: flex; align-items: center; gap: 8px; min-height: 0; padding: 2px 6px; border: 1px solid transparent; border-radius: var(--radius-sm); background: none; color: var(--text); }
.call.sel { border-color: var(--accent); background: var(--accent-soft); }
.t { width: 40px; flex-shrink: 0; font-size: 11px; color: var(--text-dim); text-align: left; }
.bar { flex: 1; display: flex; height: 14px; background: var(--bg); border-radius: 2px; overflow: hidden; }
.bar i { display: block; height: 100%; }
.rd { background: var(--left); }
.wr { background: var(--warn); }
.in { background: var(--text-dim); }
.cost { width: 48px; flex-shrink: 0; font-size: 11px; text-align: right; }
.detail { margin-top: 8px; font-size: 11px; color: var(--text-muted); line-height: 1.6; }
.detail.expired { color: var(--danger); }
.tip { font-size: 12px; color: var(--text-muted); }
</style>
