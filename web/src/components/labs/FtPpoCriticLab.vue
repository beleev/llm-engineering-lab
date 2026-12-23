<!--
  PPO vs GRPO: 同样每步 256 条回复, 预算怎么花。
  只讲一件事: GRPO 把 256 条分成 32 题 × 8 条, 组内全对/全错时 A ≡ 0, 整组不产生梯度; PPO 一题一采, 256 道题都有信号。
  格子里的 0/1 奖励是前端按随机难度抽的示意 (可以点格子改); 下方表格来自
  python -m llm_finetune.run_finetune.ppo.train_ppo 的结果表 (与 run_finetune/ppo/README.md 一致), 不随格子变化。
-->
<template>
  <LabFrame
    title="PPO vs GRPO — 同样 256 条回复, baseline 用组均值还是 critic"
    sub="- 模拟什么: 固定单步 256 条在线采样的算力预算, 对比 GRPO「32 题 × 每题 8 条 + 组均值基线」与 PPO「256 题 × 每题 1 条 + critic 基线」的有效样本利用率, 并对照底部 train_ppo.py 的真实留出集结果。
- 图上是什么: 上方是 256 个采样回复示意方格 (绿色为答对得 1 分, 灰色为答错得 0 分), 下方是固定实测对比表:
  - GRPO 视图: 每行 8 格对应同一道题的 8 次采样, 行尾标出组均值 $\mu$; 整行全对或全错时变暗并标为 A≡0 (整组 8 条均无梯度)。
  - PPO 视图: 256 格对应 256 道不同题目, 经全批优势白化后只要整批不全同分, 每条回复都有非零梯度。
- 可以做什么: 动手对比有效梯度条数:
  - 点击顶部三个「baseline 来源」按钮, 在 GRPO、标准 PPO 与冻结 critic 的 PPO 之间切换。
  - 点击任意小方格 (或聚焦后用方向键移动并按回车) 翻转单条回复的对错, 或点「换一批」重新抽样。
- 应该看到: GRPO 模式下总有若干行因全错或全对变暗 (右侧「有梯度的回复」不足 256 条); 切到 PPO 模式后全部 256 格均保持有效激活。
  对照底部实测表可见, 把 critic 完全冻结后 PPO 的留出集 pass@1 (0.389) 与正常训练 critic 的 PPO (0.381) 基本一致。"
    module="llm_finetune/methods/ppo.py"
    run="python -m llm_finetune.run_finetune.ppo.train_ppo"
    :challenge="{
      ask: '对照上方默认方格与下方实测表回答:\n1. 默认批次在 GRPO 模式下有几道题触发 A≡0 (损失了多少条采样)? 切换到 PPO 模式后还剩多少条丧失梯度?\n2. 实测表中冻结 critic 的 PPO (0.389) 与正常 PPO (0.381) 持平, 那么它们比 GRPO (0.287) 高出的约 0.09 增益主要来自哪里?',
      answer: '结论: 默认批次下 GRPO 有 9 道题触发 A≡0 (损失 72 条采样), 切到 PPO 后 0 条丧失梯度; 高出的约 0.09 增益主要来自单题单采带来的题面覆盖度与样本利用率提升, 而非 critic 估值。\n- 组内零方差损耗: GRPO 同题 8 次采样全对或全错时 $r - \\mu \\equiv 0$, 整组采样不产生梯度; PPO 对全批 256 条做白化, 只要全批不全同分就全部保留有效梯度。\n- 冻结 critic 消融: 冻结 critic ($V \\approx 0$) 时 PPO 退化为带全局批均值基线的 REINFORCE, 在 0/1 奖励下仍拿到了 0.389 的 pass@1。\n- critic 在短程小模型上的代价: 60 步训练下正常 critic 的 $V(s_0)$ 仅解释了 2.5% 的回报方差 (远低于 GRPO 组均值的 36.5%), 却让可训参数与训练耗时双双翻倍。',
    }"
  >
    <template #controls>
      <div class="row">
        <span class="lbl">baseline 来源:</span>
        <button v-for="m in METHODS" :key="m.id" type="button" :class="{ active: mode === m.id }" @click="mode = m.id">{{ m.name }}</button>
        <button type="button" @click="reseed">换一批</button>
      </div>
    </template>

    <div class="grid" :class="{ grouped: mode === 'grpo' }" role="group" aria-label="256 条回复的对错, 方向键移动, 回车翻转">
      <!-- ★ 整张表只占一个 Tab 位: 当前行可聚焦, 方向键在行内和行间移动 -->
      <div
        v-for="(row, g) in cells" :key="g" :ref="(el) => { rowEls[g] = el }"
        class="grow" :class="{ dead: mode === 'grpo' && row.dead }"
        :tabindex="g === cur.g ? 0 : -1" role="group"
        :aria-label="`第 ${g + 1} 行: 8 条里对 ${row.n} 条; 光标在第 ${cur.i + 1} 条, ${row.r[cur.i] ? '对' : '错'}`"
        @keydown.left.prevent="move(0, -1)" @keydown.right.prevent="move(0, 1)"
        @keydown.up.prevent="move(-1, 0)" @keydown.down.prevent="move(1, 0)"
        @keydown.enter.prevent="flip(cur.g, cur.i)" @keydown.space.prevent="flip(cur.g, cur.i)"
      >
        <button
          v-for="(c, i) in row.r" :key="i" type="button" tabindex="-1" class="cell rc"
          :class="{ ok: c, cur: g === cur.g && i === cur.i }"
          :aria-label="`第 ${g * G + i + 1} 条: ${c ? '对' : '错'}, 点击翻转`" @click="tap(g, i)"
        />
        <span v-if="mode === 'grpo'" class="gl mono">{{ row.dead ? 'A≡0' : 'μ=' + row.mu.toFixed(2) }}</span>
      </div>
    </div>

    <p class="tcap">train_ppo.py 留出集实测 (不随上面的格子变化; SFT 起点 pass@1 0.186)</p>
    <table class="res mono">
      <thead><tr><th /><th>pass@1</th><th>训练奖励 前 10 步 → 后 10 步</th><th>baseline 解释的回报方差</th><th>常驻 / 要训参数</th><th>60 步耗时</th></tr></thead>
      <tbody>
        <tr v-for="m in METHODS" :key="m.id" :class="{ sel: mode === m.id }">
          <td>{{ m.name }}</td><td>{{ m.pass1.toFixed(3) }}</td><td>{{ m.first.toFixed(3) }} → {{ m.last.toFixed(3) }}</td>
          <td>{{ m.ev.toFixed(3) }}</td><td>{{ m.params.toLocaleString() }} / {{ m.train.toLocaleString() }}</td><td>{{ m.sec }}</td>
        </tr>
      </tbody>
    </table>

    <template #stats>
      <div class="kv"><span>有梯度的回复 (本批示意, 没被浪费的)</span><b :class="st.live < 256 * 0.8 ? 'bad' : 'good'">{{ st.live }} / 256</b></div>
      <div class="kv"><span>整组全对或全错的题 (GRPO 下 A≡0)</span><b>{{ st.dead }} / {{ NQ }}</b></div>
      <div class="kv"><span>本批平均奖励 (256 格的均值)</span><b>{{ st.mean.toFixed(3) }}</b></div>
      <p class="lab-note">{{ cur_m.note }}</p>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, nextTick, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import { clamp, mulberry32, range, sum } from '@/utils/labmath.js'

const G = 8, NQ = 32
// 来自 train_ppo.py 结果表 (每步 256 条, 60 步, 留出集); 耗时两次实测有波动, 取 readme 的数
const METHODS = [
  { id: 'grpo', name: 'GRPO (32 题 × 8)', pass1: 0.287, ev: 0.365, first: 0.205, last: 0.295, params: 99648, train: 99648, sec: '6.1 s',
    note: 'baseline = 同题 8 条的均值, 无需额外网络。组内全对或全错时 A 全为 0, 整组 8 条采样不产生梯度。' },
  { id: 'ppo', name: 'PPO (256 题 × 1)', pass1: 0.381, ev: 0.025, first: 0.2, last: 0.356, params: 299008, train: 199360, sec: '11.8 s',
    note: 'baseline = critic 的 V(s_0)。常驻 policy + ref + critic 三份, 要训两份。V(s_0) 只解释 2.5% 的回报方差, 几乎是个常数。' },
  { id: 'frozen', name: 'PPO, critic 冻结 (lr=0)', pass1: 0.389, ev: 0.004, first: 0.204, last: 0.357, params: 299008, train: 199360, sec: '12.0 s',
    note: 'critic 一步没学, pass@1 和正常 PPO 在噪声内。高出 GRPO 的那截来自一题一采, 不是 critic。(lr=0 时梯度照算, 参数照记。)' },
]
const mode = ref('grpo'), seed = ref(1)
const cur_m = computed(() => METHODS.find((x) => x.id === mode.value))

// 示意: 每道题的通过率 p 偏低且不均 (训练奖励约 0.2–0.36), 抽 0/1 奖励
const draw = (s) => {
  const rand = mulberry32(s * 4099)
  return range(NQ).map(() => { const p = 0.7 * rand() ** 2; return range(G).map(() => +(rand() < p)) })
}
const R = ref(draw(1))
const reseed = () => { seed.value++; R.value = draw(seed.value) }
const flip = (g, i) => { R.value = R.value.map((row, k) => (k === g ? row.map((c, j) => (j === i ? 1 - c : c)) : row)) }

// 键盘光标: 方向键改 (行, 列), 焦点跟着行走
const cur = ref({ g: 0, i: 0 })
const rowEls = []
const tap = (g, i) => { cur.value = { g, i }; flip(g, i) }
const move = (dg, di) => {
  cur.value = { g: clamp(cur.value.g + dg, 0, NQ - 1), i: clamp(cur.value.i + di, 0, G - 1) }
  nextTick(() => rowEls[cur.value.g]?.focus())
}

const cells = computed(() => R.value.map((r) => {
  const n = sum(r)
  return { r, n, mu: n / G, dead: r.every((c) => c === r[0]) }   // ★ 组内奖励全相同 → r − μ ≡ 0
}))
const st = computed(() => {
  const all = R.value.flat(), dead = cells.value.filter((c) => c.dead).length
  // PPO: 批内白化后, 只要整批不全相同, 每条都有非零 A
  const live = mode.value === 'grpo' ? (NQ - dead) * G : all.every((c) => c === all[0]) ? 0 : all.length
  return { live, dead, mean: sum(all) / all.length }
})
</script>

<style scoped>
.lbl { font-size: 12px; color: var(--text-muted); }
.grid { display: flex; flex-direction: column; gap: 2px; width: max-content; }
.grid.grouped { gap: 4px; }
.grow { display: flex; gap: 2px; align-items: center; }
.grow:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.grow:focus-visible .rc.cur { outline: 2px solid var(--text); outline-offset: 0; }
.grow.dead .rc { opacity: 0.3; }
.rc { min-width: 0; min-height: 0; width: 18px; height: 14px; padding: 0; cursor: pointer; }
.gl { font-size: 10px; color: var(--text-dim); margin-left: 6px; width: 44px; }
.grow.dead .gl { color: var(--danger); }
.tcap { margin: 14px 0 4px; font-size: 12px; color: var(--text); }
.res { border-collapse: collapse; font-size: 11px; min-width: 520px; }
.res th { font-size: 10.5px; color: var(--text-dim); font-weight: 400; text-align: right; padding: 3px 6px; }
.res td { padding: 3px 6px; text-align: right; color: var(--text-muted); border-top: 1px solid var(--border); }
.res td:first-child, .res th:first-child { text-align: left; }
.res tr.sel td { background: var(--bg-elev); color: var(--text); }
</style>
