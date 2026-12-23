<!--
  张量并行切法 (对应 llm_train/m03_tensor_parallel)。
  只讲一件事: Y = GeLU(X·A)·B, A 列切 + B 行切时, 中间不需要任何通信, 只在最后 all-reduce 一次。
  两张卡上的每个小矩阵都是真算出来的, Δ 是和不切分的 dense 结果逐元素比出来的。
-->
<template>
  <LabFrame
    title="张量并行 — 一层矩阵切给两张卡, 通信到底该插在哪?"
    sub="- 模拟什么: 用两张卡真实计算两层 MLP $Y = \mathrm{GeLU}(X \cdot A) \cdot B$ ($X$ 为 2×4, $A$ 为 4×8, $B$ 为 8×4), 逐元素比对不同切分组合与单卡完整计算的数值误差。
  自由组合矩阵按行/按列切分与三个候选同步点, 验证哪一套切法既能让误差为 0 又使跨卡通信最少。
- 图上是什么: 从上到下依次展示 X、X·A、GeLU、·B 与 Y 五个计算阶段:
  - 卡 0 / 卡 1 小矩阵: 每个色块代表一个元素 (蓝色为正、红色为负), 右侧文字标注该阶段处于「完整」、「一段列」还是「部分和」状态。
  - 虚线同步点按钮 ①②③: 点击可在该位置插入或取消集合通信 (按当前状态自动匹配 all-gather 或 all-reduce)。
  - 维度冲突提示: 若上下游矩阵形状无法直接相乘, 该阶段边框会显示为红色并提示需要先补哪种通信。
- 可以做什么: 动手试三件事:
  - 切换第一层权重 A 与第二层权重 B 各自按列切还是按行切 (共 4 种切法组合)。
  - 点击图中的同步点 ①、②、③ 插入或移除通信, 尝试用最少的通信次数让右侧「与 dense 的 max|Δ|」降为 0。
  - 故意在「完整」状态的阶段后开启同步点, 观察多余通信如何显示为黄色并推高发送量。
- 应该看到: 当选择「A 按列切 + B 按行切」且只打开末尾同步点 ③ 时, 误差 $\max|\Delta| = 0$, 全程只需 1 次通信、单卡发送量仅为 $1.00\times$。
  若把 A 改成按行切, 就必须在进入 GeLU 前的同步点 ① 先做一次 all-reduce, 而且此处中间激活宽度翻倍, 单卡发送量会明显增加。"
    module="llm_train/m03"
    run="python -m llm_train.m03_tensor_parallel.demo"
    :challenge="{
      ask: '把第一层权重 A 设为「按行切」、第二层权重 B 设为「按列切」。\n为什么不能像 Megatron 切法那样跳过同步点 ①, 让两张卡先各自过完 GeLU、留到最后再同步?',
      answer: '结论: 因为 GeLU 是非线性函数, $\\mathrm{GeLU}(a + b) \\ne \\mathrm{GeLU}(a) + \\mathrm{GeLU}(b)$, 部分和不能直接送进非线性激活函数。\n对比两种切法:\n- A 按行切分时: 卡 0 只拿 A 的前 4 行乘 X 的前 4 列, 算出的 $2\\times 8$ 矩阵每个元素都只是一半输入维度的「部分和」。\n  此时如果不开同步点 ① 直接过 GeLU, 非线性失真就无法在后面靠加法或拼接恢复, 右侧 $\\max|\\Delta|$ 会显著大于 0、结论显示「数值错了」。\n  打开同步点 ① 虽然能算对, 但同步点 ① 位于升维后的宽中间激活上 (本例宽 2 倍, 标准 Transformer FFN 宽 4 倍), 通信数据量很大。\n- A 按列切分时: 卡 0 拿完整的 X 乘 A 的前 4 列, 直接得到前 4 列的精确值 (「一段列」而非部分和)。\n  逐元素 GeLU 在本地算完依然精确, 接着乘按行切分的 B 前 4 行才首次产生部分和, 只在已降回窄维度的末尾同步点 ③ 做一次 all-reduce 就能让误差归 0。',
    }"
  >
    <template #controls>
      <div class="row">
        <span class="lbl">A [d×4d]:</span>
        <button type="button" :class="{ active: splitA === 'col' }" @click="splitA = 'col'">按列切 (切输出维)</button>
        <button type="button" :class="{ active: splitA === 'row' }" @click="splitA = 'row'">按行切 (切输入维)</button>
      </div>
      <div class="row">
        <span class="lbl">B [4d×d]:</span>
        <button type="button" :class="{ active: splitB === 'col' }" @click="splitB = 'col'">按列切</button>
        <button type="button" :class="{ active: splitB === 'row' }" @click="splitB = 'row'">按行切</button>
        <button type="button" @click="seed++">换一组数</button>
        <button type="button" @click="sync = [false, false, false]">清空同步点</button>
      </div>
    </template>

    <div class="flow">
      <template v-for="(s, i) in run.stages" :key="i">
        <button
          v-if="s.slot !== undefined" type="button" class="sync" :class="{ active: sync[s.slot], waste: s.waste }"
          :aria-pressed="sync[s.slot]" @click="sync[s.slot] = !sync[s.slot]"
        >
          同步点 {{ '①②③'[s.slot] }} · {{ sync[s.slot] ? s.op : '点击插入通信' }}
        </button>
        <div v-else class="stage" :class="{ bad: s.invalid }">
          <span class="name mono">{{ s.name }}</span>
          <div v-if="!s.invalid" class="ranks">
            <div v-for="(m, r) in s.t" :key="r" class="rank">
              <span class="rk mono">卡{{ r }}</span>
              <div class="mat" :style="{ gridTemplateColumns: `repeat(${m[0].length}, 12px)` }">
                <i v-for="(v, j) in m.flat()" :key="j" :style="{ background: heat(Math.abs(v) / s.max, v >= 0 ? 'var(--accent)' : 'var(--right)') }" :title="v.toFixed(3)" />
              </div>
            </div>
          </div>
          <span class="kind">{{ s.invalid || kindText[s.kind] }}</span>
        </div>
      </template>
    </div>

    <template #stats>
      <div class="kv"><span><Tex text="与 dense (不切分, 单卡算) 的 $\max|\Delta|$, 0 才算对" /></span><b :class="run.ok ? 'good' : 'bad'">{{ run.delta === null ? '—' : run.delta < 1e-12 ? '0' : run.delta.toFixed(3) }}</b></div>
      <div class="kv"><span>结论</span><b :class="run.ok ? 'good' : 'bad'" class="verdict">{{ run.verdict }}</b></div>
      <div class="kv"><span>通信次数 (生效的同步点)</span><b :class="{ good: run.ok && run.calls === 1 }">{{ run.calls }}</b></div>
      <div class="kv"><span><Tex text="每卡发送量 (以 $X$ 的大小为 1)" /></span><b :class="{ good: run.ok && run.vol <= 1 }">{{ run.vol.toFixed(2) }}×</b></div>
      <div class="lab-note">
        <p>每个阶段右侧的状态决定了该处需要哪种集合通信原语:</p>
        <ul class="pts">
          <li><b>完整:</b> 每张卡已有完整张量, 无需通信; 在此处开启同步属于冗余通信, 按钮会显示为黄色。</li>
          <li><b>一段列:</b> 每张卡只持有一部分列分片, 需要 all-gather 拼接成完整张量。</li>
          <li><b>部分和:</b> 形状已完整但数值只是局部内积贡献, 需要 all-reduce 跨卡相加得到总和。</li>
        </ul>
        <p>
          <Tex text="通信量折算: $N$ 张卡下一次 all-reduce 单卡发送 $2(N-1)/N \cdot \text{size}$, 一次 all-gather 单卡发送 $(N-1)/N \cdot \text{size}$。" />
        </p>
        <p>升维中间激活的通道宽度通常是输入 $X$ 的 4 倍 (上图简化画成 2 倍), 因此避开中间激活同步能大幅节省带宽。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import { heat, mulberry32, randn, range } from '@/utils/labmath.js'

const N = 2, T = 2, D = 4, HID = 8
const splitA = ref('col'), splitB = ref('row'), seed = ref(1)
// 默认一个同步点都没开: 通信插在哪, 留给读者自己试
const sync = ref([false, false, false])
const kindText = { full: '完整 (每卡一份)', shard: '一段列 (拼起来才完整)', partial: '部分和 (加起来才对)' }

const matmul = (a, b) => a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)))
const erf = (x) => { // Abramowitz-Stegun 7.1.26, 误差 < 1.5e-7, 足够画图; dense 和 TP 用同一个函数所以 Δ 仍可精确到 0
  const t = 1 / (1 + 0.3275911 * Math.abs(x))
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)
  return x >= 0 ? y : -y
}
const gelu = (m) => m.map((row) => row.map((v) => 0.5 * v * (1 + erf(v / Math.SQRT2))))
const cols = (m, lo, hi) => m.map((row) => row.slice(lo, hi))
const part = (w, r) => [(w / N) * r, (w / N) * (r + 1)]

// 线性层的两种切法: 每张卡只用自己手里的东西去算, 不偷看别的卡
const linear = (st, Wm, split) => {
  const wIn = Wm.length, wOut = Wm[0].length
  if (split === 'col') {
    if (st.kind === 'shard') return { invalid: '形状对不上: 列切的权重要吃完整输入, 但每卡只有一段列 → 先 all-gather' }
    return { kind: 'shard', t: range(N).map((r) => matmul(st.t[r], cols(Wm, ...part(wOut, r)))) }
  }
  return { // 行切: 卡 r 只有 W 的第 r 段行, 所以只吃输入的第 r 段列
    kind: 'partial',
    t: range(N).map((r) => matmul(st.kind === 'shard' ? st.t[r] : cols(st.t[r], ...part(wIn, r)), Wm.slice(...part(wIn, r)))),
  }
}

const run = computed(() => {
  const rand = mulberry32(seed.value * 97)
  const mk = (a, b, s) => range(a).map(() => range(b).map(() => randn(rand) * s))
  const X = mk(T, D, 1), A = mk(D, HID, 0.7), B = mk(HID, D, 0.7)
  const dense = matmul(gelu(matmul(X, A)), B)

  const stages = []
  let st = { kind: 'full', t: range(N).map(() => X) }, calls = 0, vol = 0
  let dead = false // 形状已经对不上之后, 后面的阶段不再重复报错
  const push = (name) => !dead && (dead = !!st.invalid, stages.push({ name, ...st, max: st.t ? Math.max(1e-9, ...st.t.flat(2).map(Math.abs)) : 1 }))
  const doSync = (slot) => {
    const size = st.t ? st.t[0].length * (st.kind === 'shard' ? st.t[0][0].length * N : st.t[0][0].length) : 0
    const op = st.kind === 'shard' ? 'all-gather (拼)' : st.kind === 'partial' ? 'all-reduce (加)' : '多余: 已经是完整的';
    stages.push({ slot, op, waste: sync.value[slot] && st.kind === 'full' })
    if (!sync.value[slot] || st.invalid) return
    calls++
    if (st.kind === 'shard') { vol += ((N - 1) / N) * size; const full = st.t[0].map((_, i) => st.t.flatMap((m) => m[i])); st = { kind: 'full', t: range(N).map(() => full) } }
    else { // ★ 对已经完整的张量再同步 (按 mean) 数值不变, 但通信照样花钱 → 标成"多余"
      vol += (2 * (N - 1) / N) * size
      const total = st.t[0].map((row, i) => row.map((_, j) => st.t.reduce((s, m) => s + m[i][j], 0) / (st.kind === 'full' ? N : 1)))
      st = { kind: 'full', t: range(N).map(() => total) }
    }
  }
  const step = (name, fn) => { if (!st.invalid) st = fn(st); push(name) }

  push('X')
  step(`X·A (${splitA.value === 'col' ? '列切' : '行切'})`, (s) => linear(s, A, splitA.value))
  doSync(0)
  step('GeLU', (s) => ({ ...s, t: s.t.map(gelu) }))
  doSync(1)
  step(`·B (${splitB.value === 'col' ? '列切' : '行切'})`, (s) => linear(s, B, splitB.value))
  doSync(2)
  push('Y')

  const done = !st.invalid && st.kind === 'full'
  const delta = done ? Math.max(...st.t[0].flatMap((row, i) => row.map((v, j) => Math.abs(v - dense[i][j])))) : null
  const ok = done && delta < 1e-12
  const verdict = st.invalid ? '形状对不上' : !done ? (st.kind === 'shard' ? '还差一次 all-gather' : '还差一次 all-reduce') : ok ? (calls === 1 ? '正确, 且通信最少' : '正确, 但通信偏多') : '数值错了'
  return { stages, calls, vol: vol / (T * D), delta, ok, verdict }
})
</script>

<style scoped>
.lbl { font-size: 12px; color: var(--text-muted); min-width: 64px; }
.flow { display: flex; flex-direction: column; gap: 6px; }
.stage { display: grid; grid-template-columns: 92px 1fr; gap: 4px 12px; align-items: center; padding: 8px 10px; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-elev); }
.stage.bad { border-color: var(--danger); }
.stage.bad .kind { color: var(--danger); }
.name { font-size: 12px; color: var(--text); }
.ranks { display: flex; flex-wrap: wrap; gap: 14px; }
.rank { display: flex; align-items: center; gap: 6px; }
.rk { font-size: 10px; color: var(--text-dim); }
.mat { display: grid; gap: 2px; }
.mat i { width: 12px; height: 12px; border-radius: 2px; border: 1px solid var(--border); }
.kind { grid-column: 2; font-size: 11px; color: var(--text-dim); }
.sync { align-self: flex-start; margin-left: 24px; font-size: 12px; border-style: dashed; }
.sync.active { border-style: solid; }
.sync.waste { border-color: var(--warn); color: var(--warn); }
.verdict { font-size: 13px !important; }
</style>
