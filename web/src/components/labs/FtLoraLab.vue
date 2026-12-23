<!--
  LoRA 低秩补丁实验台 (对应 llm_finetune/methods/lora.py)。
  只讲一件事: 微调需要的 ΔW 本身就接近低秩, 所以用 r 很小的 B·A 去拟合它, 误差小、参数省;
  训练完 merge 回 W, 推理零开销。
  目标 ΔW* 由已知奇异值谱构造 (U·diag(s)·Vᵀ), 秩 r 的最优近似就是截断 SVD (Eckart–Young), 误差有闭式解。
-->
<template>
  <LabFrame
    title="LoRA — 微调要学的 ΔW 本来就低秩, 用两个低秩小矩阵 B·A 拟合它"
    sub="- 模拟什么: 把层宽缩放到 $d = 12$, 用截断奇异值分解展示两个窄矩阵乘积 $\Delta W = (\alpha/r)\cdot B\cdot A$ 对目标权重增量 $\Delta W^*$ 的最优逼近效果。
  同时联动换算真实大模型层宽 $d$ 下的可训参数占比 $2r/d$, 以及执行 merge 合并前后的推理计算差异。
- 图上是什么: 上排是矩阵元素热力图 (紫色为正、橙色为负, 颜色越深幅值越大), 下排是 $\Delta W^*$ 按降序排列的奇异值谱柱状图:
  - 训练态下从左到右依次为: 冻结基座 $W_0$、低秩因子 $B$ ($12\times r$) 与 $A$ ($r\times 12$)、近似增量 $\Delta W$ 以及目标增量 $\Delta W^*$。
  - 下方奇异值谱中, 高亮柱表示当前秩 $r$ 保留的主方向, 暗色柱表示被截断舍弃的残差分量。
- 可以做什么: 动手试三组对比:
  - 拖动「秩 r」与「ΔW* 谱衰减」滑杆 (衰减系数越小越接近低秩, 越大越接近满秩), 观察 $\Delta W$ 与 $\Delta W^*$ 的纹理接近程度。
  - 在训练态下悬停或点击 $\Delta W$ 的任意方格 (或聚焦后按方向键), 查看 $B$ 的对应行与 $A$ 的对应列如何内积生成该元素。
  - 切换顶部「训练态」与「merge」按钮, 或拖动「真实层宽 d」滑杆查看真实规模下的参数比例。
- 应该看到: 当谱衰减较快时, 仅取 $r = 2$ 或 $3$ 就能让重构相对误差降到 10% 以下 (显示为绿色); 谱趋于平坦时则需把 $r$ 拖到接近 12 才能还原。
  点击「merge」将旁路并入 $W^\prime$ 后, 右侧「推理时额外的矩阵乘法次数」直接从 2 降为 0。"
    module="llm_finetune/methods/lora.py"
    run="python -m llm_finetune.run_finetune.lora.train_lora"
    :challenge="{
      ask: '固定秩 $r = 2$ 不变, 依次将「ΔW* 谱衰减」拖至 0.95 (接近满秩) 和 0.40 (高度低秩)。\n两种谱结构下的重构相对误差相差多少? 这一对比说明 LoRA 成立的核心前提是什么?',
      answer: '结论: 在 $r = 2$ 下, 谱衰减取 0.40 时重构相对误差约为 16%, 取 0.95 时相对误差升至约 86%。\n这说明 LoRA 成立的核心前提是微调所需的目标增量 $\\Delta W^*$ 具有近似低秩结构 (奇异值谱快速衰减):\n- 最优低秩近似下界: 由 Eckart–Young 定理, 秩 $r$ 矩阵的最小 Frobenius 相对误差为 $\\sqrt{\\sum_{k &gt; r} s_k^2 \\,/\\, \\sum_{k=1}^{d} s_k^2}$, 取决于尾部被舍弃的奇异值能量占比。\n- 快速衰减谱 (0.40): 奇异值按 $0.4^k$ 指数衰减, 前 2 个主方向集中了绝大部分能量, 取 $r = 2$ 即可高精度逼近。\n- 平坦谱 (0.95): 12 个奇异值量级相近, 仅留前 2 个方向会丢失其余 10 个正交方向的能量, 误差高达 86%。\n边界: 常见下游微调任务的 $\\Delta W$ 内在秩很低, $d = 4096$ 时取 $r = 8$ 往往够用; 但若目标任务大幅偏离预训练分布 (如注入全新语种或领域知识), 增量趋向高秩, 就需增大 $r$ 或改用全参微调。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: !merged }" @click="merged = false">训练态: W₀ 与 B·A 分开</button>
        <button type="button" :class="{ active: merged }" @click="merged = true">merge: W′ = W₀ + (α/r)·B·A</button>
        <button type="button" @click="seed++">换一组矩阵</button>
      </div>
      <LabSlider v-model="r" label="秩 r" :min="1" :max="D" />
      <LabSlider v-model="decay" label="ΔW* 谱衰减" :min="0.3" :max="0.95" :step="0.05" :format="(v) => v.toFixed(2)" />
      <LabSlider v-model="logd" label="真实层宽 d (算参数用)" :min="9" :max="13" :format="(v) => String(2 ** v)" />
    </template>

    <div class="mats" @mouseleave="hov = null">
      <template v-for="(m, k) in shown" :key="m.name">
        <span v-if="m.op" class="op mono">{{ m.op }}</span>
        <figure class="mat">
          <!-- 只有 ΔW 可以选格子: 鼠标悬停、触屏点按、键盘方向键三种方式 -->
          <div
            class="cells hm" :style="{ gridTemplateColumns: `repeat(${m.data[0].length}, 12px)` }"
            :tabindex="m.name === 'ΔW' ? 0 : undefined" :role="m.name === 'ΔW' ? 'group' : undefined"
            :aria-label="m.name === 'ΔW' ? `ΔW 矩阵, 方向键选格子。${hovText}` : undefined"
            @focus="m.name === 'ΔW' && moveHov(0, 0)"
            @keydown.up.prevent="moveHov(-1, 0)" @keydown.down.prevent="moveHov(1, 0)"
            @keydown.left.prevent="moveHov(0, -1)" @keydown.right.prevent="moveHov(0, 1)"
          >
            <template v-for="(row, i) in m.data" :key="i">
              <span
                v-for="(v, j) in row" :key="j" class="px"
                :class="{ hl: isHl(m.name, i, j) }"
                :style="{ background: tint(v, m.max) }"
                @mouseenter="m.name === 'ΔW' && (hov = { i, j })"
                @click="m.name === 'ΔW' && (hov = { i, j })"
              />
            </template>
          </div>
          <figcaption class="mono">{{ m.name }} <i>{{ m.shape }}</i><br><em>{{ m.note }}</em></figcaption>
        </figure>
      </template>
    </div>
    <p v-if="!merged" class="lab-note" style="margin-top: 8px;">{{ hovText || '悬停或点 ΔW 的一格: 它等于 B 的那一行和 A 的那一列逐项相乘再求和, 再乘 α/r。' }}</p>
    <div class="spec">
      <span class="mono cap">ΔW* 的奇异值谱, 从大到小 (亮的是秩 r 保留的方向, 暗的是丢掉的)</span>
      <div class="bars">
        <i v-for="(s, k) in sv" :key="k" :class="{ keep: k < r }" :style="{ height: s * 100 + '%' }" :title="`s${k} = ${s.toFixed(3)}`" />
      </div>
    </div>

    <template #stats>
      <div class="kv"><span><Tex text="可训参数 $2dr$ (占全参 $d^2$ 的百分比)" /></span><b>{{ fmtNum(2 * dReal * r) }} ({{ (200 * r / dReal).toFixed(2) }}%)</b></div>
      <div class="kv"><span>重构相对误差 (ΔW 离 ΔW* 多远)</span><b :class="err < 0.1 ? 'good' : err > 0.3 ? 'bad' : ''">{{ (err * 100).toFixed(1) }}%</b></div>
      <div class="kv"><span><Tex text="缩放 $\alpha/r$ ($\alpha = 16$ 固定)" /></span><b>{{ (alpha / r).toFixed(2) }}</b></div>
      <div class="kv"><span>推理时额外的矩阵乘法次数</span><b :class="merged ? 'good' : ''">{{ merged ? 0 : 2 }}</b></div>
      <div class="lab-note">
        <p v-if="merged">
          merge 后 <Tex text="$W^\prime = W_0 + (\alpha/r)\cdot B\cdot A$" /> 还原为单个普通 Linear 层, 推理无额外矩阵开销。
          对同一输入 x, 「分开算」与「merge 后算」的最大输出差 <Tex text="$\max|\Delta y|$" /> = {{ mergeDiff.toExponential(1) }}, 仅来自浮点舍入。
        </p>
        <ul v-else class="pts">
          <li><b>训练双路前向:</b> <Tex text="计算 $y = W_0x + (\alpha/r)\cdot B(Ax)$, 旁路先经 $A$ 降维到 $r$ 维、再经 $B$ 升维回 $d$ 维, 单层多做 2 次小矩阵乘法。" /></li>
          <li><b>缩放系数 <Tex text="$\alpha/r$" />:</b> <Tex text="当秩 $r$ 增大时自动缩小单个秩一分量的权重, 稳定初始激活与梯度幅度, 避免每次调 $r$ 都重搜学习率。" /></li>
        </ul>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { clamp, fmtNum, mulberry32, randn, range } from '@/utils/labmath.js'

const D = 12
const alpha = 16          // 与 LoRALinear 的默认值相同。ΔW 固定时改 α 只会让 B 反向缩放, 图不变, 所以不做成滑杆
const r = ref(2), decay = ref(0.55), logd = ref(12), seed = ref(1)
const merged = ref(false)
const hov = ref(null)
const dReal = computed(() => 2 ** logd.value)

// 随机正交基: 高斯向量做 Gram-Schmidt。cols[k] 是第 k 个单位向量
const orthoBasis = (rand) => {
  const cols = []
  for (let k = 0; k < D; k++) {
    let v = range(D).map(() => randn(rand))
    for (const u of cols) { const p = dot(u, v); v = v.map((x, i) => x - p * u[i]) }
    const n = Math.hypot(...v)
    cols.push(v.map((x) => x / n))
  }
  return cols
}
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0)

const base = computed(() => {
  const rand = mulberry32(seed.value * 7919)
  return { U: orthoBasis(rand), V: orthoBasis(rand), W0: range(D).map(() => range(D).map(() => randn(rand) * 0.5)) }
})
const sv = computed(() => range(D).map((k) => decay.value ** k))

// 取前 n 个奇异分量求和: Σ s_k · u_k v_kᵀ
const lowRank = (n) => range(D).map((i) => range(D).map((j) =>
  range(n).reduce((s, k) => s + sv.value[k] * base.value.U[k][i] * base.value.V[k][j], 0)))

const target = computed(() => lowRank(D))
const delta = computed(() => lowRank(r.value))            // ★ 秩 r 的最优近似 = 截断 SVD
// 写成 LoRA 的参数形式: ΔW = (α/r)·B·A, 取 A = V_rᵀ, B = U_r·S_r·(r/α)
const A = computed(() => range(r.value).map((k) => base.value.V[k]))
const B = computed(() => range(D).map((i) => range(r.value).map((k) => base.value.U[k][i] * sv.value[k] * r.value / alpha)))
// 闭式误差: sqrt(丢掉的 s² / 全部 s²), 与逐元素相减算出来的 Frobenius 误差一致
const err = computed(() => Math.sqrt(sv.value.slice(r.value).reduce((s, x) => s + x * x, 0) / sv.value.reduce((s, x) => s + x * x, 0)))

const Wm = computed(() => base.value.W0.map((row, i) => row.map((w, j) => w + delta.value[i][j])))
const mergeDiff = computed(() => {
  const x = range(D).map((i) => Math.sin(i + 1)), s = alpha / r.value
  const Ax = A.value.map((a) => dot(a, x))
  const y1 = base.value.W0.map((w, i) => dot(w, x) + s * dot(B.value[i], Ax))
  const y2 = Wm.value.map((w) => dot(w, x))
  return Math.max(...y1.map((v, i) => Math.abs(v - y2[i])))
})

const mk = (name, data, note, op = '') => ({
  name, data, note, op, shape: `${data.length}×${data[0].length}`, max: Math.max(...data.flat().map(Math.abs), 1e-9),
})
const shown = computed(() => (merged.value
  ? [mk('W′', Wm.value, '一个普通矩阵, 补丁消失'), mk('ΔW*', target.value, '想学到的更新', '　')]
  : [
    mk('W₀', base.value.W0, '冻结, 不更新'), mk('B', B.value, '可训 (训练后; 起点全零)', '+'), mk('A', A.value, '可训 (训练后; 起点随机)', '×'),
    mk('ΔW', delta.value.map((row) => row.slice()), '(α/r)·B·A', '='), mk('ΔW*', target.value, '想学到的更新', '≈'),
  ]))

// 悬停 ΔW[i][j] → 高亮 B 的第 i 行、A 的第 j 列
const isHl = (name, i, j) => {
  const h = hov.value
  if (!h) return false
  return (name === 'ΔW' && i === h.i && j === h.j) || (name === 'B' && i === h.i) || (name === 'A' && j === h.j)
}
const moveHov = (di, dj) => {
  const h = hov.value ?? { i: 0, j: 0 }
  hov.value = { i: clamp(h.i + di, 0, D - 1), j: clamp(h.j + dj, 0, D - 1) }
}
const hovText = computed(() => {
  const h = hov.value
  if (!h || merged.value) return ''
  const terms = range(r.value).map((k) => B.value[h.i][k] * A.value[k][h.j])
  return `ΔW[${h.i}][${h.j}] = (α/r) · Σ B[${h.i}][k]·A[k][${h.j}] = ${(alpha / r.value).toFixed(2)} × ${terms.reduce((s, x) => s + x, 0).toFixed(4)} = ${delta.value[h.i][h.j].toFixed(3)}`
})
const tint = (v, max) => `color-mix(in srgb, var(${v >= 0 ? '--accent' : '--right'}) ${Math.round(Math.abs(v) / max * 100)}%, transparent)`
</script>

<style scoped>
.mats { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.mat { margin: 0; }
.hm { gap: 1px; width: max-content; }
.px { width: 12px; height: 12px; border-radius: 1px; outline: 1px solid color-mix(in srgb, var(--border) 60%, transparent); outline-offset: -1px; }
.px.hl { outline: 2px solid var(--warn); outline-offset: -1px; }
.hm:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.op { font-size: 18px; color: var(--text-muted); }
figcaption { font-size: 11px; color: var(--text); margin-top: 4px; line-height: 1.4; }
figcaption i { color: var(--text-dim); font-style: normal; }
figcaption em { color: var(--text-dim); font-style: normal; font-size: 10px; }
.spec { margin-top: 14px; }
.cap { font-size: 11px; color: var(--text-dim); }
.bars { display: flex; align-items: flex-end; gap: 3px; height: 48px; margin-top: 4px; max-width: 260px; }
.bars i { flex: 1; background: var(--border-strong); border-radius: 1px; min-height: 1px; }
.bars i.keep { background: var(--accent); }
</style>
