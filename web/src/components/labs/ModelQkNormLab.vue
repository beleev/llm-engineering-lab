<!--
  QK-Norm 实验台 (对应 llm_models/layers/core/attention.py:GroupedQueryAttention 的 qk_norm 开关)。
  只讲一件事: logit = q·k/√d 随 ‖q‖‖k‖ 二次增长, softmax 会塌成 one-hot、梯度消失; 对 q/k 各做一次 RMSNorm 就把 logit 钉死在 ±g²√d 以内。
-->
<template>
  <LabFrame
    title="QK-Norm — 用逐头归一化锁住注意力打分上界"
    sub="- 模拟什么: 对比关闭与开启 QK-Norm 时, 查询向量 $q$ 与键向量 $k$ 的范数膨胀怎样影响单头因果注意力打分 $\text{logit} = q \cdot k / \sqrt{d}$、softmax 概率分布与反向梯度通过率。
  对应 llm_models/layers/core/attention.py 中的 qk_norm 开关 (本实验台取 $T = 8$、$d = 16$)。
- 图上是什么: 左右并排展示单头注意力矩阵与单行打分明细:
  - 左侧热力图: $8 \times 8$ 的因果注意力概率网格, 行为 query、列为 key, 颜色越深表示概率越大; 右上三角被因果 mask 屏蔽。
  - 右侧柱状图: 当前选中 query 对各可见 key 的计算明细, 柱顶数字是原始 logit, 柱高是经过 softmax 后的概率。
- 可以做什么: 动手试三件事:
  - 先保持「无 QK-Norm」, 把「q、k 范数倍率」从 1 拖到 4, 观察热力图和右侧读数的变化。
  - 切换到「QK-Norm」, 再次拖动「q、k 范数倍率」, 再拖动新出现的「可学增益 g」滑杆。
  - 点击左图左侧的 q0 至 q7 按钮, 切换右侧柱状图查看的目标 query 行; 或点「换一组 q / k」重抽随机向量。
- 应该看到: 关闭 QK-Norm 时把范数倍率拉大 4 倍, 右侧「最大 |logit|」按平方放大 16 倍, 热力图退化为每行只剩单格深色,「梯度通过率 $1 - \sum p^2$」逼近 0 (进入 softmax 饱和区)。
  开启 QK-Norm 后再拖范数倍率, 图形与读数纹丝不动: RMSNorm 已经消掉了输入范数倍率, 最大打分严格受限于理论上界 $g^2 \sqrt{d}$, 只有调节可学增益 $g$ 才会受控地改变分布尖锐度。"
    module="llm_models/layers/core/attention.py"
    run="python -m llm_models.run_models.foundation.attention.train_attention"
    :challenge="{
      ask: '保持关闭 QK-Norm, 把「q、k 范数倍率」从 1 拖到 4。\n最大 logit 幅值会变成原来的几倍? softmax 的「梯度通过率」会怎样变化?',
      answer: '结论: 最大 logit 变成原来的 16 倍 (从约 2 涨到约 31), softmax 梯度通过率从约 0.79 骤降到约 0.008。\n原因分三层:\n- 平方级放大: $q$ 与 $k$ 各自放大 4 倍时, 点积 $q \\cdot k$ 放大 $4 \\times 4 = 16$ 倍, 不同位置的打分差距急剧拉大, softmax 输出坍缩成近似 one-hot 分布。\n- 反向梯度截断: softmax 的雅可比矩阵为 $\\mathrm{diag}(p) - pp^\\top$; 当概率向量 $p$ 退化为 one-hot 时该矩阵元素全部趋近 0, 上游梯度左乘它之后几乎全被截断, 这个头的 Q/K 投影权重难以继续更新。\n- 低精度溢出隐患: 过大的未归一化 logit 在 bf16 或 fp16 下求指数还容易直接数值上溢。\n开启 QK-Norm 后, $q$ 和 $k$ 先被归一化到均方根为 1 再乘可学习增益 $g$, 打分变为 $\\text{logit} = g^2 \\cdot \\sqrt{d} \\cdot \\cos\\theta$, 严格落在理论上界 $g^2\\sqrt{d}$ 以内, 同时仍允许模型通过训练 $g$ 调节注意力锐度。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: !qkNorm }" @click="qkNorm = false">无 QK-Norm</button>
        <button type="button" :class="{ active: qkNorm }" @click="qkNorm = true">QK-Norm (q、k 各过一次 RMSNorm)</button>
        <button type="button" @click="seed++">换一组 q / k</button>
      </div>
      <LabSlider v-model="scale" label="q、k 范数倍率 (模拟训练中范数长大)" :min="0.5" :max="6" :step="0.1" unit="×" :format="(t) => t.toFixed(1)" />
      <LabSlider v-if="qkNorm" v-model="gain" label="可学增益 g (RMSNorm 之后乘的系数)" :min="0.5" :max="2" :step="0.05" :format="(t) => t.toFixed(2)" />
    </template>

    <div class="wrap">
      <div>
        <div class="cells" :style="{ gridTemplateColumns: `28px repeat(${T}, 26px)` }" role="group" aria-label="注意力矩阵, 点一行选择 query">
          <template v-for="(row, i) in probs" :key="i">
            <button type="button" class="rl mono" :class="{ active: i === qi }" :aria-pressed="i === qi" @click="qi = i">q{{ i }}</button>
            <span v-for="(p, j) in row" :key="j" class="cell" :class="{ rowsel: i === qi }" :style="j <= i ? { background: heat(p) } : { opacity: 0.15 }" :title="j <= i ? `q${i} 给 k${j} 的注意力概率 p=${p.toFixed(3)}` : '未来位置, 被因果 mask 屏蔽'" />
          </template>
        </div>
        <p class="cap">行 = query (在看的位置), 列 = key (被看的位置), 颜色深浅 = 注意力概率</p>
      </div>
      <div class="bars">
        <div v-for="j in qi + 1" :key="j" class="b">
          <span class="mono lg" :class="{ hi: Math.abs(logits[qi][j - 1]) > 30 }">{{ logits[qi][j - 1].toFixed(1) }}</span>
          <div class="col"><div :style="{ height: probs[qi][j - 1] * 100 + '%' }" /></div>
          <span class="mono">k{{ j - 1 }}</span>
        </div>
        <p class="cap">q{{ qi }} 对它能看见的每个 key: 上方数字 = logit (打的分), 柱高 = softmax 之后的概率</p>
      </div>
    </div>

    <template #stats>
      <div class="kv"><span>最大 |logit| (整张图里打得最重的分)</span><b :class="maxLogit > 30 ? 'bad' : 'good'">{{ maxLogit.toFixed(1) }}</b></div>
      <div class="kv"><span><Tex text="logit 的理论上界 $g^2 \cdot \sqrt{d}$" /></span><b>{{ qkNorm ? (gain * gain * Math.sqrt(D)).toFixed(1) : '无上界 (随倍率的平方长)' }}</b></div>
      <div class="kv"><span>q{{ qi }} 的注意力熵 / 均匀时的最大熵</span><b :class="H / Hmax < 0.15 && qi > 0 ? 'bad' : ''">{{ H.toFixed(2) }} / {{ Hmax.toFixed(2) }}</b></div>
      <div class="kv"><span><Tex text="梯度通过率 $1 - \sum p^2$ (接近 0 = 饱和)" /></span><b :class="pass < 0.05 && qi > 0 ? 'bad' : 'good'">{{ pass.toFixed(3) }}</b></div>
      <p class="lab-note">
        <Tex :text="qkNorm ? '开启 QK-Norm 时拖动范数倍率, 图形完全不变: 归一化已经把输入范数倍率除掉, 只剩 q、k 的夹角 ($\\cos\\theta$) 与增益 $g$ 决定注意力权重。拖动 $g$ 才会改变分布尖锐度, 且最大 logit 始终不超过理论上界。'
          : '范数倍率扩大 2 倍时 logit 会扩大 4 倍, 因为 q 和 k 两边同步放大。梯度通过率接近 0 说明 softmax 已进入饱和区: 反向传播时 $dL/d\\,\\text{logit} \\approx 0$, 该头的 q/k 投影几乎收不到有效梯度。'" />
      </p>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { mulberry32, randn, softmax, entropy, range, heat, sum } from '@/utils/labmath.js'

const T = 8, D = 16
const qkNorm = ref(false), scale = ref(1), gain = ref(1), seed = ref(3), qi = ref(5)

const vecs = computed(() => {
  const r = mulberry32(seed.value)
  const mk = () => range(T).map(() => range(D).map(() => randn(r)))
  return { q: mk(), k: mk() }
})
const rms = (v) => Math.sqrt(sum(v.map((t) => t * t)) / v.length)
const dot = (a, b) => sum(a.map((t, i) => t * b[i]))

const logits = computed(() => {
  // ★ 无 QK-Norm: 范数倍率原样进点积 (二次); 有: RMSNorm 先把它除掉, 再乘增益 g
  const prep = (v) => (qkNorm.value ? v.map((t) => (t / rms(v)) * gain.value) : v.map((t) => t * scale.value))
  const q = vecs.value.q.map(prep), k = vecs.value.k.map(prep)
  return q.map((qv, i) => k.map((kv, j) => (j <= i ? dot(qv, kv) / Math.sqrt(D) : -Infinity)))
})
const probs = computed(() => logits.value.map((row) => softmax(row)))
const maxLogit = computed(() => Math.max(...logits.value.flat().filter(Number.isFinite).map(Math.abs)))
const H = computed(() => entropy(probs.value[qi.value]))
const Hmax = computed(() => Math.log(qi.value + 1))
const pass = computed(() => 1 - sum(probs.value[qi.value].map((p) => p * p)))
</script>

<style scoped>
.wrap { display: flex; flex-wrap: wrap; gap: 20px; align-items: flex-start; }
.cells { gap: 2px; }
.cell { min-width: 0; width: 26px; height: 22px; }
.cell.rowsel { border-color: var(--accent); }
.rl { padding: 0; min-height: 22px; height: 22px; font-size: 10px; border-radius: 3px; }
.cap { font-size: 11px; color: var(--text-dim); margin-top: 6px; flex-basis: 100%; }
.bars { display: flex; flex-wrap: wrap; gap: 4px; flex: 1; min-width: 220px; }
.b { display: grid; justify-items: center; gap: 3px; font-size: 10px; color: var(--text-muted); width: 30px; }
.col { width: 20px; height: 110px; display: flex; align-items: flex-end; border-bottom: 1px solid var(--border-strong); }
.col div { width: 100%; background: var(--accent); border-radius: 2px 2px 0 0; min-height: 1px; }
.lg.hi { color: var(--danger); }
</style>
