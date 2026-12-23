<!--
  温度实验台 (对应 llm_infer/m10_sampling 的 temperature, 以及 llm_finetune/methods/distill.py 的软标签)。
  只讲一件事: softmax(z/T) 里的 T 怎么把同一组 logits 调尖或压平。
  柱高按绝对概率 0–1 画: T 变大时最高的柱子矮下去, 矮的长起来。
-->
<template>
  <LabFrame
    title="温度实验台 — 一根滑杆把同一组 logits 调尖或压平"
    sub="- 模拟什么: 把同一组未归一化得分 logits 先除以温度系数 $T$, 再经 $\mathrm{softmax}(z / T)$ 转成概率分布, 实时观察分布如何被调尖或压平。
  自回归解码采样 (sample.py / m10_sampling) 与知识蒸馏软标签对齐 (distill.py) 共用这同一个温度缩放公式。
- 图上是什么: 8 根柱子代表按原始 logit 从高到低排好的 8 个候选 token (最左侧 tok0 始终是最高分):
  - 柱体高度与柱顶数字: 当前温度 $T$ 下各候选的采样概率 (纵轴固定为 0~1)。
  - 柱上橙色短横线: $T = 1$ 基准温度下该候选的原始概率, 便于对比缩放前后的变化幅度。
- 可以做什么: 动手试三件事:
  - 拖动「温度 T」(0.1~5.0), 对比低温 ($T \lt 1$) 向最高分集中与高温 ($T \gt 1$) 向均匀分布靠拢的过程。
  - 点击任意一根候选柱 (默认选中最低分的 tok7), 在右侧查看它相对 $T = 1$ 基准概率的放大或缩小倍数。
  - 点击「重新随机 logits」换一组候选得分, 或点击「回到 T = 1」恢复未缩放基准。
- 应该看到: 把 $T$ 往小拖时, tok0 的概率迅速逼近 1, 其余候选趋近于 0; 把 $T$ 往大拖时, 高柱回落、矮柱抬升。
  同时右侧的分布熵 $H(p)$ 与有效候选数 $\exp(H)$ 同步增大 (默认这组 logits 从 $T = 1$ 时的 3.9 个扩展到 $T = 2$ 时的 6.0 个)。"
    module="llm_infer/m10"
    run="python -m llm_infer.m10_sampling.demo"
    :challenge="{
      ask: '在默认这组 logits 下, 把「温度 T」从 1.0 拖到 2.0。\n最高分候选 tok0 的概率会直接减半吗? 最右侧最低分的 tok7 概率会放大多少倍?',
      answer: '结论: tok0 的概率不会减半, 而是从 0.435 降到 0.294 (降幅约三分之一); 末尾 tok7 的概率则从 0.003 升到 0.025, 放大了约 8 倍。\n除以温度 $T$ 线性缩小的是各候选 logit 之间的绝对分差, 而不是最终概率本身:\n- 任意两个候选的概率比值为 $e^{(z_i - z_j)/T}$, 把 $T$ 从 1 调到 2 等价于对原始概率比值开平方。\n- 原本与最高分差距越悬殊的尾部候选 (如 tok7), 比值被拉近的倍数越大, 因此最末位候选的相对涨幅最为显著。\n这一特性在两处工程场景中各有作用:\n- 解码采样: 升温后长尾候选概率成倍抬升, 有效候选数从 3.9 增至 6.0, 生成文本的词汇多样性提高, 但事实偏离与语法出错的概率也同步上升。\n- 知识蒸馏: $T = 1$ 时教师模型给非目标候选的概率往往极度接近 0, 类间相似次序几乎被指数函数抹平。\n  调高蒸馏温度软化分布后, 学生模型才能学到次优候选之间的相对排序; 同时因对 logit 求导时梯度幅值按约 $1/T^2$ 缩小, 软标签 KL 损失项通常需乘上 $T^2$ 以补偿梯度量级。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" @click="seed++">重新随机 logits</button>
        <button type="button" :class="{ active: T === 1 }" @click="T = 1">回到 T = 1</button>
      </div>
      <LabSlider v-model="T" label="温度 T (logit 先除以它再做 softmax)" :min="0.1" :max="5" :step="0.1" :format="(v) => v.toFixed(1)" />
    </template>

    <div class="chart">
      <div class="plot">
        <span class="grid-line" style="bottom: 50%"><i class="mono">0.5</i></span>
        <button
          v-for="(p, i) in probs" :key="i" type="button" class="bar-slot" :class="{ sel: i === pick }"
          :aria-label="`tok${i}: 概率 ${p.toFixed(3)}, T=1 时 ${base[i].toFixed(3)}`" :aria-pressed="i === pick"
          @click="pick = i"
        >
          <span class="bar-val mono" :style="{ bottom: `calc(${p * 100}% + 3px)` }">{{ p.toFixed(3) }}</span>
          <!-- ★ 柱高 = 概率本身, 不除以最大值 -->
          <span class="bar" :class="{ top: i === 0 }" :style="{ height: p * 100 + '%' }"></span>
          <span class="ref" :style="{ bottom: base[i] * 100 + '%' }"></span>
        </button>
      </div>
    </div>
    <div class="x-labels">
      <span v-for="i in N" :key="i" class="mono">tok{{ i - 1 }}</span>
    </div>

    <template #stats>
      <div class="kv"><span>top-1 概率 (分最高的 tok0)</span><b>{{ probs[0].toFixed(3) }}</b></div>
      <div class="kv"><span><Tex text="熵 $H(p)$ (分布有多散, 单位 nats)" /></span><b>{{ H.toFixed(2) }}</b></div>
      <div class="kv"><span><Tex text="有效候选数 $\exp(H)$ (相当于在几个里等概率抽)" /></span><b>{{ Math.exp(H).toFixed(1) }} / {{ N }}</b></div>
      <div class="kv"><span>选中的 tok{{ pick }} 的概率相对 T = 1 时</span><b>{{ ratio }}</b></div>
      <p class="regime" :class="{ now: T < 1 }"><Tex text="$T$ 趋向 0: 退化为 argmax, 永远选分最高的那个 (greedy 解码)" /></p>
      <p class="regime" :class="{ now: T === 1 }"><Tex text="$T = 1$: 模型原始分布, 不做任何调整" /></p>
      <p class="regime" :class="{ now: T > 1 }">
        <Tex text="$T \gt 1$: 次优 token 之间的相对排序被放大。蒸馏时学生模型学到的不止正确答案 (KL 项要乘 $T^2$ 补偿变小的梯度)" />
      </p>
      <div class="lab-note">
        <p>同一个公式两处复用:</p>
        <ul class="pts">
          <li><b>解码采样:</b> 在 llm_infer/m10_sampling (temperature_sample 就是 softmax(logits / temperature) 再抽样)。</li>
          <li><b>知识蒸馏:</b> 在 llm_finetune/run_finetune/distill (老师和学生的 logits 都除以同一个 T 再比分布)。</li>
        </ul>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import Tex from '@/components/Tex.vue'
import { entropy, mulberry32, range, softmax } from '@/utils/labmath.js'

const N = 8
const T = ref(1.0)
const seed = ref(1)
const pick = ref(N - 1)   // 默认选最矮的那根: 它的变化倍数最大

// logits 只随 seed 变, 拖 T 不会重抽。降序排列, tok0 永远是 top-1
const logits = computed(() => {
  const rand = mulberry32(seed.value * 2731)
  return range(N).map(() => rand() * 6 - 1).sort((a, b) => b - a)
})
const probs = computed(() => softmax(logits.value, T.value))
const base = computed(() => softmax(logits.value, 1))
const H = computed(() => entropy(probs.value))
const ratio = computed(() => {
  const r = probs.value[pick.value] / base.value[pick.value]
  return '×' + (r >= 100 ? r.toFixed(0) : r >= 0.01 ? r.toFixed(2) : r.toExponential(1))
})
</script>

<style scoped>
.chart { padding: 18px 6px 0; background: var(--code-bg); border-radius: var(--radius-sm); }
.plot { position: relative; display: flex; gap: 4px; height: 192px; }
.bar-slot { flex: 1; position: relative; min-width: 0; min-height: 0; padding: 0; border: 0; border-radius: 0; background: none; cursor: pointer; }
.bar-slot.sel { box-shadow: inset 0 -2px 0 var(--accent); }
.bar { position: absolute; bottom: 0; left: 14%; width: 72%; border-radius: 2px 2px 0 0; background: var(--text-dim); opacity: 0.45; }
.bar.top { background: var(--accent); opacity: 1; }
.bar-slot.sel .bar { opacity: 1; }
.ref { position: absolute; left: 6%; width: 88%; border-top: 2px solid var(--warn); }
.bar-val { position: absolute; left: 0; right: 0; text-align: center; font-size: 10px; color: var(--text-muted); }
.grid-line { position: absolute; left: 0; right: 0; border-top: 1px dashed var(--border); height: 0; }
.grid-line i { position: absolute; right: 0; bottom: 1px; font-size: 9px; font-style: normal; color: var(--text-dim); }
.x-labels { display: flex; gap: 4px; padding: 3px 6px 0; }
.x-labels span { flex: 1; text-align: center; font-size: 10px; color: var(--text-dim); }
.regime { font-size: 12px; color: var(--text-dim); line-height: 1.6; border-left: 2px solid var(--border); padding-left: 10px; }
.regime.now { border-left-color: var(--accent); color: var(--text); }
</style>
