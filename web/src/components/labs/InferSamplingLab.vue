<!--
  采样流水线实验台 (对应 llm_infer/m10_sampling/samplers.py:sample)。
  一件事: 采样参数不是一堆独立旋钮, 而是一条有先后顺序的流水线 —— 每一级看到的都是上一级处理过的分布。
-->
<template>
  <LabFrame
    title="采样流水线 — 重复惩罚、温度、top-k、top-p、min-p 按顺序逐级过滤"
    sub="- 模拟什么: 以「今天天气真」之后的 16 个候选 token 为例, 按 m10 的顺序串联执行「① 重复惩罚 → ② 温度缩放 → ③ top-k → ④ top-p → ⑤ min-p」五级流水线, 对比每一级截断与算子先后顺序对最终采样分布的影响。
    - 图上是什么: 16 个候选按过滤前概率从高到低排列, 柱顶显示概率值:
      - 实线空心框与紫色实心柱: 空心外框为截断过滤前的概率; 紫色实心柱为经过全部截断后在存活候选上重新归一化的最终采样概率。
      - 虚线空心框与底部标签: 已被筛除的候选, 柱底标注将其筛除的具体工序 (top-k / top-p / min-p); 标有「已出现」的候选正在承受重复惩罚。
      - 红色竖直虚线: top-k 截断线, 线右侧的候选全部被 top-k 筛除。
    - 可以做什么: 调节各级阈值并交换温度顺序:
      - 拖动五根滑杆 (圆圈序号标明当前执行次序); top-k 设为 0 表示关闭, 也可直接左右拖动图中的红色竖直虚线。
      - 点击「温度放在过滤之后」把温度缩放移到最后一级, 观察三级过滤器改看 $T = 1$ 原始分布后的变化。
      - 点击任意候选柱将它加入或移出「已出现」历史集合, 或点击「换一组 logits」重抽原始打分。
    - 应该看到: 默认 top-k = 8、top-p = 0.9 时存活 5 个候选; 调高温度拉平分布后, top-p 为凑足 0.9 累计概率需要纳入更多长尾词, 默认顺序下存活数随之增加, 而「温度在过滤后」的对照存活数保持不变。
      右侧「保留的原始概率质量」低于 50% 时显示为红色。"
    module="llm_infer/m10"
    run="python -m llm_infer.m10_sampling.demo"
    :challenge="{
      ask: '默认 top-k = 8、top-p = 0.9 时共有 5 个候选存活。\n把温度 T 从 1.0 拖到 2.0, 存活候选数会增加还是减少?',
      answer: '结论: 存活候选数会增加, 从 5 个变成 7 个。\n默认顺序里温度缩放在截断过滤之前: $T$ 从 1.0 升到 2.0 时所有 logit 除以 2, softmax 后的分布变平坦 (头部最高概率下降, 尾部概率抬升)。三级过滤器的响应各不相同:\n- top-p: 从高到低累加到 0.9 才停止; 头部单个候选概率变小后, 必须纳入更多候选才能凑够 0.9。\n- min-p: 截断门槛为 $\\text{min\\_p} \\times p_{\\max}$; 最高概率 $p_{\\max}$ 下降使门槛同步降低, 保留候选同样变多。\n- top-k: 只看名次保留前 $k$ 个; 温度缩放不改变大小顺序, 因此 top-k 截断集合不随温度变化。\n点击「温度放在过滤之后」再拖温度滑杆: 三级过滤器看到的始终是 $T = 1$ 的原始分布, 存活数将固定在 5 个不变, 温度只改变这 5 个存活者内部的相对抽样概率。\n代价与边界: 同一组采样超参数在 vLLM、Transformers 与 llama.cpp 等框架下生成风格不完全相同, 往往正是因为各框架内部 min-p、top-p 与温度的串联顺序存在差异。',
    }"
  >
    <template #controls>
      <LabSlider v-model="pen" label="① 重复惩罚" :min="1" :max="2" :step="0.05" :format="(t) => t.toFixed(2)" />
      <LabSlider v-model="T" :label="`${NO.T} 温度 T`" :min="0.2" :max="3" :step="0.1" :format="(t) => t.toFixed(1)" />
      <LabSlider v-model="topK" :label="`${NO.k} top-k (0 = 关)`" :min="0" :max="16" />
      <LabSlider v-model="topP" :label="`${NO.p} top-p`" :min="0.05" :max="1" :step="0.05" :format="(t) => t.toFixed(2)" />
      <LabSlider v-model="minP" :label="`${NO.m} min-p`" :min="0" :max="0.5" :step="0.01" :format="(t) => t.toFixed(2)" />
      <div class="row">
        <button type="button" :class="{ active: tempLast }" :aria-pressed="tempLast" @click="tempLast = !tempLast">温度放在过滤之后</button>
        <button type="button" @click="seed++">换一组 logits</button>
        <button type="button" @click="hist = new Set()">清空历史</button>
      </div>
    </template>

    <svg ref="svg" :viewBox="`0 0 ${X0 + V * BW + 10} 250`" role="group" aria-label="16 个候选 token 按概率排序的柱状图: 空心是过滤前, 实心是过滤后">
      <line :x1="X0" :x2="X0 + V * BW" y1="190" y2="190" class="axis" />
      <g v-for="(b, r) in bars" :key="b.i" tabindex="0" role="button" class="bar"
        :aria-label="`${b.tok}: ${hist.has(b.i) ? '移出' : '放进'}历史`" :aria-pressed="hist.has(b.i)"
        @click="toggle(b.i)" @keydown.enter="toggle(b.i)">
        <rect :x="X0 + r * BW" y="10" :width="BW" height="232" class="hit" />
        <rect :x="X0 + r * BW + 4" :y="190 - b.pre * SCALE" :width="BW - 8" :height="b.pre * SCALE" class="pre" :class="{ cut: b.by }" />
        <rect v-if="!b.by" :x="X0 + r * BW + 4" :y="190 - b.post * SCALE" :width="BW - 8" :height="b.post * SCALE" class="post" />
        <text :x="X0 + (r + 0.5) * BW" :y="184 - Math.max(b.pre, b.post) * SCALE" class="num">{{ (b.by ? b.pre : b.post).toFixed(2) }}</text>
        <text :x="X0 + (r + 0.5) * BW" y="206" class="tok" :class="{ h: hist.has(b.i) }">{{ b.tok }}</text>
        <text v-if="hist.has(b.i)" :x="X0 + (r + 0.5) * BW" y="220" class="tag h">已出现</text>
        <text v-if="b.by" :x="X0 + (r + 0.5) * BW" y="234" class="tag" :class="b.by">{{ NAMES[b.by] }}</text>
      </g>
      <g class="draggable focus-inset" tabindex="0" role="slider" aria-label="top-k 的切线: 左右拖动改变 top-k, 线右边的 token 被砍掉" :aria-valuenow="topK" aria-valuemin="0" aria-valuemax="16"
        @pointerdown="start($event, { svg, onMove })"
        @keydown.left.prevent="topK = clamp((topK || V) - 1, 1, V)" @keydown.right.prevent="topK = topK && topK < V - 1 ? topK + 1 : 0">
        <rect :x="cutX - 8" y="4" width="16" height="190" class="grab" />
        <line :x1="cutX" :x2="cutX" y1="14" y2="192" class="cutline" />
        <text :x="Math.min(cutX, X0 + V * BW - 22)" y="10" class="cutlbl">top-k = {{ topK || '关' }}</text>
      </g>
    </svg>

    <template #stats>
      <div class="kv"><span>存活的候选数: 温度在过滤前 / 温度在过滤后</span><b>{{ aliveBoth[0] }} / {{ aliveBoth[1] }}</b></div>
      <div class="kv"><span>幸存者在过滤前的概率加起来 (保留的原始概率质量)</span><b :class="mass < 0.5 ? 'bad' : 'good'">{{ (mass * 100).toFixed(1) }}%</b></div>
      <div class="kv"><span>熵 (分布有多分散, nats): 过滤前 → 过滤后</span><b>{{ hPre.toFixed(2) }} → {{ hPost.toFixed(2) }}</b></div>
      <div class="kv"><span>各级筛除的 token 数</span><b class="sm">top-k {{ cutBy.k }} · top-p {{ cutBy.p }} · min-p {{ cutBy.m }}</b></div>
      <div class="lab-note">
        <ul class="pts">
          <li><b>重复惩罚:</b> 已出现过的 token, 正 logit 除以惩罚系数、负 logit 乘以惩罚系数, 两种情况都往更小方向推; 它排在温度之前, 因此贪心解码同样受影响。</li>
          <li><b>温度:</b> logit 除以 <Tex text="$T$" /> 再求 softmax。<Tex text="$T > 1$" /> 时分布变平 (更随机), <Tex text="$T < 1$" /> 时变尖 (更确定), 它本身不筛除任何候选。</li>
          <li><b>top-p:</b> 按概率从高到低累加, 保留「累计概率首次 <Tex text="$\ge p$" /> 的最小集合」, 模型越不确定保留越多。</li>
          <li><b>min-p:</b> 筛除 <Tex text="$p \lt \text{min\_p} \cdot p_{\max}$" /> 的候选, 门槛随最高概率浮动, 模型越确定截断越严格。</li>
        </ul>
        <p>后一级算子只处理前一级留下的候选, 每经过一级过滤都在存活集合上重新归一化。</p>
        <p>把温度移到过滤之后, 三级过滤器看到的就是 <Tex text="$T = 1$" /> 的分布, 存活候选数不再随温度变化。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Tex from '@/components/Tex.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'
import { clamp, entropy, mulberry32, randn, softmax, sum } from '@/utils/labmath.js'

const TOKS = ['好', '不错', '热', '冷', '棒', '糟', '的', '舒服', '闷', '差', '怪', '是', '吗', '了', '猫', '量子']
const BASE = [4.2, 3.6, 3.1, 2.8, 2.4, 1.9, 1.5, 1.2, 0.8, 0.4, 0, -0.5, -1, -1.5, -2.5, -3.5]
const NAMES = { k: 'top-k', p: 'top-p', m: 'min-p' }
const V = TOKS.length, X0 = 10, BW = 34
// 默认开着 top-k 和 top-p: 一打开就能看到两级过滤各砍了谁
const pen = ref(1), T = ref(1), topK = ref(8), topP = ref(0.9), minP = ref(0), seed = ref(1)
const tempLast = ref(false)
const NO = computed(() => (tempLast.value ? { T: '⑤', k: '②', p: '③', m: '④' } : { T: '②', k: '③', p: '④', m: '⑤' }))
const hist = ref(new Set())
const svg = ref(null)
const { start } = useDrag()
const toggle = (i) => { const s = new Set(hist.value); s.has(i) ? s.delete(i) : s.add(i); hist.value = s }

const logits = computed(() => { const rand = mulberry32(seed.value * 31 + 5); return BASE.map((z) => z + (seed.value > 1 ? 0.8 * randn(rand) : 0)) })

// ★ 与 samplers.sample 同序: rep penalty → /T → top-k → top-p → min-p; 每一级只在上一级的幸存者上重新 softmax
// late = true 是对照组: 三级过滤先在 T = 1 的分布上做完, 最后才除温度
const run = (late) => {
  let z = logits.value.map((v, i) => (hist.value.has(i) && pen.value !== 1 ? (v > 0 ? v / pen.value : v * pen.value) : v))
  if (!late) z = z.map((v) => v / T.value)
  const pre = softmax(z), by = Array(V).fill('')
  const order = () => z.map((v, i) => i).filter((i) => z[i] > -Infinity).sort((a, b) => z[b] - z[a])
  const kill = (ids, tag) => ids.forEach((i) => { z[i] = -Infinity; by[i] = tag })
  if (topK.value > 0 && topK.value < V) kill(order().slice(topK.value), 'k')
  if (topP.value < 1) {
    const p = softmax(z), o = order()
    let cum = 0, keep = 0
    while (keep < o.length) { cum += p[o[keep++]]; if (cum >= topP.value - 1e-12) break }   // 首次 ≥ p 的那个也留下
    kill(o.slice(keep), 'p')
  }
  if (minP.value > 0) { const p = softmax(z), pm = Math.max(...p); kill(order().filter((i) => p[i] < minP.value * pm), 'm') }
  return { pre, post: softmax(z, late ? T.value : 1), by, alive: by.filter((b) => !b).length }
}
const pipe = computed(() => run(tempLast.value))
const aliveBoth = computed(() => [run(false).alive, run(true).alive])

const bars = computed(() => TOKS.map((tok, i) => ({ i, tok, pre: pipe.value.pre[i], post: pipe.value.post[i], by: pipe.value.by[i] }))
  .sort((a, b) => b.pre - a.pre))
const alive = computed(() => bars.value.filter((b) => !b.by))
const mass = computed(() => sum(alive.value.map((b) => b.pre)))
const hPre = computed(() => entropy(pipe.value.pre)), hPost = computed(() => entropy(pipe.value.post))
const cutBy = computed(() => Object.fromEntries(['k', 'p', 'm'].map((t) => [t, bars.value.filter((b) => b.by === t).length])))

// 纵轴按最大概率向上取整到 0.25 的倍数: 柱子够高, 又不会每动一下就缩放
const SCALE = computed(() => 165 / (Math.ceil(Math.max(...pipe.value.pre, ...pipe.value.post) * 4) / 4))
const cutX = computed(() => X0 + (topK.value || V) * BW)
const onMove = ({ x }) => { const k = clamp(Math.round((x - X0) / BW), 1, V); topK.value = k >= V ? 0 : k }
</script>

<style scoped>
/* 窄屏: 保住可读的最小宽度, 由 .lab-viz 横向滚动; 只有 .draggable 把手拦截触摸 */
svg { min-width: 540px; touch-action: pan-x pan-y; }
.axis { stroke: var(--border-strong); }
.bar { cursor: pointer; outline: none; }
.hit { fill: transparent; }
.bar:hover .hit, .bar:focus-visible .hit { fill: var(--accent-soft); }
.pre { fill: none; stroke: var(--text-dim); stroke-width: 1; }
.pre.cut { stroke-dasharray: 3 2; }
.post { fill: var(--accent); opacity: 0.85; }
.num { font-size: 8px; fill: var(--text-muted); text-anchor: middle; font-family: "SF Mono", Menlo, monospace; }
.tok { font-size: 11px; fill: var(--text); text-anchor: middle; }
.tok.h { fill: var(--warn); font-weight: 600; }
.tag { font-size: 8px; text-anchor: middle; fill: var(--text-dim); }
.tag.h { fill: var(--warn); }
.tag.k { fill: var(--danger); } .tag.p { fill: var(--eye); } .tag.m { fill: var(--right); }
.grab { fill: transparent; }
.cutline { stroke: var(--danger); stroke-width: 2; stroke-dasharray: 5 3; }
.cutlbl { font-size: 9px; fill: var(--danger); text-anchor: middle; }
.sm { font-size: 12px !important; }
</style>
