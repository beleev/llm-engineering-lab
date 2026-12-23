<!--
  NoPE 与 iRoPE 实验台 (对应 llm_models/models/language_models/hybrid.py: HybridLM.forward 的三类掩码)。
  只讲一件事: 超出训练长度之后, RoPE 层会遇到训练时没见过的相对距离; 分块把距离压回训练范围内,
  NoPE 层干脆没有位置输入。Llama 4 的 iRoPE 就是让两种层交错。
-->
<template>
  <LabFrame
    title="NoPE 与 iRoPE — 超出训练长度时, 哪些相对距离是没见过的?"
    sub="- 模拟什么: 固定训练长度为 32 (与 Python 训练脚本一致), 对比同一个 query 在「全 RoPE 全注意力」「分块 RoPE」与「NoPE 全注意力」三种层里可见的 key 范围, 以及其中落在未训练相对距离上的比例。
- 图上是什么: 一横排方格代表从位置 0 到 $T - 1$ 的全部 key, 带外框的一格是当前 query:
  - 灰色与蓝色方格: 灰色是当前层掩码屏蔽的位置; 蓝色是可见且相对距离在训练长度 (32) 以内的位置。
  - 红色方格与虚线边界: 红色是可见但相对距离超出训练长度的位置; 黄色虚线标出相对距离满 32 的边界。
- 可以做什么: 动手试三件事:
  - 点击顶部三个按钮, 在「全 RoPE 全注意力 / 分块 RoPE / NoPE 全注意力」之间切换。
  - 拖动「评估长度 T」(32 / 64 / 128) 和「分块大小」滑杆, 改变总长度与局部块宽。
  - 直接拖动图中带外框的 query 格 (或选中后按左右方向键), 观察不同位置的可见与越界范围。
- 应该看到: 全 RoPE 模式下把 T 调到 128 并将 query 放在末尾, 左侧大片历史 key 显示为红色, 说明这些相对距离对应的旋转角在训练期从未出现过。
  切到分块 RoPE 模式后可见 key 只剩当前块内, 红色越界格降为 0, 代价是读不到跨块历史; 切到 NoPE 全注意力模式后全部历史 key 可见且没有红色格, 因为该层不输入任何位置参数。"
    module="llm_models/models/language_models/hybrid.py"
    run="python -m llm_models.run_models.language_models.hybrid.train_hybrid"
    :challenge="{
      ask: '设评估长度 T = 128、训练长度 32、分块大小 16, 把 query 放在最后一位 (位置 127)。\n全 RoPE 模式下有多少比例的可见 key 落在没训练过的距离上? 分块模式呢? 既然 NoPE 没有越界问题, 为什么 Llama 4 还要交错保留分块 RoPE 层?',
      answer: '结论: 全 RoPE 模式下 128 个可见 key 里有 96 个 (75%) 的相对距离超出训练范围; 分块模式下可见 key 为 16 个, 越界格为 0 个。\n三层原因如下:\n- 全长 RoPE 为何越界: 训练长度为 32 时, 模型只拟合过相对距离 0 到 31 对应的旋转角; 距离 100 处的旋转角在训练期从未出现过, 注意力打分因此失真。\n- 分块 RoPE 如何规避: 分块局部注意力把单层可见范围限制在长度 16 的当前块内, 最大相对距离只有 15, 全程工作在训练见过的角度范围内; 跨块远距离信息交给交错排布的 NoPE 全注意力层读取。\n- 为何还要保留局部 RoPE 层: 纯 NoPE 层没有显式相对位置编码, 近距离相邻 token 的精细次序分辨弱于 RoPE。Llama 4 的 iRoPE 让分块 RoPE 层负责块内局部次序、NoPE 层负责跨块长程汇总, 兼顾两端; Kimi Linear 与 Kimi K3 则采用另一种组合, 让全注意力层一律用 NoPE, 把距离衰减顺序交给中间穿插的 KDA 线性层携带。\n- Python 实测对照: 在 4 层、训练长度 32 的植入针检索任务上评估 T = 128 时, 全 RoPE 准确率跌到 0.062, 全 NoPE 保留 0.824, Kimi 式混合保留 0.973 (详见右侧实测表)。'
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: mode === 'rope' }" @click="mode = 'rope'">全 RoPE 全注意力</button>
        <button type="button" :class="{ active: mode === 'chunk' }" @click="mode = 'chunk'">分块 RoPE</button>
        <button type="button" :class="{ active: mode === 'nope' }" @click="mode = 'nope'">NoPE 全注意力</button>
      </div>
      <LabSlider v-model="tExp" label="评估长度 T" :min="5" :max="7" :format="() => String(T)" />
      <LabSlider v-model="chunk" label="分块大小" :min="8" :max="64" :step="8" />
    </template>

    <svg :viewBox="`0 0 400 90`" class="keys" role="group" aria-label="key 的可见性与相对距离, query 位置可拖动">
      <text x="0" y="10" class="lbl">key 位置 0 … {{ T - 1 }} (灰 = 看不到, 蓝 = 距离在训练范围内, 红 = 距离没训练过)</text>
      <rect v-for="s in T" :key="s" :x="(s - 1) * cw" y="18" :width="Math.max(1, cw - 0.5)" height="22"
            :class="['key', state(s - 1)]" />
      <rect :x="qpos * cw - 1" y="16" :width="cw + 2" height="26" class="grip draggable"
            tabindex="0" role="slider" :aria-valuenow="qpos" :aria-valuemin="0" :aria-valuemax="T - 1"
            aria-label="query 的位置" @keydown.left="qpos = Math.max(0, qpos - 1)" @keydown.right="qpos = Math.min(T - 1, qpos + 1)" />
      <line :x1="Math.max(0, qpos - TRAIN + 1) * cw" :x2="Math.max(0, qpos - TRAIN + 1) * cw" y1="14" y2="46" class="edge" />
      <text :x="Math.max(0, qpos - TRAIN + 1) * cw + 3" y="56" class="lbl">↑ 相对距离 {{ TRAIN }} 的边界 (训练长度)</text>
      <text x="0" y="76" class="lbl">query 在位置 {{ qpos }}; 这一层{{ mode === 'nope' ? '没有位置输入' : '用 RoPE' }}</text>
    </svg>

    <template #stats>
      <div class="kv"><span>可见 key 数 (全长是 {{ qpos + 1 }})</span><b :class="visible < qpos + 1 ? 'bad' : 'good'">{{ visible }}</b></div>
      <div class="kv"><span>其中相对距离没训练过的</span><b :class="unseen === 0 ? 'good' : 'bad'">{{ unseen }}</b></div>
      <div class="kv"><span>没训练过的占可见 key 的比例</span><b :class="unseen === 0 ? 'good' : 'bad'">{{ visible ? (100 * unseen / visible).toFixed(1) : '0.0' }}%</b></div>
      <div class="kv"><span>这一层遇到的最大相对距离 (训练上限 {{ TRAIN - 1 }})</span>
        <b :class="maxDist <= TRAIN - 1 ? 'good' : 'bad'">{{ mode === 'nope' ? '没有位置输入' : maxDist }}</b></div>
      <div class="lab-note">
        <p>训练长度固定取 32, 与 Python 训练脚本一致。NoPE 层没有位置参数输入, 因此「相对距离没训练过」这一项恒为 0, 顺序信息由因果掩码与其他层带入。</p>
        <p>Python 实测对照 (不随左侧滑杆变化: 4 层、训练长度 32、1200 步植入针检索任务, 按评估长度列出答案准确率):</p>
        <ul class="pts">
          <li v-for="r in measured" :key="r.name"><b>{{ r.name }}:</b> T=32 {{ r.a32 }} · T=64 {{ r.a64 }} · T=128 {{ r.a128 }} ({{ r.keep }} 倍)</li>
        </ul>
        <p>全 RoPE 在训练长度 32 上拿到满分, 长度翻倍后迅速退化; 不带显式位置编码的两种排布在 T = 128 上仍基本保持准确率。</p>
        <p>iRoPE 那一行在 4 层微缩配置下未收敛: 分块大小 16 使散落的针与末尾提问几乎总处在不同块内, 全网只有最后 1 层能跨块读取, 与 Llama 4 几十层深度、8K 块长的真实规模不在同一量级。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { useDrag } from '@/composables/useDrag.js'

const TRAIN = 32                                  // 训练长度, 与 Python 脚本一致
// Python train 脚本的实测表 (seed 0, 4 层, 1200 步), 不随左侧控件变化
const measured = [
  { name: '全 RoPE 全注意力', a32: '1.000', a64: '0.105', a128: '0.062', keep: '0.06' },
  { name: '全 NoPE 全注意力', a32: '1.000', a64: '0.969', a128: '0.824', keep: '0.82' },
  { name: 'Kimi 式 (KDA + NoPE MLA)', a32: '0.996', a64: '0.969', a128: '0.973', keep: '0.98' },
  { name: 'iRoPE (分块 RoPE + NoPE)', a32: '0.086', a64: '0.094', a128: '0.141', keep: '1.64' },
]
const mode = ref('rope'), tExp = ref(7), chunk = ref(16), qpos = ref(127)
const T = computed(() => 1 << tExp.value)
const cw = computed(() => 400 / T.value)

// 可见性: 因果 + (分块模式下) 同一块内
const seen = (s) => s <= qpos.value && (mode.value !== 'chunk'
  || Math.floor(s / chunk.value) === Math.floor(qpos.value / chunk.value))
// ★ 没训练过的距离只存在于带 RoPE 的层: 相对距离超过训练长度
const beyond = (s) => mode.value !== 'nope' && qpos.value - s >= TRAIN
const state = (s) => (!seen(s) ? 'off' : beyond(s) ? 'unseen' : 'ok')

const visible = computed(() => {
  let n = 0
  for (let s = 0; s < T.value; s++) if (seen(s)) n++
  return n
})
// 这一层会遇到的最大相对距离: 全长是 T−1, 分块是 C−1, NoPE 没有位置输入
const maxDist = computed(() => (mode.value === 'chunk' ? Math.min(chunk.value, T.value) - 1 : T.value - 1))
const unseen = computed(() => {
  let n = 0
  for (let s = 0; s < T.value; s++) if (seen(s) && beyond(s)) n++
  return n
})
const { start } = useDrag((p) => { qpos.value = Math.max(0, Math.min(T.value - 1, Math.round(p.x / cw.value - 0.5))) })
</script>

<style scoped>
.keys { width: 100%; min-width: 400px; display: block; }
.key.off { fill: var(--border-strong); }
.key.ok { fill: var(--accent); }
.key.unseen { fill: var(--danger); }
.grip { fill: none; stroke: var(--text); stroke-width: 1.5; cursor: ew-resize; }
.grip:focus { outline: none; stroke: var(--eye); stroke-width: 2.5; }
.edge { stroke: var(--warn); stroke-width: 1.5; stroke-dasharray: 4 3; }
.lbl { font-size: 9px; fill: var(--text-dim); }
</style>
