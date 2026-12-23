<!--
  LoRA 做 RL 实验台: 训练数据最多带来多少 bit, 适配器最多能存多少 bit。
  只讲一件事: SFT 每条样本带回 O(token 数) bit, 策略梯度每个 episode 只带回 O(1) bit (奖励 0/1 时至多 1 bit),
  所以同样的样本数, RL 需要的容量小得多, 秩 1 的 LoRA 可能就够; SFT 数据一多就会超出低秩适配器的容量。
  容量按 "约 2 bit / 参数" (LoRA Without Regret 引用 Allen-Zhu & Li) 估, 是长训练极限下的上界, 不是学习速度。
-->
<template>
  <LabFrame
    title="LoRA 做 RL — 每个 episode 只带回约 1 bit, 需要的容量很小"
    sub="- 模拟什么: 把 LoRA 适配器的存储容量上界 (按每参数约 2 bit 估算) 与训练数据带来的信息量上界画在同一条对数刻度轴上对比。
  SFT 按每 token 约 1 bit 随序列长度增长, 策略梯度 RL 每个 episode 只有一个优势标量, 二值奖励下至多带回 1 bit。
- 图上是什么: 自上而下包含三块视图:
  - 对数刻度对比条: 绿色横条表示当前秩下适配器的比特容量, 橙色横条表示训练数据最多带来的信息量 (橙色横条超过绿色横条表示超出容量上界)。
  - 秩选择方格 (r=1~64): 容量够用的秩显示为绿色, 不够的显示为红色, 带高亮边框的是当前选中的秩。
  - 底部固定实测表: 列出本仓库 train_lora_rl 在小模型上的真实 GRPO 与 SFT 消融结果 (不随上方滑杆变动)。
- 可以做什么: 动手对比两类任务与两种模型规模:
  - 切换「RL / SFT」训练方式与「本仓库玩具 / Llama-3.1-8B」模型规模预设。
  - 点击方格切换秩 r, 或拖动「样本数」与「每条回复 token 数」滑杆观察「数据 / 容量」比值变化。
- 应该看到: 拖动「每条回复 token 数」时, SFT 的橙色横条随之伸缩, RL 的橙色横条保持不动。
  切换到 Llama-3.1-8B 跑 32 万个 RL episode 时, 秩 1 的容量已超出数据信息量十余倍; 而换成相同条数的长回复 SFT 则需要 r=64 才装得下。"
    module="llm_finetune/methods/lora.py"
    run="python -m llm_finetune.run_finetune.lora_rl.train_lora_rl"
    :challenge="{
      ask: '选中「本仓库玩具」与「RL」, 保持样本数 15,360 (对应脚本 60 步 × 每步 256 个 episode), 秩选 r=1。\n1. 按上方的容量估算, r=1 装得下这批数据吗?\n2. 对照底部实测表, RL pass@1 最高的是哪一臂 (可训参数多少)? 标准 LoRA r=1 追上全参了吗?\n3. 上界估算与实测结果为什么并不矛盾?',
      answer: '结论: 按上界估算 r=1 装不下 (数据 / 容量 = 3.16), 但实测仅训 320 个 norm 参数就拿到了最高 pass@1 (0.502); 两者不矛盾, 因为比特估算给出的是宽松上界, 且容量够用只是学得动的必要条件。\n1. 上界核算: 15,360 个 episode 按每条 1 bit 计为 15,360 bit; r=1 的 LoRA 有 2,432 个参数 (容量 4,864 bit), 按该估算需到 r=4 才够装。\n2. 实测对照: RL pass@1 最高的是「只训 norm」(0.502, 仅 320 个参数); 标准 LoRA r=1 仅为 0.193, 未追上全参的 0.324。\n3. 两层原因解释差异:\n- 实际有效信息远低于上界: 二值奖励熵本就小于 1 bit, 组内全对或全错的题目优势为 0, 且不同 episode 信息高度重复; 60 步 GRPO 在这里主要只是把采样分布变尖锐 (各臂贪心 EM 均未明显上升)。\n- 冻结位置限制了优化路径: LLaMA 在 lm_head 前有 RMSNorm, 输出 logits 的整体尺度由 norm 增益控制; 标准 LoRA 冻结了 norm 增益, 给 r=1 额外放开这 320 个增益后 pass@1 即从 0.193 升至 0.301。',
    }"
  >
    <template #controls>
      <div class="row">
        <button v-for="(m, k) in MODES" :key="k" type="button" :class="{ active: mode === k }" @click="mode = k">{{ m }}</button>
        <button v-for="(p, k) in PRESETS" :key="k" type="button" :class="{ active: preset === k }" @click="choose(k)">{{ p.name }}</button>
      </div>
      <LabSlider v-model="logN" label="样本数 (SFT 条数 / RL episode 数)" :min="2" :max="7" :step="0.05" :format="(v) => fmtNum(Math.round(10 ** v))" />
      <LabSlider v-model="logT" label="每条回复 token 数" :min="0" :max="4" :step="0.05" :format="(v) => fmtNum(Math.round(10 ** v))" />
    </template>

    <svg viewBox="0 0 640 150" role="img" aria-label="适配器容量与数据信息量的对数刻度对比">
      <text v-for="t in ticks" :key="t" :x="X(t)" y="142" text-anchor="middle" class="t">10^{{ t }}</text>
      <line v-for="t in ticks" :key="'g' + t" :x1="X(t)" :x2="X(t)" y1="20" y2="128" stroke="var(--border)" stroke-dasharray="2 4" />
      <rect x="60" y="30" :width="X(Math.log10(capBits)) - 60" height="30" fill="var(--left)" />
      <rect x="60" y="78" :width="X(Math.log10(dataBits)) - 60" height="30" fill="var(--eye)" />
      <text x="56" y="50" text-anchor="end" class="t">容量</text>
      <text x="56" y="98" text-anchor="end" class="t">数据</text>
      <text :x="X(Math.log10(capBits)) + 6" y="50" class="t">{{ fmtNum(capBits) }} bit</text>
      <text :x="X(Math.log10(dataBits)) + 6" y="98" class="t">{{ fmtNum(dataBits) }} bit</text>
    </svg>

    <div class="cells ranks" role="group" aria-label="选择 LoRA 的秩">
      <button
        v-for="(r, i) in RANKS" :key="r" type="button" class="cell"
        :class="[fits(r) ? 'ok' : 'bad', { on: rank === r }]" :aria-pressed="rank === r" @click="rank = r"
      >r={{ r }}</button>
    </div>

    <table class="cmp">
      <caption>实测, 不随左侧变化 (train_lora_rl, sort 任务, 各配置取 lr 网格里最好的一臂, 单种子)</caption>
      <thead><tr><th></th><th>可训参数</th><th>RL 采样 pass@1</th><th>SFT 贪心 EM</th></tr></thead>
      <tbody>
        <tr v-for="row in MEASURED" :key="row[0]"><td>{{ row[0] }}</td><td class="mono">{{ row[1] }}</td><td class="mono">{{ row[2] }}</td><td class="mono">{{ row[3] }}</td></tr>
      </tbody>
    </table>

    <template #stats>
      <div class="kv"><span>LoRA 参数 (r={{ rank }})</span><b>{{ fmtNum(params) }}</b></div>
      <div class="kv"><span>数据 / 容量</span><b :class="ratio > 1 ? 'bad' : 'good'">{{ ratio < 0.01 ? ratio.toExponential(1) : ratio.toFixed(2) }}</b></div>
      <div class="kv"><span>装得下的最小秩</span><b :class="minRank && minRank <= rank ? 'good' : 'bad'">{{ minRank ? 'r=' + minRank : '64 也不够' }}</b></div>
      <div class="lab-note">
        <p>两项比特数均为理论上界: 单个 episode 的奖励熵不到 1 bit, 组内同分的题目也不产生梯度; 每参数 2 bit 是长程训练的容量极限而非收敛速度。这项估算用于判断数量级差异, 具体放开哪些参数仍需结合实测核定。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { fmtNum } from '@/utils/labmath.js'

const MODES = { rl: 'RL (每 episode ≤ 1 bit)', sft: 'SFT (每 token 约 1 bit)' }
// 每层被注入的线性层 [d_in, d_out]: q k v o gate up down (LoRA 注入全部 7 种, 含 MLP)
const PRESETS = {
  toy: { name: '本仓库玩具 (d=64, 2 层)', layers: 2, shapes: [[64, 64], [64, 32], [64, 32], [64, 64], [64, 192], [64, 192], [192, 64]], N: 15360, T: 7 },
  llama: { name: 'Llama-3.1-8B (32 层)', layers: 32, shapes: [[4096, 4096], [4096, 1024], [4096, 1024], [4096, 4096], [4096, 14336], [4096, 14336], [14336, 4096]], N: 320000, T: 1000 },
}
const RANKS = [1, 2, 4, 8, 16, 32, 64]
const BITS_PER_PARAM = 2

const mode = ref('rl'), preset = ref('toy'), rank = ref(1)
const logN = ref(Math.log10(PRESETS.toy.N)), logT = ref(Math.log10(PRESETS.toy.T))
const choose = (k) => { preset.value = k; logN.value = Math.log10(PRESETS[k].N); logT.value = Math.log10(PRESETS[k].T) }

const paramsAt = (r) => PRESETS[preset.value].layers * PRESETS[preset.value].shapes.reduce((s, [a, b]) => s + r * (a + b), 0)
const params = computed(() => paramsAt(rank.value))
const capBits = computed(() => BITS_PER_PARAM * params.value)
// ★ RL 的信息量与回复长度无关: 一个 episode 只有一个优势值
const dataBits = computed(() => 10 ** logN.value * (mode.value === 'rl' ? 1 : 10 ** logT.value))
const ratio = computed(() => dataBits.value / capBits.value)
const fits = (r) => BITS_PER_PARAM * paramsAt(r) >= dataBits.value
const minRank = computed(() => RANKS.find(fits))

const ticks = [2, 4, 6, 8, 10, 12]
const X = (lg) => 60 + (Math.min(Math.max(lg, 1), 12) - 1) / 11 * 560

const MEASURED = [
  ['SFT 起点', '—', '0.186', '0.562'],
  ['全参', '99,648', '0.324', '0.684'],
  ['只训线性层 (norm 冻结)', '98,304', '0.223', '0.672'],
  ['LoRA r=1', '2,432', '0.193', '0.629'],
  ['LoRA r=8', '19,456', '0.221', '0.637'],
  ['LoRA r=1 + norm', '2,752', '0.301', '0.625'],
  ['只训 norm', '320', '0.502', '0.602'],
]
</script>

<style scoped>
.t { font-size: 11px; fill: var(--text-muted); font-family: "SF Mono", Menlo, monospace; }
.ranks { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 14px; }
.ranks .cell { min-width: 52px; cursor: pointer; }
.ranks .cell.on { outline: 2px solid var(--accent); }
.cmp { width: 100%; border-collapse: collapse; font-size: 12px; }
.cmp caption { text-align: left; color: var(--text-muted); padding-bottom: 4px; }
.cmp th, .cmp td { border-bottom: 1px dashed var(--border); padding: 4px 6px; text-align: right; color: var(--text); }
.cmp th:first-child, .cmp td:first-child { text-align: left; color: var(--text-muted); }
</style>
