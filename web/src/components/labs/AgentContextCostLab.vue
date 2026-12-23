<!-- 对照实验: m23_context_cache。数值由 Python / JS 一致性测试校验。 -->
<template>
  <LabFrame
    class="agent-experiment"
    title="压短了, 就一定省钱吗 — 摘要、缓存与动态状态的综合成本"
    sub="- 模拟什么: 在 m23 的多轮工具对话代价模型上, 把前缀缓存读写费率 (读 ×0.1、写 ×1.25)、动态状态块位置与阈值触发摘要的额外开销合并核算。
  每轮请求由 policy (200 tok)、累积历史 (每轮 +220 tok)、动态状态 (40 tok) 与本轮提问 (20 tok) 拼成; 触发摘要时压缩为 50 tok 并加计 50 输出费。
- 图上是什么: 上方为各轮次按钮, 下方为单轮明细与约束保留情况:
  - 轮次按钮与长度条: 每个按钮显示该轮送入模型的上下文 token 数; 点击任意一轮查看当次费用与相对全会话峰值的比例条。
  - 成本与约束对照: 下方面板并排对比「同位置但不摘要」基线与当前策略总价, 并显示关键约束保留条数及底层未删减的原始审计块数。
- 可以做什么: 调节四项参数验证损益临界点:
  - 切换「动态状态位置」(放在「最前部」还是「历史之后」)。
  - 拖动「会话轮数」(2~10 轮), 并切换「摘要阈值」(不摘要, 或满 2 / 4 / 6 个历史块压缩一次)。
  - 取消勾选「摘要保留范围与禁止事项」, 模拟有损摘要丢掉项目范围与禁止删除约束。
- 应该看到: 默认 6 轮、动态状态在历史之后、阈值 4 块时, 模拟总费用从不摘要的 4925 降至 3202.5 (其中摘要调用占 1327.5), 右侧总费用低于基线时显示为绿色、高于基线时显示为红色。
  把动态状态改放到「最前部」会让不摘要的 6 轮费用涨到 6075; 取消勾选保留约束时总费用分毫不变, 但右侧「约束保留」从 3/3 掉到 1/3。"
    module="llm_agent/m23_context_cache"
    run="python -m llm_agent.m23_context_cache.demo"
    :challenge="{
      ask: '把「会话轮数」调到 2、「摘要阈值」调到 2 个历史块。\n把历史上下文压短之后, 为什么会话总费用反而比不压缩更高?',
      answer: '结论: 生成摘要本身需要额外支付一次模型调用费用, 且压缩后的摘要块会改写历史前缀并触发缓存重写; 2 轮短会话省下的读取费不足以抵消这两笔开销。\n- 摘要调用的直接开销: 第 2 轮前触发摘要时, 虽有首块 policy 命中读缓存, 但新增的两块历史与摘要指令都要按 1.25 倍写缓存计价, 加上固定的 50 输出费, 单次摘要调用就花掉 357.5。\n- 前缀改写成本: 原历史被替换成新 summary 块后不再匹配旧缓存前缀, 第 2 轮请求必须按写缓存价重写该摘要块, 两轮合计从不摘要的 695 升至 840。\n当会话拉长到 6 轮时, 后续多轮少读历史省下的费用累加起来超过摘要成本, 总费用才从 4925 降到 3202.5; 同时取消勾选「保留范围与禁止事项」可以看到, 丢失关键限定的摘要与完整摘要费用完全相同, 成本和正确性必须分开验收。',
    }"
  >
    <template #controls>
      <label
        >动态状态位置
        <select v-model="placement">
          <option value="front">最前部</option>
          <option value="tail">历史之后</option>
        </select></label
      >
      <LabSlider v-model="turns" label="会话轮数" :min="2" :max="10" />
      <label
        >摘要阈值
        <select v-model="threshold">
          <option :value="0">不摘要</option>
          <option :value="2">2 个历史块</option>
          <option :value="4">4 个历史块</option>
          <option :value="6">6 个历史块</option>
        </select></label
      >
      <label><input v-model="keepScope" type="checkbox" />摘要保留范围与禁止事项</label>
    </template>
    <div class="trace" aria-label="每轮请求">
      <button
        v-for="row in result.rows"
        :key="row.turn"
        type="button"
        :class="{ active: selected === row.turn - 1 }"
        @click="selected = row.turn - 1"
      >
        第 {{ row.turn }} 轮<br />{{ row.input }} tok
      </button>
    </div>
    <div class="detail">
      <p>这一轮送进模型 {{ frame.input }} tok, 这一次请求的费用 {{ frame.cost.toFixed(1) }}。</p>
      <div class="meter"><span :style="{ width: (frame.input / result.peak) * 100 + '%' }" /></div>
      <p>同样的状态位置但不摘要, 总价 {{ baseline.cost.toFixed(1) }}; 当前设置的总价 {{ result.cost.toFixed(1) }}。</p>
      <p>任务里有三条约束: 项目范围 A、语言 TypeScript、禁止删除。摘要保住了 {{ result.retained }} 条; 原始审计记录仍有 {{ result.audit_blocks }} 块, 摘要不删它们。</p>
    </div>
    <template #stats>
      <div class="kv">
        <span>模拟总费用 (低于不摘要时显示为绿色)</span
        ><b :class="result.cost < baseline.cost ? 'good' : result.cost > baseline.cost ? 'bad' : ''">{{
          result.cost.toFixed(1)
        }}</b>
      </div>
      <div class="kv">
        <span>其中摘要调用花掉的</span><b>{{ result.summary_cost.toFixed(1) }}</b>
      </div>
      <div class="kv">
        <span>约束保留 (摘要留住了几条)</span><b :class="result.retained === 3 ? 'good' : 'bad'">{{ result.retained }} / 3</b>
      </div>
      <div class="kv">
        <span>峰值上下文 (最大的一次请求)</span><b>{{ result.peak }} tok</b>
      </div>
      <div class="lab-note">
        <p>计费规则直接复用 m19 前缀缓存章节的三档代价模型:</p>
        <ul class="pts">
          <li>命中缓存的前缀每 tok 算 0.1。</li>
          <li>没命中的每 tok 算 1.25。</li>
          <li>每次摘要再固定加 50 (摘要输出 50 tok, 每 tok 算 1)。</li>
        </ul>
        <p>文本块都是固定大小的示意值。</p>
        <p>上述读数并非云厂商实时 API 报价, 亦非真实 tokenizer 切分统计的精确 token 数, 仅用于在同一计价标尺下横向比较不同上下文管理策略的相对成本。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import '@/styles/agent-experiments.css'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import { contextCache } from '@/utils/agent-reliability.js'
const turns = ref(6),
  placement = ref('tail'),
  threshold = ref(4),
  keepScope = ref(true),
  selected = ref(0)
const result = computed(() => contextCache(turns.value, placement.value, threshold.value, keepScope.value))
const baseline = computed(() => contextCache(turns.value, placement.value, 0, true))
const frame = computed(() => result.value.rows[Math.min(selected.value, result.value.rows.length - 1)])
</script>
