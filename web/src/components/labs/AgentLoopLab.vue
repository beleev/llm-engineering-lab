<!--
  Agent loop 步进器 (对应 llm_agent/core/agent.py 的 Agent.run)。
  只讲一件事: loop 就是"往 messages 里追加 content block", 而每次问模型都要重发整个列表。
-->
<template>
  <LabFrame
    title="Agent loop — 消息列表怎么一块一块长出来, 每问一次模型为什么都要重发全部历史"
    sub="- 模拟什么: 回放最小 Agent 执行两步任务「查一下 kv cache 文档, 再算 16*64」时 messages 列表的逐块增长过程。
  对比串行调用、同轮并行调用与工具报错自愈下的模型请求次数及上下文重发开销。
- 图上是什么: 从上到下对应内存中的 messages 列表:
  - 外层消息框: 左上角标明 user 或 assistant 角色, 并标注对应第几次模型调用的输出。
  - 内层内容块: 普通文本、紫色边框的 tool_use (带唯一 id) 与绿色边框的 tool_result (带 tool_use_id); 红色文字表示 is_error=true 的报错返回。
  - 配对高亮: 鼠标悬停或聚焦任意 tool_use / tool_result 时, 配对的另一端会显示黄色外框。
- 可以做什么: 动手试四件事:
  - 开启「并行工具调用」, 让模型在首次回复中同时发出查文档与算术两个 tool_use, 合并进同一条 user 消息回填。
  - 开启「工具出错」, 让模型首次误传参数名 expression (Schema 要求 expr), 观察下一轮如何根据报错修正参数。
  - 将「max_turns」滑杆调小到 1 或 2, 观察任务未完成时主循环如何被硬上限截断。
  - 点击底部播放器「下一步」或拖动进度条, 按 content block 粒度逐步查看右侧统计变化。
- 应该看到: 默认串行配置共调用模型 3 次; 开启并行后降至 2 次; 开启工具出错后增至 4 次。
  由于每次调用都要重发截至当时的完整历史, 右侧「累计 input tokens」远大于「当前上下文」, 超过 2 倍时显示为红色。"
    module="llm_agent/m01"
    run="python -m llm_agent.m01_agent_loop.demo"
    :challenge="{
      ask: '关闭「并行工具调用」、开启「工具出错」, 并将播放进度拖到末尾。\n模型总共被调用几次? 「累计 input tokens」约为「当前上下文」的多少倍?',
      answer: '结论: 共调用模型 4 次; 累计 input 为 258 token, 最终上下文为 116 token, 累计值约为当前上下文的 2.2 倍。\n四次模型调用依次为:\n1. 第 1 次调用: 发起 search_docs 检索文档。\n2. 第 2 次调用: 发起参数名写错的 calculator 调用 (误传 expression); 执行层未抛异常中断, 而是回填带 is_error 标记的 tool_result。\n3. 第 3 次调用: 模型读取报错详情后将参数名改为 expr 重新调用。\n4. 第 4 次调用: 读取计算结果 1024, 输出最终回答。\n每次推理都要重发 system prompt 与截至当时的全部历史消息, 累计 input 等于 4 次调用各自上下文长度之和, 随轮数增长近似呈平方级累加。\n把报错封装成 tool_result 回填让模型有机会自我修正, 代价是多走一轮就要多付一次全量历史重发开销。',
    }"
  >
    <template #controls>
      <div class="row">
        <button type="button" :class="{ active: parallel }" @click="parallel = !parallel">并行工具调用: {{ parallel ? '开' : '关' }}</button>
        <button type="button" :class="{ active: toolError }" @click="toolError = !toolError">工具出错 (参数名写错): {{ toolError ? '开' : '关' }}</button>
      </div>
      <LabSlider v-model="maxTurns" label="max_turns (轮数上限)" :min="1" :max="6" />
      <StepPlayer :stepper="stepper" :label="`已揭开 block ${stepper.step.value + 1}/${frames.length}`" />
    </template>

    <div class="msgs">
      <div v-for="(m, i) in visible" :key="i" class="msg" :class="m.role">
        <span class="role mono">{{ m.role }}<em v-if="m.call"> · 第 {{ m.call }} 次模型调用的输出</em></span>
        <button
          v-for="(b, j) in m.blocks" :key="j" type="button" class="block mono"
          :class="[b.type, { err: b.is_error, linked: hoverId && (b.id === hoverId || b.tool_use_id === hoverId) }]"
          @mouseenter="hoverId = b.id || b.tool_use_id || ''" @mouseleave="hoverId = ''"
          @focus="hoverId = b.id || b.tool_use_id || ''" @blur="hoverId = ''"
        >{{ show(b) }}</button>
      </div>
    </div>

    <template #stats>
      <div class="kv"><span>模型调用次数 (列表被发给模型几次)</span><b>{{ now.calls }}</b></div>
      <div class="kv"><span>当前上下文 (列表 + system prompt)</span><b>{{ now.ctx }} tok</b></div>
      <div class="kv"><span>累计 input tokens (每次调用时的上下文之和)</span><b :class="now.input > 2 * now.ctx ? 'bad' : ''">{{ now.input }}</b></div>
      <div class="kv"><span>结束方式</span><b :class="sim.forced ? 'bad' : 'good'">{{ done ? (sim.forced ? 'max_turns 强停' : 'final') : '进行中' }}</b></div>
      <div class="lab-note">
        <p>tool_use 与 tool_result 在消息序列中的配对约束:</p>
        <ul class="pts">
          <li>tool_result 放在 <b>user</b> 消息里, 靠 tool_use_id 指回 assistant 那条 tool_use。</li>
          <li>每个 tool_use 都必须有一个配对的 tool_result, 真实 API 缺一个就直接拒绝整段历史。</li>
          <li>同一轮发出的多个调用, 它们的结果必须放进同一条 user 消息。</li>
        </ul>
        <p>累计 input 远大于当前上下文, 根源在于模型自身无状态, 每次调用都要重发截至该时刻的完整消息列表。</p>
        <p>对话历史越长, 单轮边际成本越高; 当「累计」超过「当前」的 2 倍时读数显示为红色。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'
import StepPlayer from '@/components/lab/StepPlayer.vue'
import { useStepper } from '@/composables/useStepper.js'

const parallel = ref(false)
const toolError = ref(false)
const maxTurns = ref(6)
const hoverId = ref('')

const SYSTEM = 'You are a small teaching agent.'
const DOC = '[0.62] kv_cache: the kv cache is the model memory of past keys and values, decode becomes incremental.'
// 与 core/utils.py:estimate_tokens 同一个粗估: 中文 1 字/token, 其余 4 字符/token
const est = (s) => { const cjk = (s.match(/[一-鿿]/g) || []).length; return cjk + Math.floor((s.length - cjk + 3) / 4) }
const flat = (b) => (b.type === 'text' ? b.text : b.type === 'tool_use' ? `[tool_use ${b.name} ${JSON.stringify(b.input)}]` : String(b.content))
const show = (b) => (b.type === 'text' ? b.text
  : b.type === 'tool_use' ? `tool_use  id=${b.id}  ${b.name}(${JSON.stringify(b.input)})`
    : `tool_result  tool_use_id=${b.tool_use_id}  is_error=${b.is_error}  ${b.content}`)

// 工具执行: 参数先过 JSON Schema 校验, 失败也回填成 is_error 结果 (tools.py: ToolRegistry.execute)
const execute = (name, input) => {
  if (name === 'search_docs') return { content: DOC, is_error: false }
  if (!('expr' in input)) return { content: "INVALID_ARGS: missing required 'expr'; unexpected 'expression'", is_error: true }
  return { content: '16*64 = 1024', is_error: false }
}

const sim = computed(() => {
  // 脚本化的"模型": 每个元素是一次模型调用想发出的 tool_use 列表
  const search = { name: 'search_docs', input: { query: 'kv cache' } }
  const bad = { name: 'calculator', input: { expression: '16*64' } }
  const good = { name: 'calculator', input: { expr: '16*64' } }
  const calc = toolError.value ? [[bad], [good]] : [[good]]
  const plan = parallel.value ? [[search, ...calc[0]], ...calc.slice(1)] : [[search], ...calc]

  const msgs = [{ role: 'user', blocks: [{ type: 'text', text: '查一下 kv cache 文档, 再算 16*64' }] }]
  const ctxAt = [] // 每次模型调用时的上下文 token 数
  const ctx = () => est(SYSTEM) + msgs.reduce((s, m) => s + m.blocks.reduce((t, b) => t + est(flat(b)), 0), 0)
  let id = 0, forced = true
  // ★ 这就是 Agent.run: for turn in range(max_turns): 问模型 → final 则返回, 否则执行工具并回填
  for (let turn = 0; turn < maxTurns.value; turn++) {
    ctxAt.push(ctx())
    const uses = plan[turn]
    if (!uses) {
      msgs.push({ role: 'assistant', call: ctxAt.length, blocks: [{ type: 'text', text: 'kv cache 保存历史 K/V 让 decode 增量进行; 16×64 = 1024。' }] })
      forced = false
      break
    }
    const blocks = uses.map((u) => ({ type: 'tool_use', id: `toolu_${String(++id).padStart(4, '0')}`, ...u }))
    msgs.push({ role: 'assistant', call: ctxAt.length, blocks })
    msgs.push({ role: 'user', blocks: blocks.map((b) => ({ type: 'tool_result', tool_use_id: b.id, ...execute(b.name, b.input) })) })
  }
  if (forced) msgs.push({ role: 'assistant', blocks: [{ type: 'text', text: 'stopped: max_turns reached' }] })
  return { msgs, ctxAt, forced, final: ctx() }
})

// 帧 = 逐个 block 揭开
const frames = computed(() => sim.value.msgs.flatMap((m, i) => m.blocks.map((_, j) => [i, j])))
const stepper = useStepper(() => frames.value.length, { interval: 900 })
watch(sim, () => { stepper.pause(); stepper.step.value = frames.value.length - 1 }, { immediate: true })

const visible = computed(() => {
  const [mi, bi] = frames.value[stepper.step.value] || [0, 0]
  return sim.value.msgs.slice(0, mi + 1).map((m, i) => (i < mi ? m : { ...m, blocks: m.blocks.slice(0, bi + 1) }))
})
const done = computed(() => stepper.step.value >= frames.value.length - 1)
const now = computed(() => {
  const calls = visible.value.filter((m) => m.call).length
  const ctxs = sim.value.ctxAt.slice(0, calls)
  const ctx = est(SYSTEM) + visible.value.reduce((s, m) => s + m.blocks.reduce((t, b) => t + est(flat(b)), 0), 0)
  return { calls, ctx, input: ctxs.reduce((a, b) => a + b, 0) }
})
</script>

<style scoped>
.msgs { display: flex; flex-direction: column; gap: 8px; min-height: 320px; }
.msg { border: 1px solid var(--border); border-left-width: 3px; border-radius: var(--radius-sm); padding: 6px 8px; display: flex; flex-direction: column; gap: 4px; }
.msg.user { border-left-color: var(--eye); }
.msg.assistant { border-left-color: var(--accent); }
.role { font-size: 11px; color: var(--text-dim); }
.role em { font-style: normal; color: var(--accent); }
.block { text-align: left; font-size: 11px; line-height: 1.5; min-height: 0; padding: 4px 6px; white-space: pre-wrap; word-break: break-all; background: var(--bg-elev); border: 1px solid var(--border); border-radius: 4px; color: var(--text); cursor: default; }
.block.tool_use { border-color: var(--accent); }
.block.tool_result { border-color: var(--left); }
.block.err { border-color: var(--danger); color: var(--danger); }
.block.linked { outline: 2px solid var(--warn); outline-offset: 1px; }
</style>
