<!--
  Resume 与隔离 (对应 llm_agent/core/persistence.py:JsonlSessionStore、agent.py 的 resume 分支、subagents.py:DelegateTool)。
  只讲一件事: 磁盘上有, 不等于回到上下文里 —— resume 只带回消息, 权限和子 transcript 都不回来。
  界面分两个区块: ① resume (m06) ② 子 agent 隔离 (m07)。两块各有自己的控件, 互不影响。
-->
<template>
  <LabFrame
    title="Resume — 进程重启后从磁盘恢复会话, 哪些东西回来了, 哪些没有"
    sub="- 模拟什么: 并排对照磁盘上的只追加 JSONL 日志与新进程恢复出的内存上下文, 检验崩溃恢复与权限隔离 (① 区, m06) 以及子智能体长对话隔离 (② 区, m07)。
- 图上是什么: 上下分为 ① Resume 与 ② 子 agent 隔离两个独立区块:
  - ① 左栏 (磁盘 session.jsonl): 绿色左边框表示正常恢复的日志行, 黄色左边框表示未配对的悬空调用或截断半行。
  - ① 右栏 (新进程 agent.messages): 带数字的是从磁盘读回的历史消息, 标「+」的是新进程动态补写或追加的消息, 底部显示新会话调用 write_note 的权限裁决。
  - ② 双横条容量对比: 黄色横条为子 agent 独立落盘的完整 transcript 长度, 绿色横条为父级 lead 的峰值上下文长度。
- 可以做什么: 在两个区块分别验证状态边界:
  - ① 勾选「崩在 tool_use 和 tool_result 之间」「最后一行只写了一半」「resume 重放 session_start」三个故障开关, 点击左栏任意一行查看原始 JSON 与恢复处理方式。
  - ① 切换「新会话的权限门」(default 无人可问、default 有人审批、auto), 观察上次获批的 write_note 在新进程中能否直接放行。
  - ② 拖动「子 agent 读几份文档」(1~5 份), 对比子级与父级 lead 的上下文长度变化。
- 应该看到: ① 同时开启前两个崩溃故障时, 新进程自动跳过末尾半截坏行, 并为悬空 tool_use 补写一条 is_error 占位结果同步落盘; 切到「default · 无人可问」时 write_note 被拒绝, 上一会话的审批不会跟着消息恢复。
  ② 增大子 agent 阅读文档数时黄色横条不断拉长, 而父级 lead 只接收 200 字符上限的摘要, 绿色横条始终停在 107 tok。"
    module="llm_agent/m06 · m07"
    run="python -m llm_agent.m06_persistence_resume.demo"
    :challenge="{
      ask: '把 ① 区的三个故障开关全部勾选, 此时磁盘日志共 7 行。执行 resume 后能从磁盘恢复出几条历史消息?\n再把新会话权限门切到「default · 无人可问」: 上一会话放行过的 write_note 为什么在新会话中被拒绝?',
      answer: '结论: 从磁盘实际恢复出 6 条历史消息, 另加新进程自动补齐的 1 条错误占位结果; write_note 被拒是因为权限门状态不写入 JSONL, 不会随历史消息恢复。\n- 7 行磁盘日志的去向: 前 5 行正常恢复; 第 7 行是强退截断的非法 JSON, load() 捕获 JSONDecodeError 后直接跳过; 第 6 行是崩在执行中途留下的悬空 tool_use, 新进程读回该行后立即补上一条带 is_error 的占位 tool_result 并追加写回 JSONL, 防止真实 API 因缺配对块返回 400 错误 (「重放 session_start」则是未做去重的反例)。\n- 权限不跨会话继承: JSONL 每行只存 role、content 与 name 三个消息字段, 不保存 PermissionGate 配置; 若允许从数据文件直接恢复放行权限, 篡改本地日志即可越权提权。\n同理, hooks、skills、外部已发生的副作用以及子 agent 的独立 transcript 均不会随主会话 resume 回到上下文中。',
    }"
  >
    <template #controls>
      <div class="row">
        <span class="tip">① 故障:</span>
        <button type="button" :class="{ active: dangling }" :aria-pressed="dangling" @click="dangling = !dangling">{{ dangling ? '☑' : '☐' }} 崩在 tool_use 和 tool_result 之间</button>
        <button type="button" :class="{ active: halfLine }" :aria-pressed="halfLine" @click="halfLine = !halfLine">{{ halfLine ? '☑' : '☐' }} 最后一行只写了一半</button>
        <button type="button" :class="{ active: replay }" :aria-pressed="replay" @click="replay = !replay">{{ replay ? '☑' : '☐' }} resume 重放 session_start</button>
      </div>
      <div class="row">
        <span class="tip">① 新会话的权限门:</span>
        <button v-for="g in GATES" :key="g.id" type="button" class="mono" :class="{ active: gate === g.id }" @click="gate = g.id">{{ g.label }}</button>
      </div>
    </template>

    <h4 class="part">① Resume (m06): 磁盘上的行, 哪些回到了新会话</h4>
    <div class="cols">
      <section>
        <h4>磁盘 · session.jsonl <em>只追加, 从不就地改写</em></h4>
        <button
          v-for="r in disk" :key="r.id" type="button" class="line mono" :class="[r.fate, { sel: sel === r.id }]"
          @click="sel = sel === r.id ? -1 : r.id"
        ><span class="no">{{ r.id }}</span>{{ r.text }}</button>
      </section>
      <section>
        <h4>新进程 · resume 出来的 agent.messages</h4>
        <div v-for="(m, i) in resumed" :key="i" class="line mono" :class="{ dup: m.dup, fresh: m.fresh }">
          <span class="no">{{ m.dup || m.fresh ? '+' : i + 1 }}</span>{{ m.text }}
        </div>
        <p class="tip">有编号的是从磁盘恢复的 {{ restored }} 条; 「+」是新进程自己加的。</p>
        <div class="line mono verdict" :class="verdict.ok ? 'ok' : 'deny'">
          <span class="no">门</span>write_note → {{ verdict.text }}
        </div>
      </section>
    </div>

    <p class="detail">{{ detail.tip }}</p>
    <pre v-if="detail.raw" class="raw mono">{{ detail.raw }}</pre>

    <div class="iso">
      <h4 class="part">② 子 agent 隔离 (m07): 和上面的开关无关</h4>
      <LabSlider v-model="docs" label="子 agent 读几份文档" :min="1" :max="5" />
      <h4>磁盘 · child_00_researcher.jsonl <em>落盘可审计, 但不属于 lead 的上下文</em></h4>
      <div class="barrow">
        <span class="bar child" :style="{ width: childTok / SCALE * 100 + '%' }" />
        <span class="mono lbl">{{ childTok }} tok · {{ 3 + docs }} 条消息</span>
      </div>
      <h4>lead 的峰值上下文 <em>子级只交回 1 条摘要, 在 harness 侧硬截断到 200 字符</em></h4>
      <div class="barrow">
        <span class="bar lead" :style="{ width: LEAD / SCALE * 100 + '%' }" />
        <span class="mono lbl">{{ LEAD }} tok · 含 1 条摘要</span>
      </div>
    </div>

    <template #stats>
      <div class="kv"><span>① 磁盘行数</span><b>{{ disk.length }}</b></div>
      <div class="kv"><span>① 从磁盘恢复出的消息 (少于行数时显示为红色)</span><b :class="restored < disk.length ? 'bad' : ''">{{ restored }}</b></div>
      <div class="kv"><span>① 跳过的坏行 / 补的占位结果</span><b>{{ +halfLine }} / {{ +dangling }}</b></div>
      <div class="kv"><span>② 子 agent 峰值 / lead 峰值 (lead 更小时显示为绿色)</span><b :class="LEAD < childTok ? 'good' : 'bad'">{{ childTok }} / {{ LEAD }} tok</b></div>
      <div class="lab-note">
        <p><b>resume 回来了的:</b></p>
        <ul class="pts">
          <li>消息本身 (含 tool_use / tool_result 的配对)。</li>
          <li>tool_use id 的续号起点 (新调用从 toolu_0002 往下编, 不和旧的撞号)。</li>
        </ul>
        <p><b>没回来的:</b></p>
        <ul class="pts">
          <li>权限模式和上次的审批结果: JSONL 里没有这个字段, 新会话自己建门。</li>
          <li>hooks 和 skills: 由新进程自己装。</li>
          <li>工具在外面留下的改动 (写过的文件、发过的请求): 存储管不着, resume 不会回滚也不会重放。</li>
          <li>子 agent 的 transcript: 它在磁盘上可以审计, 但从来不属于 lead 的上下文。</li>
        </ul>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import LabSlider from '@/components/lab/LabSlider.vue'

const GATES = [
  { id: 'default', label: 'default · 无人可问' },
  { id: 'human', label: 'default · 有人审批' },
  { id: 'auto', label: 'auto' },
]
const replay = ref(false)
const halfLine = ref(false)
const dangling = ref(false)
const gate = ref('default')
const docs = ref(1)
const sel = ref(-1)

// 会话 A 写下的 5 行, 与 m06 demo 的 [JSONL 原文] 逐行对应 (text 为缩写, raw 为原行)
const BASE = [
  { role: 'system', text: 'system  name=session_start  "Policy: answer in Chinese."', raw: '{"role":"system","content":"Policy: answer in Chinese.","name":"session_start"}' },
  { role: 'user', text: 'user  "搜索 agent loop"', raw: '{"role":"user","content":"搜索 agent loop","name":null}' },
  { role: 'assistant', use: true, text: 'assistant  [tool_use toolu_0001 search_docs]', raw: '{"role":"assistant","content":[{"type":"tool_use","id":"toolu_0001","name":"search_docs","input":{"query":"搜索 agent loop"}}],"name":null}' },
  { role: 'user', text: 'user  [tool_result toolu_0001 "agent_loop: …"]', raw: '{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_0001","content":"agent_loop: Agent loop uses messages, tools, permissions and persistence."}],"name":null}' },
  { role: 'assistant', text: 'assistant  "基于工具结果完成：agent_loop…"', raw: '{"role":"assistant","content":"基于工具结果完成：\\nsearch_docs: agent_loop: Agent loop uses messages, tools, permissions and persistence.","name":null}' },
]

const disk = computed(() => {
  const rows = BASE.map((r, i) => ({ ...r, id: i + 1, fate: 'restored' }))
  // 崩在"写下 tool_use"之后、"写下 tool_result"之前: 日志里留下一个没有结果的调用
  if (dangling.value) rows.push({ id: rows.length + 1, role: 'assistant', use: true, fate: 'patched', text: 'assistant  [tool_use toolu_0002 write_note]  ← 崩在这里', raw: '{"role":"assistant","content":[{"type":"tool_use","id":"toolu_0002","name":"write_note","input":{"text":"…"}}],"name":null}' })
  // 进程被 kill 时正写到一半: 这一行不是合法 JSON
  if (halfLine.value) rows.push({ id: rows.length + 1, role: '?', broken: true, fate: 'skipped', text: '(半行) {"role":"user","content":[{"type":"tool_re', raw: '{"role":"user","content":[{"type":"tool_re' })
  return rows
})

const resumed = computed(() => {
  // load(): json.loads 抛 JSONDecodeError 的行跳过, 其余照单全收
  const kept = disk.value.filter((r) => !r.broken)
  const out = kept.map((r) => ({ text: r.text }))
  // ★ Agent.__init__: 最后一条若是悬空的 tool_use, 补一条 is_error 的占位结果并写回 JSONL, transcript 才合法
  if (dangling.value) out.push({ fresh: true, text: 'user  [tool_result toolu_0002 is_error "interrupted: …"]  ← 补上并写回 JSONL' })
  // session_start: 历史里已经有了就不再注入, 否则每次 resume 都会重复注入同一段
  if (replay.value) out.push({ dup: true, text: 'system  name=session_start  ← 又注入了一遍' })
  out.push({ fresh: true, text: 'user  "把刚才的结果写进笔记"  ← 新会话的第一句' })
  return out
})
// 真正从磁盘恢复出来的条数 (不算重放的 session_start、补上的占位结果和新会话的第一句)
const restored = computed(() => resumed.value.length - 1 - (replay.value ? 1 : 0) - (dangling.value ? 1 : 0))

const verdict = computed(() => {
  if (gate.value === 'auto') return { ok: true, text: 'allow (auto: bounded local write): medium 风险直接放行' }
  if (gate.value === 'human') return { ok: true, text: 'allow (human: 重新问了一次, 人批准了)' }
  return { ok: false, text: 'deny (human: 无人可问, fail closed)。上次的"同意"不跟着 resume 回来' }
})

const FATE = {
  restored: '恢复进新会话的上下文。',
  patched: '恢复, 并补上结果。这是崩在 tool_use 与 tool_result 之间留下的悬空调用: 每个 tool_use 都必须有配对的 tool_result。新进程给它补一条 is_error 的占位结果, 同时写回 JSONL, 第二次 resume 读到的也是配好对的。',
  skipped: '被跳过。json.loads 在这一行抛 JSONDecodeError, load() 吞掉异常继续读下一行。坏一行不该让整个会话无法恢复。',
}
const detail = computed(() => {
  const r = disk.value.find((x) => x.id === sel.value)
  if (!r) return { tip: '点左边任意一行, 看它的原始 JSON 和 resume 时的下场。append-only 的意思是: 这些行写下去就永不改变。出事故时能逐行复盘"模型当时要求了什么、harness 放行了什么"。', raw: '' }
  return { tip: `第 ${r.id} 行 (${r.role}): ${FATE[r.fate]}`, raw: r.raw }
})

// 子 agent: 自己的工具集、自己的上下文; 父级只拿一条硬截断到 200 字符的摘要
// docs = 1 时与 m07 demo 一致: child 峰值 279 tok, parent 峰值 107 tok。
// 摘要有上限, 所以子级读得再多 lead 也不涨: lead 比子级小 = 隔离在起作用 (显示为绿色)
const LEAD = 107
const SCALE = 59 + 5 * 220
const childTok = computed(() => 59 + docs.value * 220)
</script>

<style scoped>
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; min-width: 520px; }
.cols > section { min-width: 0; }
.iso { margin-top: 18px; padding-top: 12px; border-top: 1px dashed var(--border-strong); min-width: 300px; }
h4.part { font-size: 13px; color: var(--text); margin: 0 0 10px; }
h4 { font-size: 12px; color: var(--text-muted); font-weight: 500; margin: 0 0 6px; }
h4 em { font-style: normal; color: var(--text-dim); font-size: 11px; }
.iso h4:not(.part) { margin-top: 10px; }
.line { display: block; width: 100%; text-align: left; font-size: 10.5px; line-height: 1.5; padding: 4px 6px; margin-bottom: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; background: var(--bg-elev); border: 1px solid var(--border); border-radius: 3px; color: var(--text-muted); min-height: 0; }
.line .no { display: inline-block; width: 20px; color: var(--text-dim); }
.line.restored { border-left: 3px solid var(--left); }
.line.patched { border-left: 3px solid var(--warn); color: var(--warn); }
.line.skipped { border-left: 3px solid var(--warn); color: var(--warn); }
.line.sel { outline: 2px solid var(--accent); outline-offset: 1px; }
.line.dup { border-color: var(--warn); color: var(--warn); }
.line.fresh { border-color: var(--eye); color: var(--text); }
.line.verdict { white-space: normal; margin-top: 6px; }
.line.verdict.ok { border-color: var(--left); color: var(--text); }
.line.verdict.deny { border-color: var(--danger); color: var(--danger); }
.tip { font-size: 12px; color: var(--text-muted); }
.detail { margin-top: 10px; font-size: 12.5px; color: var(--text-muted); line-height: 1.7; }
.raw { margin-top: 6px; font-size: 10.5px; line-height: 1.6; color: var(--text-dim); background: var(--bg-elev); border: 1px solid var(--border); border-radius: 3px; padding: 6px 8px; white-space: pre-wrap; word-break: break-all; }
.barrow { display: flex; align-items: center; gap: 8px; }
.barrow .lbl { font-size: 11px; color: var(--text-muted); white-space: nowrap; }
.bar { height: 22px; min-width: 6px; border-radius: 3px; display: block; }
.bar.child { background: color-mix(in srgb, var(--warn) 30%, transparent); border: 1px solid var(--warn); }
.bar.lead { background: color-mix(in srgb, var(--left) 30%, transparent); border: 1px solid var(--left); }
@media (max-width: 1200px) { .cols { grid-template-columns: 1fr; min-width: 0; } }
</style>
