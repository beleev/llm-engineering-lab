<!--
  中文检索: 字符 bigram 分词 + BM25 式 idf (对应 llm_agent/core/utils.py:tokenize 与 core/retrieval.py:TfidfIndex)。
  只讲一件事: 分词器只认 [a-z0-9]+ 时, 中文查询的得分恒为 0 —— 检索质量先死在分词上。
-->
<template>
  <LabFrame
    title="中文检索 — 分词器不认中文时, 检索为什么整个失效"
    sub="- 模拟什么: 复现 m08 demo 在 8 篇中英文文档 (6 篇英文、2 篇中文) 上的 TF-IDF 余弦检索流程, 对比分词器与 idf 公式对跨语言召回和排序的影响。
- 图上是什么: 上下两部分分别展示分词特征与候选文档排序:
  - 顶部 token 序列行: 列出当前查询切出的各个 token 及其下方 idf 权重; 显示为灰色并注明「语料外」的 token 在 8 篇文档中均未出现, 不参与相似度计分。
  - 下方文档排名列表: 按余弦相似度 (0~1) 降序排列候选文档; 悬停或点击任一查询 token 时, 包含该词项的文档行会高亮黄色外框。
- 可以做什么: 动手试三组对比:
  - 点击三个预设查询按钮或在输入框自由修改查询文本。
  - 在「英文按词 + 中文 bigram」与「只认 [a-z0-9]+ (反例)」两种分词器之间切换。
  - 点击「idf: …」切换 BM25 式与平滑式权重公式, 并点击不同查询 token 查看右侧文档频数 df。
- 应该看到: 默认查询「显存碎片怎么解决」在 bigram 分词下切出 7 个 token,「分页注意力」排第 1 名; 切到「只认 [a-z0-9]+」后分词结果为空, 全部文档得分归 0。
  切到英文查询「how does the model manage memory fragmentation」时, 罕见词 fragmentation 的 idf (1.79) 远高于常见词 the (0.33), 把正确文档压过堆满常见词的 faq。"
    module="llm_agent/m08"
    run="python -m llm_agent.m08_retrieval.demo"
    :challenge="{
      ask: '选用「只认 [a-z0-9]+」分词器检索「显存碎片怎么解决」时, top-1 文档的得分是多少?\n切换为中文 bigram 分词器后, 为什么「显存」这一 token 的 idf 权重低于「碎片」?',
      answer: '结论: 只识别英文字符时 top-1 得分为 0; 切换为中文 bigram 后,「显存」出现的文档篇数更多 (df=2, 大于「碎片」的 df=1), 因此 idf 权重更低。\n- 英文正则零召回: 正则 [a-z0-9]+ 会过滤全部汉字, 查询切分结果为空, 查询向量为零向量, 与任何文档的余弦相似度都为 0。\n- 中文 bigram 切分: 免词典将「显存碎片」切成「显存」「存碎」「碎片」; 跨词边界的「存碎」落在语料外, 不会误命中无关文档。\n- idf 数值对比:「显存」同时出现在「分页注意力」与「低秩微调」两篇中文文档中 (df=2), 而「碎片」只出现在「分页注意力」中 (df=1)。\n  按 BM25 式 $\\mathrm{idf} = \\ln\\big(1 + (N-\\mathrm{df}+0.5)/(\\mathrm{df}+0.5)\\big)$ 且 $N=8$ 计算, df=1 得 1.79, df=2 降至 1.28, 越罕见的词区分度权重越高。',
    }"
  >
    <template #controls>
      <div class="ctl">
        <label for="cjk-q">查询 query</label>
        <input id="cjk-q" v-model="query" type="text" class="mono q" spellcheck="false" />
        <span class="val mono">{{ qTokens.length }} token</span>
      </div>
      <div class="row">
        <button v-for="q in QUERIES" :key="q" type="button" :class="{ active: query === q }" @click="query = q">{{ q }}</button>
      </div>
      <div class="row">
        <button type="button" :class="{ active: bigram }" @click="bigram = true">英文按词 + 中文 bigram</button>
        <button type="button" :class="{ active: !bigram }" @click="bigram = false">只认 [a-z0-9]+ (反例)</button>
        <button type="button" :class="{ active: bm25 }" @click="bm25 = !bm25">idf: {{ bm25 ? 'BM25 式 ln(1+(N−df+.5)/(df+.5))' : '平滑式 ln(N/(1+df))+1' }}</button>
      </div>
    </template>

    <div class="tokens">
      <button
        v-for="(w, i) in qTokens" :key="i" type="button" class="tok mono" :class="{ oov: !(w in index.idf), on: focus === w }"
        @mouseenter="hover = w" @mouseleave="hover = ''" @focus="hover = w" @blur="hover = ''" @click="pin = w"
      >{{ w }}<em>{{ w in index.idf ? index.idf[w].toFixed(2) : '语料外' }}</em></button>
      <span v-if="!qTokens.length" class="empty">分词结果为空: 查询向量是零向量, 所有文档得分都是 0</span>
    </div>
    <div v-for="(d, i) in ranked" :key="d.title" class="doc" :class="{ top: i === 0 && d.score > 0, hit: focus && d.tf[focus] }">
      <span class="mono rank">#{{ i + 1 }}</span>
      <span class="mono title">{{ d.title }}</span>
      <span class="track"><span class="fill" :style="{ width: d.score * 100 + '%' }" /></span>
      <span class="mono score">{{ d.score.toFixed(2) }}</span>
    </div>

    <template #stats>
      <div class="kv"><span>top-1 (排第一的文档)</span><b class="small" :class="ranked[0].score > 0 ? 'good' : 'bad'">{{ ranked[0].score > 0 ? ranked[0].title : 'no matches' }}</b></div>
      <div class="kv"><span>top-1 的余弦得分</span><b :class="ranked[0].score > 0 ? '' : 'bad'">{{ ranked[0].score.toFixed(2) }}</b></div>
      <div class="kv"><span>得分大于 0 的文档</span><b>{{ ranked.filter((d) => d.score > 0).length }} / {{ ranked.length }}</b></div>
      <div class="kv"><span>「{{ focus || '—' }}」的 df (出现在几篇里)</span><b>{{ focus ? (index.df[focus] || 0) : '—' }}</b></div>
      <div class="lab-note">
        <p>这里计算的仍是 TF-IDF 向量余弦相似度, 仅在逆文档频率项上采用了 BM25 的平滑 idf 公式; 完整的 BM25 排序还包含词频饱和参数 k1 与篇幅长度归一化参数 b (见 RAG 一章)。</p>
        <p>词频稀疏检索只做字面匹配, 处理不了同义替换。后续升级为稠密语义检索时只需替换底层向量化函数 embed(), 工具名 search_docs 与参数 Schema 不变, 主循环无需修改。</p>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'

// 与 llm_agent/m08_retrieval/demo.py 的 DOCS 相同
const DOCS = {
  paged_attention: 'paged attention fixes memory fragmentation in the kv cache with block tables, like virtual memory pages for the model.',
  kv_cache: 'how does decode stay fast: the kv cache is the model memory of past keys and values.',
  faq: 'how does the model work, how does the team manage the model, and how does the budget get set.',
  lora: 'how does the team manage finetuning cost: lora trains low rank adapters for the model.',
  dpo: 'how does the team manage alignment: dpo tunes the model on preference pairs, no reward model.',
  sampling: 'how does the model pick the next token: temperature and top k control randomness.',
  分页注意力: '分页注意力用块表管理 KV 缓存, 解决显存碎片问题, 思路类似操作系统的虚拟内存分页。',
  低秩微调: 'LoRA 只训练低秩适配器, 可训练参数不到百分之一, 显存占用大幅下降。',
}
const QUERIES = ['显存碎片怎么解决', 'how does the model manage memory fragmentation', 'LoRA 显存占用']
const query = ref(QUERIES[0]), bigram = ref(true), bm25 = ref(true), hover = ref(''), pin = ref('')

// ★ utils.py:tokenize —— 英文按词; 中文连续段切成相邻两字的 bigram (单字段保留该字)
const tokenize = (text) => {
  const out = []
  for (const run of text.toLowerCase().match(/[a-z0-9]+|[一-鿿]+/g) || []) {
    if (/[a-z0-9]/.test(run[0])) out.push(run)
    else if (bigram.value) for (let i = 0; i < Math.max(1, run.length - 1); i++) out.push(run.slice(i, i + 2))
  }
  return out
}
const count = (tokens) => tokens.reduce((tf, w) => ((tf[w] = (tf[w] || 0) + 1), tf), {})

const index = computed(() => {
  const N = Object.keys(DOCS).length, df = {}
  const tfs = Object.entries(DOCS).map(([title, body]) => ({ title, tf: count(tokenize(`${title} ${body}`)) }))
  tfs.forEach(({ tf }) => Object.keys(tf).forEach((w) => (df[w] = (df[w] || 0) + 1)))
  const idf = Object.fromEntries(Object.entries(df).map(([w, c]) => [w, bm25.value ? Math.log(1 + (N - c + 0.5) / (c + 0.5)) : Math.log(N / (1 + c)) + 1]))
  return { tfs, df, idf }
})
// 归一化的稀疏向量; 权重 (1+ln tf)·idf: 同一个词重复 3 次不该有 3 倍话语权; 语料外的词直接丢
const vec = (tf, idf) => {
  const v = Object.fromEntries(Object.entries(tf).filter(([w]) => w in idf).map(([w, c]) => [w, (1 + Math.log(c)) * idf[w]]))
  const norm = Math.sqrt(Object.values(v).reduce((s, x) => s + x * x, 0)) || 1
  return Object.fromEntries(Object.entries(v).map(([w, x]) => [w, x / norm]))
}
const qTokens = computed(() => tokenize(query.value))
// 读数盯住的 token: 悬停的优先, 其次是点过的, 都没有就取查询的第一个。不悬停时 df 也有数
const focus = computed(() => hover.value || (qTokens.value.includes(pin.value) ? pin.value : qTokens.value[0] || ''))
const ranked = computed(() => {
  const { tfs, idf } = index.value
  const q = vec(count(qTokens.value), idf)
  return tfs.map(({ title, tf }) => {
    const d = vec(tf, idf)
    return { title, tf, score: Object.keys(q).reduce((s, w) => s + q[w] * (d[w] || 0), 0) }
  }).sort((a, b) => b.score - a.score)
})
</script>

<style scoped>
.q { min-height: 32px; min-width: 0; background: var(--bg-elev); color: var(--text); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 0 8px; font-size: 12px; }
.tokens { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 12px; min-height: 44px; }
.tok { display: flex; flex-direction: column; align-items: center; min-height: 0; padding: 3px 8px; font-size: 12px; border: 1px solid var(--accent); border-radius: 4px; background: var(--accent-soft); color: var(--text); }
.tok em { font-style: normal; font-size: 9px; color: var(--text-dim); }
.tok.oov { border-color: var(--border); background: none; color: var(--text-dim); }
.tok.on { outline: 2px solid var(--warn); }
.empty { font-size: 12px; color: var(--danger); align-self: center; }
.doc { display: grid; grid-template-columns: 26px 120px 1fr 40px; gap: 8px; align-items: center; padding: 4px 6px; border-radius: 4px; font-size: 12px; color: var(--text-muted); }
.doc.top { color: var(--text); background: var(--accent-soft); }
.doc.hit { outline: 1px solid var(--warn); }
.rank { color: var(--text-dim); font-size: 11px; } .title { font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.track { height: 8px; border-radius: 4px; background: var(--border); overflow: hidden; } .fill { display: block; height: 100%; background: var(--accent); }
.score { text-align: right; }
.small { font-size: 12px !important; text-align: right; }
</style>
