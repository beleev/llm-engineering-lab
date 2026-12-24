// 按实际分镜索引正文。每幕内的数字是原文要点编号，0 取手写章节导读。
// [编号, 起始行] 将同一要点切在自然段边界，逐步阅读时全文只出现一次。
export const readingByAct = {
  basic: [
    [1, 3], [2, [2, 1], [2, 2]],
    [1, [1, 2], 4, [4, 2], [4, 3], [4, 4], [1, 4], [1, 5], [4, 5], 3, [3, 2], [2, 3]],
    [1, 2], [1, [1, 4]],
    [2, [2, 2], [2, 3], [2, 4], [2, 5]],
  ],
  models: [[1, [1, 1]], [2, 4], [0], [0], [0], [1], [1]],
  train: [[1], [4, 5], [1], [[1, 7], [1, 9], [1, 10], [1, 11], 2], [4, 2], [2], [1], [3]],
  finetune: [[1], [3, 2], [1], [1], [3], [1, 2], [3]],
  infer: [
    [1, [1, 1]], [1, 2], [3], [[3, 2]], [[1, 2], 4], [1, 3], [3, [3, 3]], [4],
  ],
  agent: [[1, 4], [1, 2], [2], [2], [2], [1, [1, 3]], [2], [3]],
}

// 主线上的实验也能从技术章直接进入。每个数组从第 1 步开始，
// 数字是正文要点。其余独立实验从本章导读开始，可在同一窗格顺着读。
const labPoints = {
  'basic-data': step => step === 1 ? 1 : step === 1.1 ? 2 : 3,
  'basic-forward': step => {
    if (step === 12) return 1
    if (step === 11 || (step >= 3 && step < 7.2)) return 4
    if (step === 1.3 || (step >= 7.2 && step < 10)) return 3
    return 2
  },
  'basic-backward': step => step === 6 ? 3 : step >= 2.2 ? 2 : 1,
  'basic-optim-sample': step => step >= 4 ? 2 : step > 2 && step < 3 ? 3 : 1,
  'models-multimodal': [2, 1, 4],
  'models-generation': [2, 1, 1, 1],
  'models-dsa': [1, 4, 4],
  'train-data-packing': [4, 4, 5],
  'train-memory': [1, 2, 2, 2, 3, 3, 3],
  'train-batch-ddp': [1, 4, 4],
  'train-pipeline-schedules': [1, 1, 2],
  'train-fault-tolerance': [1, 1, 1, 1],
  'train-eval': [4, 4, 4, 4],
  'finetune-sft': [1, 3, 2],
  'finetune-lora': [2, 1, 1, 1],
  'finetune-rlhf': [1, 1, 1, 2, 2, 2],
  'finetune-dpo': [2, 2, 3, 3],
  'finetune-rlvr': [1, 1, 3],
  'infer-scheduler': [1, 1, 3, 3, 3],
  'infer-kv-memory': [3, 3, 3, 3],
  'infer-prefix-radix': [1, 2, 1, 4],
  'infer-engine': [2, 1, 3, 2],
  'agent-planning': [1, 4, 2, 1],
  'agent-loop': [1, 1, 2, 2, 1],
  'agent-evidence-chain': [3, 2, 2],
  'agent-guardrails': [1, 1, 2],
  'agent-tools-permissions': [1, 2, 2, 2],
  'agent-state-subagents': [1, 1, 1, 1],
  'agent-runtime-reliability': [1, 2, 2],
  'agent-full-loop': [1, 2, 1, 1, 3],
}

export function readingAt(stage, slide) {
  if (!slide.act) {
    const map = labPoints[slide.chapter]
    const point = typeof map === 'function' ? map(slide.step) : map?.[slide.step - 1]
    return { point: point ?? 0 }
  }
  const key = readingByAct[stage][slide.act - 1][slide.part - 1]
  return Array.isArray(key) ? { point:key[0], from:key[1] } : { point:key, from:0 }
}

// 同一章可能跨好几幕。按该段下一次出现的起始行截断，而非按全局步号截断。
export function storyBlocks(stage, pages, article) {
  const blocks = pages.map(frame => ({ ...frame, ...readingAt(stage, frame) }))
  const ends = new Map()
  const seen = new Set()
  for (const block of blocks.slice().reverse()) {
    const { chapter, point, from } = block
    const page = article(chapter)
    const source = point ? page.points[point - 1] : { title:page.title, body:page.tldr }
    const key = chapter + '/' + point
    block.title = from ? '' : source.title
    block.body = source.body.split('\n').slice(from, ends.get(key)).join('\n')
    ends.set(key, from)
    if (!seen.has(chapter)) {
      block.source = page.example
      block.code = page.snippet
      block.codeTitle = page.snippetTitle
      seen.add(chapter)
    }
  }
  return blocks
}

// 由技术章或支线打开时沿用文章顺序。一个段落可以对应多步实验，
// 阅读到它时从第一步讲起，手动逐步操作时保留当前步。
export function chapterBlocks(stage, pages, page) {
  const { tldr, points = [], sections = [], snippet, snippetTitle } = page
  const steps = new Map()
  for (const slide of pages) {
    const { point } = readingAt(stage, slide)
    if (!steps.has(point)) steps.set(point, slide.step)
  }
  const blocks = [{ title:'本章一句话', body:tldr }, ...points,
    ...sections.filter(s => s.tldr).map(s => ({ title:s.title, body:s.tldr }))]
  return blocks.map((block, point) => ({
    ...block, point, chapter:pages[0].chapter, step:steps.get(point),
    ...(point === points.length && { code:snippet, codeTitle:snippetTitle, source:page.example }),
  }))
}
