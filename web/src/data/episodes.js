import { chapterGroups } from './chapterGroups.js'

// 顺序只用于显示。每幕用稳定的 id 分享，插入新幕不改变链接。
function episode(id, name, color, question, scenes) {
  return { id, name, color, question, scenes }
}

function scene(id, title, chapter, entry = false) {
  return { id, title, chapter, entry }
}

export const episodes = [
  episode('kv', 'KV Cache', '#6540be', '加个「吗」，要算几个词？', [
    scene('notes', '只多了一个「吗」，前面还要重算吗？', 'infer-kv-memory'),
    scene('words', 'AI 写下一个词时，会留下什么？', 'models-generation', true),
    scene('repeat', '不留笔记，哪些词得反复算？', 'infer-kv-memory'),
    scene('reuse', '留了笔记，能省下多少次计算？', 'infer-kv-memory', true),
    scene('size', '对话变长，笔记要多占多少空间？', 'infer-kv-footprint', true),
    scene('heads', '几个人共用笔记，能省几本？', 'infer-kv-footprint'),
    scene('queue', '明明有空格，为什么还得排队？', 'infer-kv-memory'),
    scene('pages', '一次只领几格，能挤下三个人吗？', 'infer-kv-memory'),
    scene('prefix', '两个人的问题很像，能借用几页笔记？', 'infer-prefix-radix', true),
    scene('review', '放下三人的笔记，还能空出 8 格吗？', 'infer-kv-memory'),
  ]),
  episode('attention', 'Attention', '#1961cf', '换个问题，重点会变吗？', [
    scene('ask', '同一句话，换个问题该看哪里？', 'attention'),
    scene('clues', '「出门记得带」后面接什么？', 'attention'),
    scene('match', '为什么问天气时，会多看一眼「下雨」？', 'attention', true),
    scene('probability', '一共 100 份注意力，怎么分？', 'attention'),
    scene('mix', '看的是同一个词，带回的内容能变吗？', 'attention'),
    scene('mask', '练习填空时，要不要遮住答案？', 'attention'),
    scene('position', '两个词一起往后挪，间隔变了吗？', 'position', true),
    scene('heads', '能一边找天气，一边找时间吗？', 'attention'),
    scene('review', '换个开头，试着猜下一个词', 'attention'),
  ]),
  episode('ddp', 'DDP · All-Reduce', '#007b72', '两台电脑，怎么一起教 AI？', [
    scene('recipe', '两家店，怎样一起改一份配方？', 'train-batch-ddp'),
    scene('batch', '同样 8 份建议，分给几张卡算？', 'train-batch-ddp', true),
    scene('micro', '一次只能看两份，怎么算出总平均？', 'train-batch-ddp'),
    scene('diverge', '如果每张卡都按自己的建议改呢？', 'train-batch-ddp'),
    scene('reduce', '沿着箭头，把四个数加起来', 'train-collectives-loop', true),
    scene('gather', '算出了总和，怎么让每张卡都知道？', 'train-collectives-loop'),
    scene('update', '总和是 16，每份平均是多少？', 'train-batch-ddp'),
    scene('weight', '每张卡分到的任务不一样多呢？', 'train-batch-ddp'),
    scene('review', '四张卡算得一样，就一定算对了吗？', 'train-batch-ddp'),
  ]),
]

// 同一个第一阶段 HTML。章节号供离线目录使用，URL 只用稳定的 id。
export const basicTour = {
  id: 'basic', name: '让模型学会 hello', start: 'overview',
  scenes: [
    { id: 'overview', no: '1.0', title: '全程', chapter: 'basic' },
    { id: 'data', no: '1.1.1', title: '数据', chapter: 'basic-data', entry: true },
    { id: 'forward', no: '1.1.2', title: '前向', chapter: 'basic-forward', entry: true },
    { id: 'backward', no: '1.2.1', title: '反向', chapter: 'basic-backward', entry: true },
    { id: 'optim', no: '1.2.2', title: '更新与生成', chapter: 'basic-optim-sample', entry: true },
  ],
}
// 只把路由索引放入站点入口。图、计算与自测随对应阶段的独立 HTML 加载。
function stage(id, number, name) {
  const chapters = chapterGroups[id].flatMap((g,i) => g.routes.map((chapter,j) => ({
    id: chapter, chapter, group: g.title, no: [number,i+1,j+1].join('.'), entry: true,
  })))
  return { id, name, course: true, start: 'overview', scenes: [
    { id: 'overview', chapter: id, no: number+'.0' }, ...chapters,
    { id: 'review', chapter: id, no: number+'.0' },
  ] }
}

export const stageTours = [
  stage('models', 2, '搭出一台会看图的模型'),
  stage('train', 3, '把一次训练分给多张卡'),
  stage('finetune', 4, '让模型学会答题'),
  stage('infer', 5, '让更多人同时收到回答'),
  stage('agent', 6, '让助手查证、行动和复核'),
]
export const tours = [basicTour, ...stageTours, ...episodes]

// 总览内嵌和展开后的两个 iframe 共享本次实验。章节直达和离线打开仍独立初始化。
export const basicSession = { choices: new Map() }

export const stageSessions = Object.fromEntries(stageTours.map(t => [t.id, {}]))

export function episodeRoute(episode, scene, step=1) {
  return { name: 'demo', query: { episode: episode.id, ...(scene && { scene: scene.id }), ...(step > 1 && { step }) } }
}

export function episodeUrl(episode) {
  const version = import.meta.env.TOUR_VERSIONS?.[episode.id] || 'dev'
  return import.meta.env.BASE_URL + 'tours/' + episode.id + '.html?v=' + version
}
