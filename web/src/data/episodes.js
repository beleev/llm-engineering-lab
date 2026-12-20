// 顺序只用于显示。每幕用稳定的 id 分享，调整片长或插入新幕不改变链接。
function episode(id, name, color, scenes) {
  const seconds = scenes.reduce((sum, s) => sum + s.seconds, 0)
  const duration = [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2, '0')).join(':')
  return { id, name, color, seconds, duration, scenes }
}

function scene(id, title, seconds, chapter, entry = false) {
  return { id, title, seconds, chapter, entry }
}

export const episodes = [
  episode('kv', 'KV Cache', '#6540be', [
    scene('words', '为什么聊得越久，显存占得越多？', 10, 'models-generation', true),
    scene('repeat', '每写一个词，都从头读一遍？', 10, 'infer-kv-memory'),
    scene('reuse', '把算过的 K 和 V 留下来', 12, 'infer-kv-memory', true),
    scene('size', '一段对话到底要占多少显存？', 12, 'infer-kv-footprint', true),
    scene('heads', '让几个头共用一份缓存', 12, 'infer-kv-footprint'),
    scene('queue', '还有空位，为什么新请求进不来？', 10, 'infer-kv-memory'),
    scene('pages', '把显存拆成一页一页', 13, 'infer-kv-memory'),
    scene('prefix', '两个人问得很像，能复用到哪儿？', 14, 'infer-prefix-radix', true),
    scene('review', '换你来分配这块显存', 12, 'infer-kv-memory'),
  ]),
  episode('attention', 'Attention', '#1961cf', [
    scene('clues', '「出门记得带」后面接什么？', 10, 'attention'),
    scene('match', '「带」怎么找到有用的线索？', 13, 'attention', true),
    scene('probability', '分数怎样变成一份份权重？', 12, 'attention'),
    scene('mix', '模型把什么带回了当前位置？', 12, 'attention'),
    scene('mask', '要是能偷看后面的答案呢？', 12, 'attention'),
    scene('position', '两个词一起移动，分数会变吗？', 14, 'position', true),
    scene('heads', '同一句话，能同时找两种线索吗？', 12, 'attention'),
    scene('review', '换个前文，再追一次信息流', 11, 'attention'),
  ]),
  episode('ddp', 'DDP · All-Reduce', '#007b72', [
    scene('batch', '分给四张显卡，还是同一次更新吗？', 11, 'train-batch-ddp', true),
    scene('micro', '只有一张卡，也能分批算吗？', 12, 'train-batch-ddp'),
    scene('diverge', '如果每张卡各改各的呢？', 11, 'train-batch-ddp'),
    scene('reduce', '沿着环传三轮，每张卡算完一块', 16, 'train-collectives-loop', true),
    scene('gather', '再传三轮，把完整结果拼回来', 16, 'train-collectives-loop'),
    scene('update', '拿到总和，离更新还差一步', 12, 'train-batch-ddp'),
    scene('weight', '样本分得不均，直接平均还对吗？', 14, 'train-batch-ddp'),
    scene('review', '轮到你让四张卡对齐了', 12, 'train-batch-ddp'),
  ]),
]

export function episodeRoute(episode, scene) {
  return { name: 'demo', query: { episode: episode.id, ...(scene && { scene: scene.id }) } }
}

export function episodeUrl(episode) {
  return import.meta.env.BASE_URL + 'tours/' + episode.id + '.html'
}
