import { createRouter, createWebHashHistory } from 'vue-router'
import { nextTick } from 'vue'
import { chapterAliases } from '@/data/chapterAliases.js'
import { extraChapters, loadTopics } from '@/data/topics/index.js'
import { loadQuiz } from '@/data/quiz/index.js'
import { stageBy, stages, chapterByRoute } from '@/data/models.js'

// 首页和放映页共享同一个视图，展开时保留已加载的画布和字体。
const tour = () => import('@/components/InteractiveTour.vue')

// meta.stage 用于侧栏分组与面包屑; meta.title 是章节名, 显示在面包屑和标签页标题里。
// 章节名以侧栏为准: 文件末尾会用 models.js 里的 label 覆盖这里的 title, 两边不会各说各的。
const routes = [
  {
    path: '/',
    name: 'home',
    components: { default: () => import('@/views/Home.vue'), tour },
    meta: { title: '主线总览', stage: 'intro', chapter: '序章' },
  },
  {
    path: '/demo',
    name: 'demo',
    components: { tour },
    meta: { title: '交互演示', stage: 'intro' },
  },

  // ── 阶段 1 · llm_basic ────────────────────────────────────────────
  {
    path: '/basic',
    name: 'basic',
    component: () => import('@/views/Basic.vue'),
    meta: { title: '最小可跑闭环', stage: 'basic', chapter: '阶段 1 · llm_basic' },
  },
  {
    path: '/basic/data',
    name: 'basic-data',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '数据与 tokenizer', stage: 'basic', chapter: '阶段 1 · llm_basic' },
  },
  {
    path: '/basic/forward',
    name: 'basic-forward',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'forward 与形状流', stage: 'basic', chapter: '阶段 1 · llm_basic' },
  },
  {
    path: '/basic/backward',
    name: 'basic-backward',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '手写 backward', stage: 'basic', chapter: '阶段 1 · llm_basic' },
  },
  {
    path: '/basic/optim-sample',
    name: 'basic-optim-sample',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'Adam 与采样', stage: 'basic', chapter: '阶段 1 · llm_basic' },
  },

  // ── 阶段 2 · llm_models ───────────────────────────────────────────
  {
    path: '/models',
    name: 'models',
    component: () => import('@/views/Models.vue'),
    meta: { title: '常见模型结构', stage: 'models', chapter: '阶段 2 · llm_models' },
  },
  {
    path: '/attention',
    name: 'attention',
    component: () => import('@/views/Attention.vue'),
    meta: { title: '注意力演进', stage: 'models', chapter: '阶段 2 · llm_models' },
  },
  {
    path: '/position',
    name: 'position',
    component: () => import('@/views/Position.vue'),
    meta: { title: '位置编码', stage: 'models', chapter: '阶段 2 · llm_models' },
  },
  {
    path: '/blocks',
    name: 'blocks',
    component: () => import('@/views/Blocks.vue'),
    meta: { title: 'Block 组装器', stage: 'models', chapter: '阶段 2 · llm_models' },
  },
  {
    path: '/moe',
    name: 'moe',
    component: () => import('@/views/MoE.vue'),
    meta: { title: 'MoE 路由', stage: 'models', chapter: '阶段 2 · llm_models' },
  },
  {
    path: '/models/swa-mtp',
    name: 'models-mtp',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'SWA · MTP · 混合线性', stage: 'models', chapter: '阶段 2 · llm_models' },
  },
  {
    path: '/diffusion',
    name: 'diffusion',
    component: () => import('@/views/Diffusion.vue'),
    meta: { title: '扩散生成', stage: 'models', chapter: '阶段 2 · llm_models' },
  },

  // ── 阶段 3 · llm_train ────────────────────────────────────────────
  {
    path: '/train',
    name: 'train',
    component: () => import('@/views/Train.vue'),
    meta: { title: '规模化训练', stage: 'train', chapter: '阶段 3 · llm_train' },
  },
  {
    path: '/train/batch-ddp',
    name: 'train-batch-ddp',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'batch 与 DDP', stage: 'train', chapter: '阶段 3 · llm_train' },
  },
  {
    path: '/train/model-parallel',
    name: 'train-model-parallel',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'TP / PP 切模型', stage: 'train', chapter: '阶段 3 · llm_train' },
  },
  {
    path: '/train/memory',
    name: 'train-memory',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '状态与显存', stage: 'train', chapter: '阶段 3 · llm_train' },
  },
  {
    path: '/train/precision-stability',
    name: 'train-precision-stability',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '精度与稳定性', stage: 'train', chapter: '阶段 3 · llm_train' },
  },
  {
    path: '/train/moe-seq-parallel',
    name: 'train-moe-seq',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'EP 与序列并行', stage: 'train', chapter: '阶段 3 · llm_train' },
  },
  {
    path: '/train/collectives-loop',
    name: 'train-collectives-loop',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '通信与 full_loop', stage: 'train', chapter: '阶段 3 · llm_train' },
  },

  // ── 阶段 4 · llm_finetune ─────────────────────────────────────────
  {
    path: '/finetune',
    name: 'finetune',
    component: () => import('@/views/Finetune.vue'),
    meta: { title: '微调与对齐', stage: 'finetune', chapter: '阶段 4 · llm_finetune' },
  },
  {
    path: '/finetune/sft',
    name: 'finetune-sft',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'SFT 数据与 loss', stage: 'finetune', chapter: '阶段 4 · llm_finetune' },
  },
  {
    path: '/finetune/lora',
    name: 'finetune-lora',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'LoRA 参数高效微调', stage: 'finetune', chapter: '阶段 4 · llm_finetune' },
  },
  {
    path: '/finetune/dpo',
    name: 'finetune-dpo',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'DPO 偏好对齐', stage: 'finetune', chapter: '阶段 4 · llm_finetune' },
  },
  {
    path: '/finetune/rlhf-grpo-distill',
    name: 'finetune-rlhf',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'RM · GRPO · 蒸馏', stage: 'finetune', chapter: '阶段 4 · llm_finetune' },
  },
  {
    path: '/finetune/runs',
    name: 'finetune-runs',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '选型与落盘', stage: 'finetune', chapter: '阶段 4 · llm_finetune' },
  },

  // ── 阶段 5 · llm_infer ────────────────────────────────────────────
  {
    path: '/infer',
    name: 'infer',
    component: () => import('@/views/Infer.vue'),
    meta: { title: '推理与部署优化', stage: 'infer', chapter: '阶段 5 · llm_infer' },
  },
  {
    path: '/infer/kv-memory',
    name: 'infer-kv-memory',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'KV 与缓存内存', stage: 'infer', chapter: '阶段 5 · llm_infer' },
  },
  {
    path: '/infer/scheduler',
    name: 'infer-scheduler',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '调度与 prefill', stage: 'infer', chapter: '阶段 5 · llm_infer' },
  },
  {
    path: '/infer/decode-control',
    name: 'infer-decode-control',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '解码加速与约束', stage: 'infer', chapter: '阶段 5 · llm_infer' },
  },
  {
    path: '/infer/compute',
    name: 'infer-compute',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '算子与调度开销', stage: 'infer', chapter: '阶段 5 · llm_infer' },
  },
  {
    path: '/infer/engine',
    name: 'infer-engine',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'mini-vLLM 引擎', stage: 'infer', chapter: '阶段 5 · llm_infer' },
  },

  // ── 阶段 6 · llm_agent ────────────────────────────────────────────
  {
    path: '/agent',
    name: 'agent',
    component: () => import('@/views/Agent.vue'),
    meta: { title: 'Agent 应用层', stage: 'agent', chapter: '阶段 6 · llm_agent' },
  },
  {
    path: '/agent/loop',
    name: 'agent-loop',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'Agent loop', stage: 'agent', chapter: '阶段 6 · llm_agent' },
  },
  {
    path: '/agent/tools-permissions',
    name: 'agent-tools-permissions',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '工具与权限', stage: 'agent', chapter: '阶段 6 · llm_agent' },
  },
  {
    path: '/agent/context-memory',
    name: 'agent-context-memory',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '上下文与记忆', stage: 'agent', chapter: '阶段 6 · llm_agent' },
  },
  {
    path: '/agent/extensibility',
    name: 'agent-extensibility',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'Hooks / Skills', stage: 'agent', chapter: '阶段 6 · llm_agent' },
  },
  {
    path: '/agent/state-subagents',
    name: 'agent-state-subagents',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: '持久化与子智能体', stage: 'agent', chapter: '阶段 6 · llm_agent' },
  },
  {
    path: '/agent/full-loop',
    name: 'agent-full-loop',
    component: () => import('@/views/StageTopic.vue'),
    meta: { title: 'mini Agent harness', stage: 'agent', chapter: '阶段 6 · llm_agent' },
  },

  // ── 终章 · 全书索引 ────────────────────────────────────────────────
  {
    path: '/compare',
    name: 'compare',
    component: () => import('@/views/Compare.vue'),
    meta: { title: '总览对照表', stage: 'outro', chapter: '终章' },
  },
  {
    path: '/fast-track',
    name: 'fast-track',
    component: () => import('@/views/FastTrack.vue'),
    meta: { title: '速成路线', stage: 'outro', chapter: '怎么读' },
  },
  {
    path: '/glossary',
    name: 'glossary',
    component: () => import('@/views/Glossary.vue'),
    meta: { title: '术语速查', stage: 'outro', chapter: '终章' },
  },
]

// 兜底: 地址写错、或章节换过路由名时落到这里, 不留一块空白
const notFound = {
  path: '/:pathMatch(.*)*',
  name: 'not-found',
  component: () => import('@/views/NotFound.vue'),
  meta: { title: '没有这一页' },
}

// data/topics/*.js 里声明的扩展章节 -> 自动生成路由: 'train-muon' => /train/muon
for (const [stage, chapters] of Object.entries(extraChapters)) {
  for (const c of chapters) {
    if (routes.some((r) => r.name === c.route)) continue
    const st = stageBy[stage]
    routes.push({
      path: '/' + c.route.replace('-', '/'),
      name: c.route,
      component: () => import('@/views/StageTopic.vue'),
      meta: { title: c.label, stage, chapter: `阶段 ${st.idx} · ${st.code.replace('/', '')}` },
    })
  }
}

// 章节名只认侧栏那一份: 章节用 chapters[].label, 阶段总览页用阶段名
for (const s of stages) {
  const titles = [[s.route, s.title], ...(s.chapters || []).map((c) => [c.route, c.label])]
  for (const [name, title] of titles) {
    const r = routes.find((x) => x.name === name)
    if (r) {
      r.meta.title = title
      const chapter = chapterByRoute[name]
      if (chapter) Object.assign(r.meta, { number: chapter.number, groupId: chapter.groupId, groupTitle: chapter.groupTitle })
    }
  }
}

for (const [name, alias] of Object.entries(chapterAliases)) {
  routes.push({ name, path: '/' + name.replace('-', '/'), redirect: to => ({ name: alias.route, hash: to.hash || '#' + alias.anchor, query: to.query }) })
}

const router = createRouter({
  history: createWebHashHistory(),
  routes: [...routes, notFound],
  // 浏览器后退 / 前进时回到离开时的位置 (从术语表返回, 还在刚才读的那一段); 点链接进新页面才回顶部
  scrollBehavior: async (to, from, saved) => {
    if (saved) return saved
    if (to.hash) {
      await nextTick()
      await document.fonts.ready
      // 等异步实验完成布局，再定位目标段落，防止加载后锚点被顶走。
      for (let i = 0; i < 600; i++) {
        if (router.currentRoute.value.fullPath !== to.fullPath) return false
        const ready = document.getElementById(decodeURIComponent(to.hash.slice(1)))
          && !document.querySelector('.page-enter-active, .page-leave-active, .lab-placeholder[aria-busy="true"]')
        if (ready) break
        await new Promise(requestAnimationFrame)
      }
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
      return { el: to.hash, top: 24 }
    }
    return { top: 0 }
  },
})

// 导航完成前加载当前阶段的数据, 深链接刷新和跨阶段切换走同一条路径。
router.beforeResolve(async (to) => {
  await Promise.all([loadTopics(to.meta.stage), loadQuiz(to.name)])
})

// 标签页标题跟着章节走, 开了一排标签页也分得清
router.afterEach((to) => {
  document.title = to.meta.title ? `${to.meta.title} · LLM 全栈教程` : 'LLM 全栈教程 · LLM Engineering Lab'
})

export default router
