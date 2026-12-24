<template>
  <section class="tour" :class="{ showing }" aria-label="AI 是怎么回答问题的？">
    <header class="tour-heading" :inert="showing">
      <h1 class="page-title">LLM 全栈 · 主线总览</h1>
      <RouterLink v-if="resume" :to="{ name: resume.route }" :title="resume.label">继续上次阅读 →</RouterLink>
      <p class="tour-caption">交互演示· AI是怎么回答问题的</p>
    </header>

    <div ref="stage" class="stage" :class="{ ready }">
      <nav v-if="showing" class="tour-bar" aria-label="演示与教程">
        <button type="button" @click="exit" title="退出演示 (Esc)">
          <span aria-hidden="true">←</span> {{ fromChapter ? '返回本章' : '返回教程' }}
        </button>
        <ReadingToggle v-if="stageId" :lesson="stageId === 'basic'" />
        <RouterLink v-else-if="chapter && chapter.route !== previous" :to="{ name: chapter.route }">
          <span>阅读</span><strong>{{ chapter.label }}</strong> →
        </RouterLink>
      </nav>
      <TourSpread :stage="stageId" :slide="slide" expanded>
        <iframe ref="frame" data-loop :data-chapter="fromChapter ? '' : null" :key="source" :src="source"
                :lab.prop="episode && episode.id === previous ? (episode.course ? stageSessions[episode.id] : basicSession) : null"
                :title="episode ? episode.name + ' 交互演示' : '明天去杭州，要带伞吗？交互演示'"
                :inert="!showing" :tabindex="showing ? 0 : -1" allowfullscreen
                @loop-ready="start" @loop-exit="exit" @loop-scene="onScene" @loop-open="openChapter" />
        <template #loading>
          <span v-if="showing && !ready" class="loading" role="status">正在加载演示…</span>
        </template>
      </TourSpread>
      <!-- 封面上沿可能已在视口之外。点击时先无滚动地聚焦，保留路由要记录的阅读位置。 -->
      <RouterLink v-if="!showing" :to="{ name: 'demo' }" class="cover"
                  @mousedown.left="$event.currentTarget.focus({ preventScroll: true })">
        <div class="question">
          <h2>明天去杭州，要带伞吗？</h2>
          <p>AI 怎么知道下雨要带伞？<br>它又怎么知道明天会不会下雨？</p>
        </div>
        <span class="start">
          <svg viewBox="0 0 16 16" width="15" height="15" fill="currentColor" aria-hidden="true">
            <path d="M3 2.7C3 1.7 4.1 1 5 1.6l9 5.3c.8.5.8 1.7 0 2.2l-9 5.3c-.9.6-2-.1-2-1.1Z" />
          </svg>
          开始交互演示
        </span>
      </RouterLink>
    </div>
  </section>
</template>

<script setup>
import { computed, ref, shallowRef, watch, nextTick, onMounted, onBeforeUnmount } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { chapterByRoute, learningPath } from '@/data/models.js'
import { useProgress } from '@/composables/useProgress.js'
import { basicSession, stageSessions, tours, episodeUrl } from '@/data/episodes.js'
import loopUrl from '@/assets/Loop.html?url'
import TourSpread from './TourSpread.vue'
import ReadingToggle from './ReadingToggle.vue'

const route = useRoute()
const router = useRouter()
const { state } = useProgress()
const resume = computed(() => learningPath.find(p => p.route === state.last))
const showing = computed(() => route.name === 'demo')
const stage = ref(null)
const frame = ref(null)
const ready = ref(false)
const chapter = ref(null)
const episode = computed(() => showing.value && tours.find(e => e.id === route.query.episode))
const stageId = computed(() => episode.value?.course || episode.value?.id === 'basic' ? episode.value.id : undefined)
const slide = shallowRef(null)
const source = computed(() => episode.value ? episodeUrl(episode.value) : loopUrl)
let currentScene = 0, currentStep = 1
watch(source, () => {
  ready.value = false
  chapter.value = null
  slide.value = null
  currentScene = 0
  currentStep = 1
}, { flush: 'sync' })

// 序章沿用数字幕号，专题用稳定的场景标识。首页与序章继续共享画布。
function requestedScene() {
  return episode.value ? route.query.scene : Number(route.query.scene)
}
function requestedStep() {
  return episode.value ? Number(route.query.step ?? 1) : 1
}
function initialScene() {
  return episode.value ? (episode.value.start || 'simple') : 1
}
const previous = computed(() => {
  const back = showing.value && window.history.state?.back
  return back ? router.resolve(back).name : null
})
const fromChapter = computed(() => !!chapterByRoute[previous.value])

function exit() {
  if (!showing.value) return
  if (previous.value && previous.value !== 'demo') router.back()
  else router.replace({ name: 'home' })
}
function onKey(event) {
  if (event.key === 'Escape') exit()
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))

function onScene(event) {
  slide.value = event.detail
  const { scene, chapter: name, step = 1 } = event.detail
  chapter.value = chapterByRoute[name] || learningPath.find(p => p.route === name)
  if (!showing.value || (currentScene === scene && currentStep === step)) return
  currentScene = scene
  currentStep = step
  // 只替换当前历史记录，分享链接或从章节后退时都能直接回到这一幕。
  if (scene !== (requestedScene() || initialScene()) || step !== requestedStep()) {
    const query = { ...route.query, scene }
    if (episode.value) query.step = step > 1 ? step : undefined
    router.replace({ name: 'demo', query })
  }
}
function openChapter(event) {
  const target = learningPath.find(p => p.route === event.detail)
  if (target) router.push({ name: target.route })
}
function syncView() {
  if (!ready.value || !frame.value) return
  const scene = requestedScene()
  if (!showing.value) currentScene = 0
  else if (currentScene === (scene || initialScene()) && currentStep === requestedStep()) return
  frame.value.dispatchEvent(new CustomEvent('loop-view', {
    detail: episode.value ? { scene, step: requestedStep() } : { preview: !showing.value, scene, play: !scene },
  }))
}
function start() {
  ready.value = true
  syncView()
}

// 从卡片的实际位置展开；画布始终挂在同一个节点上，键盘和鼠标只在放映中交给它。
watch(() => route.fullPath, async () => {
  if (!stage.value || !['home', 'demo'].includes(route.name)) return
  const before = stage.value.getBoundingClientRect()
  await nextTick()
  syncView()
  if (!stage.value || matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const after = stage.value.getBoundingClientRect()
  if (before.width === after.width || !after.width || !after.height || before.bottom <= 0 || before.top >= innerHeight) return
  const move = 'translate(' + (before.left - after.left) + 'px,' + (before.top - after.top) + 'px)'
  const scale = ' scale(' + before.width / after.width + ',' + before.height / after.height + ')'
  stage.value.animate([
    { transform: move + scale, borderRadius: showing.value ? '20px' : '0' },
    { transform: 'none', borderRadius: showing.value ? '0' : '20px' },
  ], { duration: 540, easing: 'cubic-bezier(.2,.75,.25,1)' })
}, { flush: 'sync' })
</script>

<style scoped>
.tour:not(.showing) { container-type: inline-size; }
.showing .tour-heading { visibility: hidden; transition: visibility 0s .54s; }
.showing::after { content: ''; display: block; aspect-ratio: 16/9; }
.tour-heading { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 4px; margin-bottom: 12px; }
.tour-caption { flex-basis: 100%; margin: 8px 0 0; font-size: 15px; font-weight: 600; color: var(--text); }
.tour-heading h1 { margin: 0; }
.tour-heading a { font-size: 13px; color: var(--text-muted); }
.stage {
  position: relative; isolation: isolate; overflow: hidden; border-radius: 20px; aspect-ratio: 16/9;
  background: linear-gradient(155deg, #c8e3f5, #eff7fc 58%, #d3e6fa); color: #11264b;
  transform-origin: top left;
}
iframe { display: block; border: 0; width: 100%; height: 100%; opacity: 0; }
.ready iframe { opacity: 1; }
.cover {
  position: absolute; inset: 0; display: flex; align-items: center; justify-content: flex-end;
  flex-direction: column; padding: 0 0 3.2%; text-align: center;
}
.cover:hover, .tour-bar a:hover { text-decoration: none; }
.cover:focus-visible { outline: 4px solid #285df0; outline-offset: -5px; border-radius: inherit; }
.question { position: absolute; top: 4%; color: #11264b; }
.question h2 { font-size: clamp(20px, 3.3cqw, 39px); line-height: 1.4; }
.question p { font-size: clamp(13px, 1.75cqw, 21px); color: #425d7b; line-height: 1.6; }
.ready .question { opacity: 0; }
.start {
  display: inline-flex; gap: .65em; align-items: center; color: #fff;
  font-size: clamp(15px, 1.75cqw, 20px); font-weight: 600; letter-spacing: .02em;
  padding: .78em 1.35em; border-radius: 999px; line-height: 1.4;
  background: #2359e6; box-shadow: 0 6px 18px #1744b333, inset 0 1px 0 #ffffff4d;
  transition: transform .22s, background .22s, box-shadow .22s;
}
.cover:hover .start, .cover:focus-visible .start { transform: translateY(-3px); background: #1445cf; box-shadow: 0 10px 24px #1744b347; }
.showing .stage {
  position: fixed; inset: 0; z-index: 60; display: flex; flex-direction: column; aspect-ratio: auto;
  border-radius: 0; background: #daeafa;
}
.showing .stage { container-type:inline-size }
.showing iframe { flex: 1; min-height: 0; height: auto; }
.tour-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: max(4px, env(safe-area-inset-top)) 2.3vw 4px;
  color:#204675; background: #dceefb; border-bottom: 1px solid #244a7515;
}
.tour-bar button, .tour-bar a {
  display: flex; align-items: center; gap: 8px; padding: 7px 13px; color: #204675; line-height: 1.6;
  background: none; border: 0; border-radius: 99px; font-size: 14px; font-weight: 550; white-space: nowrap;
}
.tour-bar button:hover, .tour-bar a:hover { background: #ffffffb0; }
.tour-bar a { color: #174bbd; min-width: 0; }
.tour-bar strong { overflow: hidden; text-overflow: ellipsis; font-weight: inherit; }
.loading { position: absolute; inset: 50% 0 auto; text-align: center; }
@container (max-width: 739px) {
  .tour-heading { margin-bottom: 14px; }
  .tour-heading h1 { font-size: 21px; }
  .tour:not(.showing) .stage { aspect-ratio: auto; padding: 122px 0 83px; border-radius: 16px; }
  .tour:not(.showing) iframe { height: 56.25cqw; mask-image: linear-gradient(transparent, #000 12%, #000 91%, transparent); }
  .ready .question { opacity: 1; }
  .question { top: 22px; }
  .question h2 { font-size: clamp(18px, 6cqw, 26px); }
  .question p { margin-top: 6px; font-size: clamp(13px, 4cqw, 16px); }
  .cover { padding-bottom: 22px; }
}
@media (max-width: 739px) {
  .tour-bar { gap: 4px; }
  .tour-bar button, .tour-bar a { padding: 8px; font-size: 13px; gap: 5px; }
}
</style>
