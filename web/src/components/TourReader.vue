<template>
  <aside v-if="chapter" class="tour-reader" :aria-label="'同步阅读 · ' + chapter.label">
    <header>
      <svg viewBox="0 0 22 20" width="19" height="18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round">
        <path d="M11 4Q6 1 1 3v13q5-2 10 1 5-3 10-1V3q-5-2-10 1v13"/>
      </svg>
      <strong :title="chapter.label">{{ chapter.number }}　{{ chapter.label }}</strong>
      <RouterLink :to="origin" target="_blank" rel="noopener" title="在新标签页打开完整章节">原文 ↗</RouterLink>
    </header>
    <div v-if="error" class="reader-status" role="alert">正文加载失败。<button @click="load">重新加载</button></div>
    <div v-else-if="!page" class="reader-status" role="status">正在加载正文…</div>
    <article v-else ref="body" class="reader-body" tabindex="0" :aria-label="chapter.label + '正文'" @scroll="trackScroll">
      <section v-for="(block,i) in blocks" :key="i" :data-point="i" :aria-current="i === focus.point ? 'step' : undefined">
        <p v-if="i === focus.point && focus.note" class="bridge" aria-live="polite">{{ focus.note }}</p>
        <h3><span v-if="i && i <= page.points?.length" class="point-num">{{ i }}</span><Tex :text="block.title" /></h3>
        <Prose :text="block.body" />
      </section>
    </article>
    <button v-if="away" class="return-point" type="button" @click="align">回到本步</button>
  </aside>
</template>

<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { chapterByRoute } from '@/data/models.js'
import { loadTopics, topicPages } from '@/data/topics/index.js'
import { readingAt } from '@/data/tourReading.js'
import intros from 'virtual:tour-model-intros'
import Tex from './Tex.vue'
import Prose from './Prose.vue'

const props = defineProps({ stage: String, slide: Object })
const chapter = computed(() => chapterByRoute[props.slide.chapter])
const page = computed(() => intros[props.slide.chapter] || topicPages[props.slide.chapter])
const error = ref(false)
async function load() {
  const stage = props.stage
  error.value = false
  if (page.value) return
  try {
    await loadTopics(stage)
  } catch {
    if (stage === props.stage) error.value = true
  }
}
watch([() => props.stage, () => props.slide.chapter], load, { immediate:true })
const blocks = computed(() => {
  const { tldr, question, points = [], sections = [] } = page.value || {}
  return [
    { title: '本章一句话', body: tldr },
    ...points,
    ...sections.filter(s => s.tldr).map(s => ({ title:s.title, body:s.tldr })),
    ...(question ? [{ title:'关键问题', body:question }] : []),
  ]
})
const focus = computed(() => readingAt(props.stage, props.slide))
const origin = computed(() => ({
  name: props.slide.chapter,
  hash: focus.value.point ? '#point-' + focus.value.point : '',
}))

// 只移动正文窗格。读到同一段时，切选项或继续翻页都不抢走读者的位置。
const body = ref(null)
const away = ref(false)
function currentTop() {
  return body.value?.querySelector('[aria-current]')?.offsetTop ?? 0
}
function trackScroll() {
  if (body.value) away.value = Math.abs(body.value.scrollTop - currentTop()) > body.value.clientHeight * .75
}
function align() {
  if (body.value) body.value.scrollTop = currentTop()
  away.value = false
}
watch([page, () => focus.value.point, () => props.slide.act], align, { flush:'post' })
// 横竖屏切换和调整侧栏宽度都会让正文重排，重新定位同一段。
const observer = new ResizeObserver(align)
watch(body, el => {
  observer.disconnect()
  if (el) observer.observe(el)
}, { flush:'post' })
onBeforeUnmount(() => observer.disconnect())
</script>

<style scoped>
.tour-reader {
  min-width:0; min-height:0; position:relative; display:flex; flex-direction:column;
  background:var(--bg-card); border-left:1px solid var(--border); color:var(--text);
  --pad:clamp(18px,2vw,32px); --ink:color-mix(in srgb, var(--left) 62%, var(--text));
}
header { display:flex; flex-shrink:0; align-items:center; gap:9px; min-height:49px; padding:6px var(--pad); border-bottom:1px solid var(--border); font-size:14px }
header svg { flex:none; color:var(--ink) }
header strong { overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
header a { margin-left:auto; white-space:nowrap; font-size:13px }
.reader-status { padding:var(--pad) }
.reader-body { position:relative; overflow:auto; min-height:0; flex:1; padding-inline:var(--pad); overflow-wrap:anywhere; line-height:1.85; font-size:15px; overflow-anchor:none }
.reader-body:focus-visible { outline-offset:-3px }
section { padding-block:18px 23px }
section + section { border-top:1px solid var(--border) }
section[aria-current] { border-top-color:transparent }
section:last-child { min-height:100% }
.bridge {
  white-space:pre-line; background:color-mix(in srgb, var(--left) 8%, var(--bg-card));
  padding:12px 14px; border-left:3px solid var(--ink); margin-bottom:20px; border-radius:0 8px 8px 0;
  font-size:14px; line-height:1.8;
}
h3 { margin-bottom:12px; font-size:17px; line-height:1.55; text-wrap:pretty }
.point-num { vertical-align:2px; margin-right:7px }
.reader-body :deep(.prose > * + *) { margin-top:.8em }
.reader-body :deep(.prose li + li) { margin-top:.4em }
.reader-body :deep(.prose :is(ul,ol)) { padding-left:1.25em }
.reader-body :deep(.tex-row) { overflow-x:auto }
.return-point {
  position:absolute; right:16px; bottom:14px; padding:6px 14px; border-radius:20px; color:var(--ink);
  background:var(--bg-elev); box-shadow:var(--shadow); min-height:34px;
}
@container (max-width:839px) {
  .tour-reader { border-left:0; border-top:1px solid var(--border) }
  header { min-height:40px }
  section { padding-top:12px }
}
</style>
