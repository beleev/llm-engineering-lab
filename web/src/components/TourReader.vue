<template>
  <article class="tour-reader" :class="{ inset: expanded, lesson: stage === 'basic', paged }" aria-label="同步阅读">
    <header ref="heading">
      <svg viewBox="0 0 22 20" width="18" height="17" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round">
        <path d="M11 4Q6 1 1 3v13q5-2 10 1 5-3 10-1V3q-5-2-10 1v13"/>
      </svg>
      <strong :title="chapter.label">{{ chapter.number }}　{{ chapter.label }}</strong>
      <RouterLink :to="origin" target="_blank" rel="noopener" title="在新标签页打开完整章节">完整章节 ↗</RouterLink>
    </header>
    <div v-if="!blocks.length && loading" class="reader-status" role="status">正在加载正文…</div>
    <div v-else-if="!blocks.length" class="reader-status" role="alert">正文加载失败。<button @click="load">重新加载</button></div>
    <div v-else ref="body" :key="stage + slide.scene + (paged ? '-note-' + slide.step : sequence ? '' : slide.step)" class="reader-body" tabindex="0"
         :aria-label="paged ? '本步讲解' : '滚动正文可切换演示'" @scroll="onScroll">
      <section v-for="(block,i) in blocks" :key="block.chapter+'-'+i"
               :data-step="block.step" :data-act="block.act" :data-point="block.point" :data-chapter="block.chapter"
               :aria-current="i === current ? 'step' : undefined" :class="{ continuation: block.from }">
        <h3 v-if="block.title"><Tex :text="block.title" /></h3>
        <Prose :text="block.body" />
        <template v-if="block.note">
          <figure :class="{ tokens: block.note.highlight != null }">
            <figcaption>{{ block.note.caption }}</figcaption>
            <table>
              <tbody>
                <tr v-for="[label, ...values] in block.note.rows" :key="label">
                  <th scope="row">{{ label }}</th>
                  <td v-for="(value,j) in values" :key="j" :class="{ marked: j === block.note.highlight }">{{ value }}</td>
                </tr>
              </tbody>
            </table>
          </figure>
          <Prose :text="block.note.explain" />
        </template>
        <details v-if="block.code" class="implementation">
          <summary>{{ block.codeTitle || '对照代码' }}</summary>
          <CodeBlock :code="block.code" />
        </details>
        <SourceSnippet v-if="block.source" :src="block.source" />
      </section>
    </div>
  </article>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { chapterByRoute } from '@/data/models.js'
import { loadTopics, topicPages } from '@/data/topics/index.js'
import { chapterBlocks, readingAt, storyBlocks } from '@/data/tourReading.js'
import intros from 'virtual:tour-model-intros'
import Tex from './Tex.vue'
import Prose from './Prose.vue'
import CodeBlock from './CodeBlock.vue'
import SourceSnippet from './SourceSnippet.vue'

const props = defineProps({ stage: String, slide: Object, expanded: Boolean, paged: Boolean })
const emit = defineEmits(['seek'])
const heading = ref(null)
const body = ref(null)
const loading = ref(false)
async function load() {
  const stage = props.stage
  loading.value = true
  try {
    await loadTopics(stage)
  } catch (error) {
    console.error('同步阅读加载失败', error)
  } finally {
    if (stage === props.stage) loading.value = false
  }
}
watch(() => props.stage, load, { immediate:true })
const article = id => intros[id] || topicPages[id]
const chapter = computed(() => chapterByRoute[props.slide.chapter])
const focus = computed(() => readingAt(props.stage, props.slide))
const origin = computed(() => ({
  name: props.slide.chapter,
  hash: focus.value.point ? '#point-' + focus.value.point : '',
}))
// 旧播放器只发当前步，直接展示对应段落，不等整条路线。
const sequence = computed(() => {
  const pages = props.slide.pages
  return pages?.length && pages.every(p => article(p.chapter)) ? pages : null
})
const blocks = computed(() => {
  const slide = props.slide
  const page = article(slide.chapter)
  if (!page) return []
  const pages = sequence.value || [slide]
  if (props.paged && slide.note) {
    const { note, chapter, act, step } = slide
    return [{ chapter, act, step, point:focus.value.point, title:note.title, body:note.body, note }]
  }
  const all = slide.act ? storyBlocks(props.stage, pages, article) : chapterBlocks(props.stage, pages, page)
  // 章节直达、技术实验和旧版演示沿用原文，分步模式只取当前段。
  return props.paged ? [all[index.value]] : all
})
const current = computed(() => props.paged ? 0 : index.value)
const index = computed(() => {
  if (!props.slide.act) return focus.value.point
  return sequence.value ? props.slide.step - 1 : 0
})

// 宽屏总览用整页滚动，展开和窄屏用正文自己的滚动区。两种布局只认同一条阅读线。
const inPage = () => getComputedStyle(body.value).overflowY === 'visible'
function align(initial = false) {
  const el = body.value
  const target = el?.children[current.value]
  if (!target || props.paged) return
  if (inPage()) {
    if (initial && !current.value) return
    const top = parseFloat(getComputedStyle(heading.value).top) + heading.value.offsetHeight
    window.scrollBy({ top:target.getBoundingClientRect().top - top, behavior:'instant' })
  } else {
    el.scrollTop = target.offsetTop
  }
}

// 翻页才移正文，滚动引起的换图不写回滚动位置。实验内连续几步可共用一段。
watch([body, current], ([el], [previous]) => {
  if (el && (el !== previous || !props.slide.reading)) align(!previous)
}, { flush:'post' })

let pending = 0, resizing = 0
function onScroll() {
  if (props.paged || pending || !body.value) return
  pending = requestAnimationFrame(() => {
    pending = 0
    const el = body.value
    // 同一帧中，旧滚动事件可能比新宽度的 ResizeObserver 回调更早到达。
    if (props.paged || !el || resizing || el.clientWidth !== width) return
    const line = heading.value.getBoundingClientRect().bottom + 18
    if (line < 0 || el.getBoundingClientRect().top > line) return
    let step
    for (const section of el.children) {
      if (section.getBoundingClientRect().top > line) break
      if (section.dataset.step) step = Number(section.dataset.step)
    }
    if (!step) return
    const slide = props.slide
    const same = slide.act ? slide.step === step
      : readingAt(props.stage, { chapter:slide.chapter, step }).point === focus.value.point
    if (!same) emit('seek', step)
  })
}

let width
const observer = new ResizeObserver(([entry]) => {
  const next = entry.target.clientWidth
  // 切换分栏时布局和字号可能分两帧更新，结束后再对齐原来的一步。
  if (width && next !== width) {
    cancelAnimationFrame(resizing)
    resizing = requestAnimationFrame(() => {
      resizing = 0
      align(true)
    })
  }
  width = next
})
watch(body, el => {
  observer.disconnect()
  cancelAnimationFrame(resizing)
  resizing = 0
  width = 0
  if (el) observer.observe(el)
}, { flush:'post' })
function onPageScroll() {
  if (body.value && inPage()) onScroll()
}
onMounted(() => window.addEventListener('scroll', onPageScroll, { passive:true }))
onBeforeUnmount(() => {
  window.removeEventListener('scroll', onPageScroll)
  observer.disconnect()
  cancelAnimationFrame(pending)
  cancelAnimationFrame(resizing)
})
</script>

<style scoped>
.tour-reader {
  min-width:0; min-height:0; color:var(--text); background:var(--bg-card);
  border:1px solid var(--border); border-radius:14px;
  --pad:clamp(18px,1.8vw,32px); --ink:color-mix(in srgb, var(--left) 62%, var(--text));
}
header {
  position:sticky; top:var(--bar); z-index:2; display:flex; align-items:center; gap:9px;
  height:var(--reader-head); flex-shrink:0; padding:6px var(--pad); background:var(--bg-card);
  border-radius:14px 14px 0 0; border-bottom:1px solid var(--border); font-size:14px;
}
header svg { flex:none; color:var(--ink) }
header strong { overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
header a { margin-left:auto; white-space:nowrap; font-size:13px }
.reader-status { padding:var(--pad) }
.reader-body { position:relative; min-height:0; overflow-wrap:anywhere; line-height:1.85; font-size:15px; overflow-anchor:none }
.reader-body:focus-visible { outline-offset:-3px }
section { position:relative; padding:20px var(--pad) 24px }
.tour-reader:not(.inset, .lesson) section { scroll-margin-top:calc(var(--bar) + var(--reader-head)) }
section + section { border-top:1px solid var(--border) }
section.continuation { border-top:0; padding-top:8px }
section:has(+ .continuation) { padding-bottom:8px }
section[aria-current]::before {
  content:''; position:absolute; top:14px; left:-1px; bottom:14px; width:3px; border-radius:3px; background:var(--ink);
}
section:last-child { min-height:calc(var(--screen-height) - var(--reader-head)) }
h3 { margin-bottom:12px; font-size:17px; line-height:1.55; text-wrap:pretty }
.reader-body :deep(.prose > * + *) { margin-top:.8em }
.reader-body :deep(.prose li + li) { margin-top:.4em }
.reader-body :deep(.prose :is(ul,ol)) { padding-left:1.25em }
.reader-body :deep(.tex-row) { overflow-x:auto }
.implementation { margin-top:14px; font-size:13px }
.implementation summary { color:var(--accent); cursor:pointer; padding:4px 0 }
.implementation :deep(pre) { overflow-x:auto; font-size:12px; padding:12px }
.inset { display:flex; flex-direction:column; border:0; border-left:1px solid var(--border); border-radius:0 }
.inset header { position:static }
.inset .reader-body { overflow:auto; flex:1 }
.inset section:last-child { min-height:100% }
@container (max-width:839px) {
  .tour-reader { display:flex; flex-direction:column; border-left:0; border-top:1px solid var(--border) }
  header { position:static }
  .reader-body { overflow:auto; flex:1 }
  .tour-reader:not(.inset) section { scroll-margin-top:0 }
  section { padding-top:14px }
  section:last-child { min-height:100% }
}

/* 1.0 两种读法共享同一块空间。换成连续阅读时，只滚动右栏。 */
.lesson { display:flex; flex-direction:column; --pad:clamp(20px,1.8vw,32px); --ink:color-mix(in srgb,#11aa91 70%,var(--text)) }
.lesson:not(.inset) { border:1px solid var(--border); border-radius:16px }
.lesson header { position:static; gap:8px; font-size:14px }
.lesson header strong { font-weight:600; text-overflow:ellipsis }
.lesson header a { font-size:12px; color:var(--text-muted) }
.lesson header a:hover { color:var(--accent) }
.lesson .reader-body { overflow:auto; flex:1 }
.lesson section:last-child { min-height:100% }
.lesson.paged section { padding:clamp(20px,2.8vh,32px) var(--pad); font-size:clamp(15px,1.12vw,18px); line-height:1.85 }
.lesson.paged section[aria-current]::before { display:none }
.paged h3 { font-size:clamp(20px,1.5vw,26px); margin-bottom:14px; line-height:1.45; letter-spacing:-.02em }
.paged figure { margin:clamp(15px,2.5vh,26px) 0; border-radius:12px; padding:14px 16px; background:color-mix(in srgb,var(--ink) 7%,var(--bg-card)); color:var(--ink) }
.paged figcaption { font-size:.87em; font-weight:600; margin-bottom:9px }
.paged table { border-spacing:0; border-collapse:separate; width:100%; font-size:.92em; line-height:1.65; table-layout:auto }
.paged td, .paged th { padding:5px 0; color:var(--text); border:0; background:none; white-space:normal }
.paged th { font-weight:500; font-size:.93em; text-align:left; color:var(--text-muted); white-space:nowrap; padding-right:6px }
.paged td { font-family:ui-monospace, 'SF Mono', monospace; text-align:right; letter-spacing:-.02em; font-variant-numeric:tabular-nums }
.paged tr:last-child td { color:var(--ink); font-weight:600 }
.tokens table { border-spacing:3px; margin:-3px }
.tokens td { padding:4px 0; min-width:19px; text-align:center; font-weight:600; font-size:1.1em; background:var(--bg-card); border-radius:6px }
.tokens td.marked { color:var(--bg-card); background:var(--ink) }
.tokens tr:last-child td { background:none; font-size:1em }
@container (max-width:1119px) {
  .lesson:not(.inset):not(.paged) { height:min(55dvh,480px) }
  .lesson:not(.inset).paged .reader-body { flex:auto; overflow:visible }
  .lesson.paged section { max-width:760px; margin:auto; padding:18px var(--pad); font-size:15px }
  .lesson.paged figure { max-width:400px; margin:16px auto }
}
@container (max-width:460px) {
  .lesson { --pad:16px }
  .lesson header { font-size:13px }
  .lesson.paged figure { padding:12px }
}
</style>
