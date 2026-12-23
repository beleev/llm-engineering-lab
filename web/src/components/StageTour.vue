<template>
  <section class="training-tour" :aria-label="tour.name + '交互演示'">
    <div class="story-head">
      <span>故事目录</span>
      <h2>{{ outline?.title || tour.name }}</h2>
    </div>
    <nav v-if="outline" class="story-index" :style="{ '--rows':Math.ceil(outline.acts.length / 2) }" aria-label="故事目录">
      <button v-for="({ title, chapter }, i) in outline.acts" :key="i" type="button"
              :aria-current="slide?.act === i + 1 ? 'step' : undefined" @click="seek(i+1)">
        <span class="index-num">{{ String(i+1).padStart(2,'0') }}</span>
        <span>{{ title }}</span>
        <small :title="chapterByRoute[chapter].label">{{ chapterByRoute[chapter].number }}</small>
      </button>
    </nav>
    <header class="training-bar">
      <strong>交互演示<span> · {{ tour.name }}</span></strong>
      <ReadingToggle />
      <RouterLink :to="expand">展开演示 ↗</RouterLink>
    </header>
    <TourSpread :stage="stage" :slide="slide">
      <iframe ref="frame" data-inline :lab.prop="session" :src="episodeUrl(tour)" :title="tour.name + '交互演示'"
              @loop-outline="outline = $event.detail" @loop-scene="slide = $event.detail"
              @loop-open="$router.push({ name: $event.detail })" />
    </TourSpread>
  </section>
</template>

<script setup>
import { computed, ref, shallowRef } from 'vue'
import { basicSession, stageSessions, tours, episodeRoute, episodeUrl } from '@/data/episodes.js'
import { chapterByRoute } from '@/data/models.js'
import TourSpread from './TourSpread.vue'
import ReadingToggle from './ReadingToggle.vue'

const props = defineProps({ stage: { type: String, required: true } })
const tour = tours.find(t => t.id === props.stage)
const session = tour.course ? stageSessions[props.stage] : basicSession
const outline = shallowRef(null)
const slide = shallowRef(null)
const frame = ref(null)
const expand = computed(() => {
  const scene = tour.scenes.find(s => s.id === slide.value?.scene) || tour.scenes[0]
  return episodeRoute(tour, scene, slide.value?.step)
})
function seek(act) {
  frame.value.dispatchEvent(new CustomEvent('loop-act', { detail:act }))
  frame.value.focus({ preventScroll:true })
  const box = frame.value.getBoundingClientRect()
  if (box.bottom > window.innerHeight || box.top < 0) {
    frame.value.scrollIntoView({ block:box.width < 520 ? 'start' : 'center', behavior:'instant' })
  }
}
</script>

<style scoped>
.training-tour { container-type:inline-size; margin:20px 0 28px; --screen-height:clamp(600px,72dvh,740px) }
.story-head { display:flex; gap:12px; align-items:baseline; margin-bottom:12px }
.story-head span { flex:none; color:var(--accent); font-size:13px; font-weight:600 }
.story-head h2 { font-size:19px; line-height:1.45; margin:0; text-wrap:pretty }
.story-index {
  display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); grid-template-rows:repeat(var(--rows),auto);
  grid-auto-flow:column; column-gap:20px; padding:8px; border:1px solid var(--border); border-radius:13px;
  background:var(--bg-card); margin-bottom:14px;
}
.story-index button {
  display:flex; align-items:center; gap:12px; text-align:left; padding:6px 12px; min-height:37px;
  border:0; border-radius:7px; font-size:14px; line-height:1.5; background:transparent;
}
.story-index button:hover { background:var(--bg) }
.story-index small, .index-num { font-variant-numeric:tabular-nums; font-size:12px; color:var(--text-muted) }
.story-index small { margin-left:auto }
.story-index button[aria-current] { background:var(--accent-soft); font-weight:600 }
.story-index button[aria-current] :is(.index-num,small) { color:var(--accent) }
.training-bar { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:6px; font-size:15px }
.training-bar strong { margin-right:auto }
.training-bar a { font-size:14px; white-space:nowrap }
.training-tour iframe { display:block; width:100%; height:var(--screen-height); border:1px solid var(--border); border-radius:16px }
@container (max-width:839px) {
  .story-index { column-gap:8px }
  .story-index button { font-size:13px; gap:8px; padding-inline:8px }
  .training-bar strong span { display:none }
}
@media(max-width:900px) {
  .training-tour { --screen-height:570px }
  .training-tour iframe { scroll-margin-top:60px }
}
@container (max-width:710px) {
  .story-head { flex-direction:column; gap:4px }
  .story-head h2 { font-size:18px }
  .story-index { grid-template-columns:minmax(0,1fr); grid-auto-flow:row; padding:5px }
  .story-index button { min-height:40px }
  .training-bar { font-size:13px; gap:10px }
  .training-bar a { font-size:13px }
}
</style>
