<template>
  <section ref="root" class="training-tour lesson" :aria-label="tour.name + '交互演示'">
    <slot />
    <header class="training-bar">
      <ReadingToggle />
      <RouterLink :to="expand">展开演示 ↗</RouterLink>
    </header>
    <TourSpread :stage="stage" :slide="slide">
      <iframe data-inline :lab.prop="session" :src="episodeUrl(tour)" :title="tour.name + '交互演示'"
              @loop-scene="slide = $event.detail" @loop-open="$router.push({ name: $event.detail })" />
    </TourSpread>
  </section>
</template>

<script setup>
import { computed, nextTick, shallowRef, watch } from 'vue'
import { basicSession, stageSessions, tours, episodeRoute, episodeUrl } from '@/data/episodes.js'
import TourSpread from './TourSpread.vue'
import '@/styles/stage-overview.css'
import ReadingToggle, { lessonMode } from './ReadingToggle.vue'

const props = defineProps({ stage: { type: String, required: true } })
const tour = tours.find(t => t.id === props.stage)
const session = tour.course ? stageSessions[props.stage] : basicSession
const root = shallowRef(null)
const slide = shallowRef(null)

// 关闭同步阅读时，长文会收起。保持演示留在读者眼前。
watch(lessonMode, async mode => {
  const el = root.value
  if (mode !== 'off' || !el || el.getBoundingClientRect().top >= 0) return
  await nextTick()
  el.scrollIntoView({ block:'start', behavior:'instant' })
})

const expand = computed(() => {
  const scene = tour.scenes.find(s => s.id === slide.value?.scene) || tour.scenes[0]
  return episodeRoute(tour, scene, slide.value?.step)
})
</script>

<style scoped>
.training-tour { container-type:inline-size }
.training-tour iframe { display:block; width:100%; border:1px solid var(--border) }
.training-bar { display:flex; align-items:center }
.training-bar a { white-space:nowrap }
.training-tour.lesson {
  display:grid; grid-template-columns:minmax(0,1fr) auto; gap:14px 16px; align-items:center;
  margin:0 0 32px; --screen-height:clamp(560px, calc(100dvh - 152px), 960px);
}
.lesson .training-bar { grid-area:1/2; position:static; height:auto; gap:18px; padding:0; flex-wrap:nowrap; justify-content:space-between }
.lesson .training-bar a { font-size:13px; color:var(--text-muted); font-weight:500 }
.lesson .training-bar a:hover { color:var(--accent) }
.lesson iframe { height:var(--screen-height); border-radius:16px }
.training-tour.lesson:not(:has(.joined)) iframe { grid-column:1/-1 }
@container (width < 900px) {
  .training-tour.lesson { grid-template-columns:minmax(0,1fr); gap:10px; --screen-height:clamp(540px, min(69cqw, 100dvh - 210px), 650px) }
  .lesson .training-bar { grid-area:auto; gap:4px }
}
@container (max-width:600px) {
  .training-tour.lesson { --screen-height:clamp(495px, calc(50cqw + 325px), 590px) }
  .lesson .training-bar a { font-size:12px }
}
</style>
