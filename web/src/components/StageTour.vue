<template>
  <section ref="root" class="training-tour" :class="{ lesson }" :aria-label="tour.name + '交互演示'">
    <slot />
    <header class="training-bar">
      <span v-if="!lesson && slide?.total" class="position">{{ slide.act ? '第 '+ slide.act + ' / ' + slide.total + ' 幕' : '技术实验' }}</span>
      <strong v-if="!lesson" :title="slide?.heading">{{ slide?.heading || tour.name }}</strong>
      <ReadingToggle :lesson="lesson" />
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
import ReadingToggle, { reading } from './ReadingToggle.vue'

const props = defineProps({ stage: { type: String, required: true } })
const lesson = props.stage === 'basic'
const tour = tours.find(t => t.id === props.stage)
const session = tour.course ? stageSessions[props.stage] : basicSession
const root = shallowRef(null)
const slide = shallowRef(null)

// 关闭同步阅读时，长文会收起。保持演示留在读者眼前。
watch(reading, async enabled => {
  const el = root.value
  if (enabled || !el || el.getBoundingClientRect().top >= 0) return
  await nextTick()
  el.scrollIntoView({ block:'start', behavior:'instant' })
})

const expand = computed(() => {
  const scene = tour.scenes.find(s => s.id === slide.value?.scene) || tour.scenes[0]
  return episodeRoute(tour, scene, slide.value?.step)
})
</script>

<style scoped>
/* overflow:hidden 会让 sticky 把不滚动的 main 当作参照。 */
:global(.main:has(.training-tour)) { overflow-x:clip; min-width:0 }
.training-tour {
  container-type:inline-size; margin:12px 0 32px;
  --bar:50px; --screen-height:clamp(590px,calc(100dvh - 72px),730px);
}
.training-bar {
  position:sticky; top:0; z-index:4; display:flex; align-items:center; gap:16px;
  height:var(--bar); background:var(--bg); font-size:16px;
}
.position { font-size:13px; color:var(--accent); white-space:nowrap; font-weight:600; font-variant-numeric:tabular-nums }
.training-bar strong { margin-right:auto; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis }
.training-bar a { font-size:14px; white-space:nowrap }
.training-tour iframe { display:block; width:100%; height:var(--screen-height); border:1px solid var(--border); border-radius:14px }
@container (max-width:839px) {
  .training-bar { position:static; gap:10px; font-size:14px }
  .training-bar a { font-size:13px }
  .training-tour iframe { height:580px }
}
@container (max-width:550px) {
  .training-bar { flex-wrap:wrap; height:auto; gap:0 12px; padding-bottom:6px }
  .training-bar strong { order:3; flex-basis:100%; white-space:normal; margin-bottom:8px }
  .position { margin-right:auto }
}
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
