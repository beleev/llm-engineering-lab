<template>
  <section ref="root" class="training-tour" :aria-label="tour.name + '交互演示'">
    <header class="training-bar">
      <span v-if="slide?.total" class="position">{{ slide.act ? '第 '+ slide.act + ' / ' + slide.total + ' 幕' : '技术实验' }}</span>
      <strong :title="slide?.heading">{{ slide?.heading || tour.name }}</strong>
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
import ReadingToggle, { reading } from './ReadingToggle.vue'

const props = defineProps({ stage: { type: String, required: true } })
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
</style>
