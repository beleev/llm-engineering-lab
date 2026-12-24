<template>
  <div ref="spread" class="spread" :class="{ joined: paired && !failed, expanded, lesson, experiment: lesson && slide && !slide.act }" @load.capture="checkPlayer">
    <div v-if="failed" class="player-error" role="alert">
      演示加载失败。<button type="button" @click="failed = false">重新加载演示</button>
    </div>
    <template v-else>
      <slot />
      <slot name="loading" />
    </template>
    <TourReader v-if="paired && slide" :stage="stage" :slide="slide" :expanded="expanded" :paged="lesson && lessonMode === 'step'" @seek="seek" />
  </div>
</template>

<script setup>
import { computed, nextTick, ref, watch } from 'vue'
import { chapterByRoute } from '@/data/models.js'
import { reading, lessonMode } from './ReadingToggle.vue'
import TourReader from './TourReader.vue'

const props = defineProps({ stage: String, slide: Object, expanded: Boolean })
const lesson = computed(() => props.stage === 'basic')
const enabled = computed(() => lesson.value ? lessonMode.value !== 'off' : reading.value)
const paired = computed(() => props.stage && enabled.value && (!props.slide || !!chapterByRoute[props.slide.chapter]))
const spread = ref(null)
const failed = ref(false)
watch(() => props.stage, () => { failed.value = false })

// 阶段演示会在脚本执行时发出第一步。iframe 即使返回错误页也会触发 load。
async function checkPlayer(event) {
  if (!props.stage || event.target.tagName !== 'IFRAME') return
  await nextTick()
  if (spread.value?.contains(event.target) && !props.slide) failed.value = true
}

function seek(step) {
  const frame = spread.value.querySelector('iframe')
  frame.dispatchEvent(new CustomEvent('loop-read', { detail: { scene:props.slide.scene, step } }))
}
</script>

<style scoped>
.spread { display:contents }
.player-error { margin:auto; padding:32px; text-align:center; background:var(--bg-card); color:var(--text) }
.player-error button { color:var(--accent); cursor:pointer }
.joined {
  display:grid; min-height:0; flex:1; grid-template-columns:minmax(0,1fr) clamp(344px,42%,540px);
  --reader-head:48px;
}
.joined:not(.expanded) { gap:20px; align-items:start }
.spread.joined :slotted(iframe) { display:block; min-width:0; min-height:0; width:100% }
.joined:not(.expanded) :slotted(iframe) { position:sticky; top:var(--bar); height:var(--screen-height) }
.joined.expanded { grid-template-rows:minmax(0,1fr); overflow:hidden }
.spread.joined.expanded :slotted(iframe) { height:100%; border:0; border-radius:0 }
@container (max-width:839px) {
  .joined { --reader-head:42px; grid-template-columns:minmax(0,1fr) }
  .joined:not(.expanded) { grid-template-rows:570px min(55dvh,480px); align-items:stretch; gap:8px }
  .joined:not(.expanded) :slotted(iframe) { position:static; height:100% }
  .joined.expanded { grid-template-rows:max(570px,65%) minmax(215px,1fr); overflow-y:auto }
}
/* 1.0 保留演示的横向空间，两种阅读方式共用一块固定高度的纸面。 */
.spread.lesson { grid-column:1/-1 }
.lesson .player-error { grid-column:1/-1 }
.lesson.joined {
  grid-template-columns:minmax(0,1fr) clamp(340px,28.5%,540px);
  --reader-head:54px;
}
.lesson.joined:not(.expanded) {
  grid-template-rows:var(--screen-height); gap:clamp(16px,1.75cqw,24px); align-items:stretch;
}
.lesson.joined:not(.expanded) :slotted(iframe) { position:static; height:100% }
@container (width < 1000px) {
  .lesson.joined { grid-template-columns:minmax(0,1fr); --reader-head:46px }
  .lesson.joined:not(.expanded) { grid-template-rows:var(--screen-height) auto; gap:12px }
  .lesson.joined.expanded { grid-template-rows:max(540px,65%) minmax(220px,1fr); overflow-y:auto }
}
@container (max-width:600px) {
  .lesson.joined.expanded { grid-template-rows:max(490px,58%) minmax(230px,1fr) }
}
/* 技术实验另有矩阵选格、滑杆和返回入口。 */
@container (width < 1000px) {
  .lesson.experiment { --screen-height:clamp(590px,69vw,680px) }
  .lesson.experiment.joined.expanded { grid-template-rows:max(590px,67%) minmax(210px,1fr) }
}
@container (max-width:520px) {
  .lesson.experiment { --screen-height:645px }
  .lesson.experiment.joined.expanded { grid-template-rows:645px minmax(200px,1fr) }
}
</style>
