<template>
  <div class="spread" :class="{ joined: paired, expanded }">
    <slot />
    <TourReader v-if="paired && slide" :stage="stage" :slide="slide" />
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { chapterByRoute } from '@/data/models.js'
import { reading } from './ReadingToggle.vue'
import TourReader from './TourReader.vue'

const props = defineProps({ stage: String, slide: Object, expanded: Boolean })
const paired = computed(() => props.stage && reading.value && (!props.slide || !!chapterByRoute[props.slide.chapter]))
</script>

<style scoped>
.spread { display:contents }
.joined {
  display:grid; grid-template-columns:minmax(0,1fr) clamp(326px,37%,490px);
  grid-template-rows:minmax(0,1fr); min-height:0; flex:1; height:var(--screen-height);
  background:var(--bg-card); overflow:hidden;
}
.joined:not(.expanded) { border:1px solid var(--border); border-radius:16px }
.spread.joined :slotted(iframe) { width:100%; height:100%; min-width:0; min-height:0; border:0; border-radius:0 }
@container (max-width: 839px) {
  .joined:not(.expanded) { grid-template-columns:minmax(0,1fr); grid-template-rows:var(--screen-height) min(52dvh,435px); height:auto }
}
@media (max-width: 839px) {
  .joined.expanded { grid-template-columns:minmax(0,1fr); grid-template-rows:max(570px,65%) minmax(230px,1fr); overflow-y:auto }
}
</style>
