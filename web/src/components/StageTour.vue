<template>
  <section class="training-tour" :aria-label="tour.name + '交互演示'">
    <header class="training-bar">
      <strong>交互演示 · {{ tour.name }}</strong>
      <RouterLink :to="expand">展开演示 ↗</RouterLink>
    </header>
    <iframe data-inline :lab.prop="stageSessions[stage]" :src="episodeUrl(tour)"
            :title="tour.name + '交互演示'" @loop-scene="track" @loop-open="$router.push({ name: $event.detail })" />
  </section>
</template>

<script setup>
import { ref } from 'vue'
import { episodeRoute, episodeUrl, stageSessions, stageTours } from '@/data/episodes.js'

const props = defineProps({ stage: { type: String, required: true } })
const tour = stageTours.find(t => t.id === props.stage)
const expand = ref(episodeRoute(tour, tour.scenes[0]))
function track({ detail }) {
  const scene = tour.scenes.find(s => s.id === detail.scene)
  if (scene) expand.value = episodeRoute(tour, scene, detail.step)
}
</script>

<style scoped>
.training-tour { margin: 20px 0 28px; }
.training-bar { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px; font-size:15px; }
.training-bar a { font-size:14px; white-space:nowrap; }
.training-tour iframe { display:block; width:100%; height:clamp(580px, 100dvh - 250px, 740px); border:1px solid var(--border); border-radius:16px; }
@media(max-width:900px) {
  .training-bar { font-size:13px; }
  .training-tour iframe { height:645px; }
}
</style>
