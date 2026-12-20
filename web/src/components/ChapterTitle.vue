<template>
  <div class="chapter-heading">
    <h1 class="page-title"><slot /></h1>
    <RouterLink v-if="clip" class="clip" :to="{ name: 'demo', query: { scene: clip.scene } }">
      <span aria-hidden="true">▶</span> 看动画理解 · {{ clip.seconds }} 秒
    </RouterLink>
    <RouterLink v-for="{ episode, scene } in clips" :key="episode.id"
                class="episode-link" :to="episodeRoute(episode, scene)" :title="scene.title">
      <span aria-hidden="true">▶</span> 专题 · {{ episode.name }} · {{ scene.seconds }} 秒
    </RouterLink>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { episodes, episodeRoute } from '@/data/episodes.js'
import { chapterScenes } from '@/data/tour.js'

const route = useRoute()
const clip = computed(() => chapterScenes[route.name])
const clips = computed(() => episodes.flatMap(episode => episode.scenes
  .filter(s => s.entry && s.chapter === route.name)
  .map(scene => ({ episode, scene }))))
</script>

<style scoped>
.chapter-heading { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; margin-bottom: 8px; }
.chapter-heading .page-title { margin: 0; }
.clip, .episode-link {
  display: inline-flex; align-items: center; gap: 7px; padding: 6px 13px;
  border-radius: 999px; background: var(--accent-soft); color: var(--text);
  font-size: 13px; font-weight: 550; white-space: nowrap; text-decoration: none;
}
.clip span, .episode-link span { font-size: 11px; color: var(--accent); }
.clip:hover, .episode-link:hover { box-shadow: inset 0 0 0 1px var(--accent); }
</style>
