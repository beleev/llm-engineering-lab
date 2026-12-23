<template>
  <div class="chapter-heading">
    <h1 class="page-title"><slot /></h1>
    <RouterLink v-for="{ episode, scene } in clips" :key="episode.id"
                :class="episode.course ? 'stage-link' : 'episode-link'" :to="episodeRoute(episode, scene)" :title="scene.title">
      <template v-if="episode.course || episode.id === 'basic'"><span aria-hidden="true">▶</span> 交互演示</template>
      <template v-else>{{ episode.name }} 专题 ↗</template>
    </RouterLink>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { tours, episodeRoute } from '@/data/episodes.js'

const route = useRoute()
const clips = computed(() => tours.flatMap(episode => episode.scenes
  .filter(s => s.entry && s.chapter === route.name)
  .map(scene => ({ episode, scene }))))
</script>

<style scoped>
.chapter-heading { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; margin-bottom: 8px; }
.chapter-heading .page-title { margin: 0; }
.stage-link, .episode-link {
  display: inline-flex; align-items: center; gap: 7px; padding: 6px 13px;
  border-radius: 999px; background: var(--accent-soft); color: var(--text);
  font-size: 13px; font-weight: 550; white-space: nowrap; text-decoration: none;
}
.stage-link + .episode-link { color: var(--accent); font-weight: 450; background: transparent; padding-inline: 0; }
.stage-link span, .episode-link span { font-size: 11px; color: var(--accent); }
.stage-link:hover, .episode-link:hover { box-shadow: inset 0 0 0 1px var(--accent); }
</style>
