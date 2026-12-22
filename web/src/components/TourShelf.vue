<template>
  <section class="shelf" aria-label="交互专题">
    <article v-for="e in episodes" :key="e.id" :style="{ '--tone': e.color }">
      <RouterLink :to="episodeRoute(e)" class="episode">
        <svg viewBox="0 0 94 72" aria-hidden="true">
          <ellipse cx="48" cy="60" rx="40" ry="8" fill="#314876" opacity=".12"/>
          <g v-if="e.id === 'kv'" transform="translate(9 10) rotate(-6 38 25)">
            <rect x="0" y="8" width="76" height="46" rx="10" fill="#9d9aca"/>
            <rect width="76" height="48" rx="10" fill="#fff"/>
            <rect v-for="x in [5,40]" :key="x" :x="x" y="6" width="31" height="36" rx="7"/>
            <text x="11" y="32" font-size="22" font-weight="700" fill="#fff">K</text>
            <text x="48" y="32" font-size="22" font-weight="700" fill="#fff">V</text>
          </g>
          <g v-else-if="e.id === 'attention'">
            <path d="M13 50 Q45 -15 82 50 M48 50 Q65 12 82 50" stroke="currentColor" stroke-width="4" fill="none"/>
            <circle cx="48" cy="17" r="6" fill="#f49322"/>
            <rect v-for="x in [2,35,68]" :key="x" :x="x" y="39" width="25" height="22" rx="7" :fill="x === 68 ? '#ffbf45' : 'currentColor'"/>
          </g>
          <g v-else>
            <rect x="20" y="16" width="54" height="35" rx="9" fill="none" stroke="currentColor" stroke-width="5"/>
            <g v-for="[x,y] in [[6,4],[60,4],[6,39],[60,39]]" :key="x + '-' + y">
              <rect :x="x" :y="y+4" width="28" height="22" rx="6" fill="#8cbdbe"/>
              <rect :x="x" :y="y" width="28" height="22" rx="6"/>
              <rect :x="x+6" :y="y+5" width="16" height="12" rx="3" fill="#ecfffe"/>
            </g>
          </g>
        </svg>
        <span><strong>{{ e.question }}</strong>{{ e.name }}</span>
      </RouterLink>
      <div class="foot">
        <RouterLink :aria-label="e.name + ' 分步详解'" :to="episodeRoute(e, e.scenes[0])">分步详解</RouterLink>
        <a :href="episodeUrl(e)" :download="e.id + '.html'" :aria-label="'下载 ' + e.name + ' 离线版'">离线版 ↓</a>
      </div>
    </article>
  </section>
</template>
<script setup>
import { episodes, episodeRoute, episodeUrl } from '@/data/episodes.js'
</script>
<style scoped>
.shelf { margin-top: 16px; display: grid; grid-template-columns: repeat(auto-fit, minmax(min(260px,100%),1fr)); gap: 12px; }
article { display:flex; flex-direction:column; background:color-mix(in srgb,var(--tone) 6%,var(--bg)); border-radius:17px; overflow:hidden; }
.episode { color:var(--text); display:flex; align-items:center; gap:14px; flex:1; padding:16px 15px 10px; font-size:14px; line-height:1.5; }
.episode:hover { background:color-mix(in srgb,var(--tone) 6%,transparent); text-decoration:none; }
strong { display:block; font-size:16px; margin-bottom:4px; text-wrap:balance; }
svg { width:clamp(56px,5vw,82px); flex-shrink:0; fill:currentColor; color:var(--tone); }
.foot { padding:0 16px 9px; display:flex; align-items:center; justify-content:space-between; font-size:12px; color:var(--text-muted); font-variant-numeric:tabular-nums; }
.foot a { padding:6px 0; color:inherit; }
</style>
