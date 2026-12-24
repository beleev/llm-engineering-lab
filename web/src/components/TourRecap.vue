<template>
  <div class="recap-layout">
    <div class="recap-grid">
      <slot />
      <figure ref="card" class="recap" aria-label="总览回看">
        <div class="recap-bar">
          <span class="recap-tag">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
              <rect x="3" y="4" width="18" height="14" rx="2"/><path d="M8 21h8m-4-3v3M10 8l5 3-5 3z"/>
            </svg>
            总览回看
          </span>
          <span v-if="frames.length > 1" class="pager">
            <button type="button" aria-label="上一张回看图" @click="move(-1)">‹</button>
            <span aria-live="polite">{{ index + 1 }} / {{ frames.length }}</span>
            <button type="button" aria-label="下一张回看图" @click="move(1)">›</button>
          </span>
        </div>
        <button class="preview" type="button" :aria-label="'放大查看，'+frame.title" @click="enlarged = true; dialog.showModal()">
          <img :src="image" :alt="frame.title" loading="lazy" decoding="async" />
          <svg class="zoom" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
            <path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/>
          </svg>
        </button>
        <figcaption>
          <span><small>{{ source }}</small>{{ frame.title }}</span>
          <RouterLink :to="replay">回到演示 ↗</RouterLink>
        </figcaption>
        <dialog ref="dialog" aria-label="放大回看图" @click.self="dialog.close()" @close="enlarged = false"
                @keydown.left.prevent.stop="move(-1)" @keydown.right.prevent.stop="move(1)">
          <div class="recap-bar">
            <strong>{{ source }}</strong>
            <button type="button" aria-label="关闭回看图" autofocus @click="dialog.close()">×</button>
          </div>
          <img v-if="enlarged" :src="image" :alt="frame.title" />
          <div class="recap-bar">
            <span v-if="frames.length > 1" class="pager">
              <button type="button" aria-label="上一张" @click="move(-1)">‹</button>
              <span aria-live="polite">{{ index + 1 }} / {{ frames.length }}</span>
              <button type="button" aria-label="下一张" @click="move(1)">›</button>
            </span>
            <RouterLink :to="replay" @click="dialog.close()">回到演示 ↗</RouterLink>
          </div>
        </dialog>
      </figure>
    </div>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { tours, episodeRoute } from '@/data/episodes.js'
import recaps from '@/data/recaps.json'

// 章节路由按 fullPath 挂载。退出时的过渡仍然使用原章节的索引。
const route = useRoute()
const frames = recaps[route.name]
// 感受野一节优先展示多层读取范围，其他段落从映射的第一张图开始。
const preferred = route.name === 'basic-forward' ? { 4: { scene: 'forward', step: 11 } } : {}
const tour = tours.find(t => t.id === route.meta.stage)
const index = ref(0)
const frame = computed(() => frames[index.value])
const card = ref(null)
const dialog = ref(null)
const enlarged = ref(false)
const image = computed(() => {
  const name = [tour.id, frame.value.scene, frame.value.step].join('-')
  return new URL(`../assets/recaps/${name}.webp`, import.meta.url).href
})
const scene = computed(() => tour.scenes.find(s => s.id === frame.value.scene))
const source = computed(() => scene.value.no + (scene.value.entry ? ' 实验' : ' 总览') + ' · 第 ' + frame.value.order + ' 步')
const replay = computed(() => episodeRoute(tour, scene.value, frame.value.step))
function move(delta) {
  index.value = (index.value + delta + frames.length) % frames.length
}

// 要点与分镜有明确映射才跟随正文。手动翻图后，进入下一个要点前保留读者的选择。
let observer
onMounted(() => {
  const points = card.value.parentElement.querySelectorAll('.point-card')
  if (!points.length || frames.length < 2) return
  observer = new IntersectionObserver(entries => {
    if (!card.value || dialog.value?.open || getComputedStyle(card.value).position !== 'sticky') return
    for (const entry of entries) {
      if (!entry.isIntersecting) continue
      const point = Number(entry.target.id.slice(6))
      const target = preferred[point]
      const next = frames.findIndex(f => f.point === point && (!target || (f.scene === target.scene && f.step === target.step)))
      if (next >= 0) index.value = next
    }
  }, { rootMargin: '-15% 0px -65% 0px' })
  points.forEach(p => observer.observe(p))
})
onBeforeUnmount(() => observer?.disconnect())
</script>

<style scoped>
:global(.main:has(.recap-layout)) { overflow-x:clip; min-width:0 }
.recap-layout { container-type:inline-size }
.recap-grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(340px,38%); gap:24px; align-items:start; margin-bottom:28px }
.recap-grid :slotted(.points-list), .recap-grid :slotted(.page-subtitle) { max-width:none; min-width:0; margin:0 }
.recap { position:sticky; top:24px; border:1px solid var(--border); border-radius:14px; overflow:hidden; background:var(--bg-card) }
.recap-bar, figcaption { display:flex; align-items:center; justify-content:space-between; padding:10px 16px; gap:10px; font-size:13px }
.recap-tag, .pager { display:flex; align-items:center; gap:7px }
.recap-tag { font-weight:600; color:var(--accent) }
.pager { font-size:12px; color:var(--text-muted); font-variant-numeric:tabular-nums }
.recap-bar button { padding:0; display:grid; place-items:center; width:32px; min-height:32px; font-size:20px; line-height:1 }
.preview { position:relative; display:block; width:100%; border:0; border-block:1px solid var(--border); border-radius:0; padding:0; cursor:zoom-in; background:#fcfdff }
img { display:block; width:100%; object-fit:contain }
.preview img { aspect-ratio:1.88 }
.zoom { position:absolute; right:8px; bottom:8px; width:24px; height:24px; padding:4px; border-radius:6px; color:#203855; background:#ffffffea; box-shadow:0 1px 6px #102c4b23 }
figcaption { line-height:1.5; font-weight:550; padding-block:14px }
figcaption small { display:block; margin-bottom:3px; font-size:11px; font-weight:400; color:var(--text-muted) }
a { white-space:nowrap; font-size:13px }
dialog { width:min(960px,95vw); max-height:94dvh; margin:auto; border:0; border-radius:16px; color:var(--text); background:var(--bg-card); box-shadow:var(--shadow) }
dialog::backdrop { background:#08172caa }
dialog img { max-height:calc(94dvh - 112px) }
dialog .recap-bar button { width:40px; min-height:40px }
@container (width < 910px) {
  .recap-grid { grid-template-columns:minmax(0,1fr); gap:16px }
  .recap { grid-row:1; position:static; width:100%; max-width:640px; justify-self:center }
  .recap-bar, figcaption { padding:9px 12px }
}
@media (max-height:540px) {
  .recap { position:static }
}
</style>
