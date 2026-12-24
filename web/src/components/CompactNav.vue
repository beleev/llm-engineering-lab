<template>
  <nav class="compact-nav" aria-label="精简课程目录">
    <RouterLink :to="{name:'home'}" class="rail-item" title="主线总览" aria-label="主线总览">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10 12 3l9 7v11h-7v-7h-4v7H3z"/></svg>
      主线
    </RouterLink>
    <template v-for="stage in stages" :key="stage.id">
      <RouterLink class="rail-item" :to="{name:stage.route}" :class="{active:stage.id===route.meta.stage}"
                  :title="stage.idx+'.0 '+stage.title" :aria-label="stage.idx+'.0 '+stage.title">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="icons[stage.id][1]"/></svg>
        {{ icons[stage.id][0] }}
      </RouterLink>
      <div v-if="stage.id===route.meta.stage" class="rail-topics">
        <template v-for="group in groups" :key="group.id">
          <button type="button" class="topic" :class="{active:group.id===route.meta.groupId}"
                  :title="group.title" :aria-label="group.number+' '+group.title"
                  :popovertarget="'quick-'+group.id" @click="place">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="topics[group.id.slice(stage.id.length+1)] || book"/></svg>
            {{ group.number }}
          </button>
          <div class="quick-links" popover :id="'quick-'+group.id" :aria-label="group.title"
               @keydown.esc.stop @click="follow">
            <strong>{{ group.number }}　{{ group.title }}</strong>
            <RouterLink v-for="c in group.chapters" :key="c.route" :to="{name:c.route}">
              <span>{{ c.number }}</span>{{ c.label }}
            </RouterLink>
          </div>
        </template>
      </div>
    </template>
    <RouterLink v-for="item in extra" :key="item[0]" class="rail-item" :to="{name:item[0]}" :title="item[1]">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="item[2]"/></svg>
      {{ item[1] }}
    </RouterLink>
  </nav>
</template>

<script setup>
import { useRoute } from 'vue-router'
import { stages } from '@/data/models.js'
defineProps({ groups: Array })
const route = useRoute()
const book = 'M12 6Q6 2 2 5v14q5-3 10 0 5-3 10 0V5q-4-3-10 1v13'
const icons = {
  basic:['原理','M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5'],
  models:['架构','M9 3h6v5H9zM3 16h6v5H3zM15 16h6v5h-6zM12 8v4M6 16v-4h12v4'],
  train:['训练','M3 3v18h18M7 15l4-5 4 2 6-8M16 4h5v5'],
  finetune:['微调','M3 6h4m5 0h9M3 12h11m5 0h2M3 18h5m5 0h8M7 4h5v4H7zM14 10h5v4h-5zM8 16h5v4H8z'],
  infer:['推理','M14 2 4 14h7l-1 8 10-12h-7z'],
  agent:['应用','M12 3v4M4 7h16v13H4zM2 12v4m20-4v4M9 12v1m6-1v1M9 17h6'],
}
const extra = [
  ['fast-track','速成','M5 4l8 8-8 8M12 4l8 8-8 8'],
  ['compare','对照','M3 4h18v16H3zM3 10h18M12 4v16'],
  ['glossary','术语',book],
]
const topics = {
  forward:'M3 12h17m-6-6 6 6-6 6', learning:'M20 12H4m6-6-6 6 6 6',
  transformer:icons.models[1], sequence:'M2 8h12l-3-3m11 11H10l3 3', experts:'M4 3v5l8 5 8-5V3m-8 10v8',
  multimodal:'M3 4h18v16H3zM3 17l6-6 4 4 3-3 5 5M16 8h1', generation:'M12 2l3 7 7 3-7 3-3 7-3-7-7-3 7-3z',
  'data-scale':icons.train[1], parallel:'M3 7h18m-4-4 4 4-4 4M21 17H3m4-4-4 4 4 4', optimization:icons.finetune[1],
  validation:'M4 12l5 5L20 6', adaptation:'M3 12h5l2-7 4 14 2-7h5', preference:'M3 7h18M3 12h13M3 17h8',
  rl:'M20 12a8 8 0 1 1-3-6l3 3m0-6v6h-6', delivery:'M4 5h16v16H4zM8 5v6h8V5M8 21v-6h8v6',
  cache:icons.basic[1], decoding:'M9 5l-7 7 7 7m6-14 7 7-7 7', compute:'M6 6h12v12H6zM9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4',
  serving:'M3 4h18v6H3zM3 14h18v6H3zM7 7h1m-1 10h1', foundations:icons.agent[1], tools:icons.finetune[1],
  memory:icons.basic[1], knowledge:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0m-2 5 6 6', runtime:icons.models[1],
  evaluation:'M3 4h18v16H3zm4 8 3 3 7-7', applications:'M3 4h18v13H3zm9 13v4m-5 0h10',
}
// 使用原生弹出层，点空白或按 Esc 关闭。短目录出现在所点图标旁边。
function place(event) {
  const button = event.currentTarget
  const panel = button.popoverTargetElement
  const y = button.getBoundingClientRect().top
  const top = Math.max(12, Math.min(y, innerHeight - 68 - panel.children.length * 40))
  panel.style.setProperty('--panel-top', top + 'px')
}
function follow(event) {
  if (event.target.closest('a')) event.currentTarget.hidePopover()
}
</script>

<style scoped>
.compact-nav { padding:10px 0; align-items:center; gap:4px }
svg { width:20px; height:20px; fill:none; stroke:currentColor; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round }
.rail-item, .topic {
  display:flex; flex-direction:column; justify-content:center; align-items:center; gap:3px;
  width:48px; min-height:52px; padding:4px; border:none; border-radius:10px;
  background:transparent; color:var(--text-muted); font-size:11px; font-weight:550; line-height:1.3;
}
.rail-item:hover, .topic:hover, .quick-links a:hover { color:var(--accent); background:var(--bg-card); text-decoration:none }
.rail-item.active, .router-link-exact-active, .topic.active, .topic:has(+ :popover-open) { color:var(--accent); background:var(--accent-soft) }
.rail-topics { border-block:1px solid var(--border); padding:5px 0; display:grid; gap:3px }
.rail-topics:empty { display:none }
.topic { min-height:39px; gap:2px; font-variant-numeric:tabular-nums; font-size:10.5px }
.topic svg { width:16px; height:16px }
.quick-links {
  position:fixed; inset:var(--panel-top) auto auto calc(var(--nav-width) + 8px); margin:0; width:320px;
  max-height:calc(100dvh - var(--panel-top) - 12px); overflow:auto; background:var(--bg-elev); color:var(--text);
  padding:8px; border:1px solid var(--border); border-radius:14px; box-shadow:0 10px 36px #0b142a25;
}
.quick-links strong { display:block; font-size:13px; padding:10px 12px; border-bottom:1px solid var(--border) }
.quick-links a { display:flex; align-items:baseline; min-height:40px; padding:9px 12px; gap:10px; font-size:13px; color:var(--text); border-radius:7px }
.quick-links a span { color:var(--accent); font-variant-numeric:tabular-nums }
</style>
