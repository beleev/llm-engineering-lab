<template>
  <div v-if="lesson" class="reading-modes" role="group" aria-label="阅读方式">
    <label v-for="(label, value) in modes" :key="value">
      <input type="radio" :name="name" :value="value" v-model="lessonMode" />
      <span>{{ label }}</span>
    </label>
  </div>
  <label v-else class="reading-toggle">
    <input v-model="reading" type="checkbox" role="switch" />
    同步阅读
  </label>
</template>

<script>
import { ref, useId } from 'vue'

// 内嵌与展开演示共用这个选择，刷新后回到同步阅读。
export const reading = ref(true)
// 1.0 的阅读方式独立于其他阶段，进入实验或展开后保留选择。
export const lessonMode = ref('step')
const modes = { step:'本步讲解', article:'连续阅读', off:'只看演示' }
export default {
  props: { lesson:Boolean },
  setup: () => ({ reading, lessonMode, modes, name:useId() }),
}
</script>

<style scoped>
.reading-toggle { display:inline-flex; align-items:center; gap:7px; white-space:nowrap; cursor:pointer; font-size:13px; min-height:38px }
.reading-toggle input { appearance:none; display:grid; align-items:center; width:29px; height:17px; border-radius:12px; background:#8290a7; cursor:pointer }
.reading-toggle input::after { content:''; background:white; width:13px; height:13px; margin-left:2px; border-radius:50% }
.reading-toggle input:checked { background:#0d7e71 }
.reading-toggle input:checked::after { transform:translateX(12px) }
.reading-toggle input:focus-visible { outline:2px solid currentColor; outline-offset:3px }

.reading-modes { display:flex; padding:3px; gap:2px; border-radius:10px; background:color-mix(in srgb,var(--text) 6%,var(--bg-card)); color:var(--text-muted); font-size:13px; line-height:1.4 }
.reading-modes label { position:relative; white-space:nowrap; cursor:pointer }
.reading-modes span { display:block; padding:7px 12px; border-radius:7px }
.reading-modes input { position:absolute; inset:0; width:100%; height:100%; margin:0; opacity:0; cursor:pointer }
.reading-modes input:checked + span { background:var(--bg-card); box-shadow:0 1px 4px #142d5221; color:var(--text); font-weight:600 }
.reading-modes input:focus-visible + span { outline:2px solid var(--accent) }
@media(max-width:600px) {
  .reading-modes { font-size:12px; gap:0 }
  .reading-modes span { padding:7px 8px }
}
@media(max-width:360px) {
  .reading-modes span { padding-inline:5px }
}
</style>
