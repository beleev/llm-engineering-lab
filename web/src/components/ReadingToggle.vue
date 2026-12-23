<template>
  <label class="reading-toggle">
    <input v-model="reading" type="checkbox" role="switch" />
    同步阅读
  </label>
</template>

<script>
import { ref } from 'vue'

// 内嵌与展开演示共用这个选择，刷新后回到同步阅读。
export const reading = ref(true)
export default { setup: () => ({ reading }) }
</script>

<style scoped>
.reading-toggle { display:inline-flex; align-items:center; gap:7px; white-space:nowrap; cursor:pointer; font-size:13px; min-height:38px }
input { appearance:none; display:grid; align-items:center; width:29px; height:17px; border-radius:12px; background:#8290a7; cursor:pointer }
input::after { content:''; background:white; width:13px; height:13px; margin-left:2px; border-radius:50% }
input:checked { background:#0d7e71 }
input:checked::after { transform:translateX(12px) }
input:focus-visible { outline:2px solid currentColor; outline-offset:3px }
</style>
