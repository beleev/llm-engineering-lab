<!-- 回放来自 Python 实际执行; 沿用 LabFrame, 与现有章节和目录合并。sub 是所有知识实验共用的读法说明, 每组实验自己的解释在 challenge 里。 -->
<template>
  <LabFrame v-for="entry in entries" :key="entry.id" :title="entry.title"
            sub="- 模拟什么: 离线回放真实 Python 对照实验的运行结果, 顶部标题标明验证的问题与对应源码路径。
  所有条件都已在 Python 环境中提前运行完毕, 前端直接读取输出记录, 不在浏览器里训练模型或调用外部 API。
- 图上是什么: 左侧是执行记录与源码, 右侧是实测指标:
  - 左栏执行记录: 按运行顺序展示当前条件下的步骤与中间输出 (原始 token 序列与 JSON 结构原样保留)。
  - 左栏底部注记: 说明实验的简化前提与适用边界。
  - 左栏源码折叠区: 点击可展开入口函数 experiment 的完整 Python 实现。
  - 右栏读数面板: 汇总当前条件下的量化指标, 「是 / 否」表示对应断言或性质是否成立。
- 可以做什么: 点击顶部按钮切换不同对照条件, 左栏执行记录与右栏指标会同步切换。
- 应该看到: 切换条件时重点对比右栏同一指标的变化幅度与方向。建议按以下顺序验证:
  1. 先读底部「试一试」的问题并自行判断预期结果。
  2. 切换顶部各对照条件核对实测读数。
  3. 展开参考解析, 对照实验设计与关键数值的含义。"
            :module="entry.module" :run="entry.run" :challenge="entry.challenge" class="completion-lab" :data-experiment="entry.id">
    <template #controls>
      <div class="row" role="group" :aria-label="entry.title + ': 选择实验条件'">
        <button v-for="condition in entry.conditions" :key="condition.id" type="button"
                :class="{ active: current(entry).id === condition.id }" :aria-pressed="current(entry).id === condition.id"
                @click="selected[entry.id] = condition.id">{{ condition.label }}</button>
      </div>
    </template>
    <div class="replay-details">
      <p v-for="(step, i) in current(entry).steps" :key="i" class="step">{{ step }}</p>
      <p v-if="current(entry).note" class="lab-note">{{ current(entry).note }}</p>
      <SourceSnippet :key="entry.module" :src="entry.module + ':experiment'" />
    </div>
    <template #stats>
      <div aria-live="polite" aria-atomic="true">
        <div v-for="(value, key) in current(entry).metrics" :key="key" class="kv">
          <span>{{ key }}</span><b>{{ format(value) }}</b>
        </div>
      </div>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, reactive } from 'vue'
import { useRoute } from 'vue-router'
import LabFrame from '@/components/lab/LabFrame.vue'
import SourceSnippet from '@/components/SourceSnippet.vue'
import records from '@/data/knowledge-completion.json'
const route = useRoute()
const selected = reactive({})
const entries = computed(() => records.entries.filter(entry => entry.routes.includes(route.name)))
const current = entry => entry.conditions.find(condition => condition.id === selected[entry.id]) || entry.conditions[0]
const format = value => Array.isArray(value) ? value.join(', ') : typeof value === 'boolean' ? (value ? '是' : '否') : value
</script>

<style scoped>
.row { display: flex; flex-wrap: wrap; gap: 6px; }
.replay-details { min-width: 0; }
.step { white-space: pre-wrap; overflow-wrap: anywhere; margin-bottom: 10px; font-size: 13px; }
.kv { gap: 12px; align-items: baseline; }
.kv > span, .kv > b { overflow-wrap: anywhere; min-width: 0; }
.kv > b { max-width: 65%; }
</style>
