import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { stageTours, episodeRoute } from '../src/data/episodes.js'
import { chapterGroups } from '../src/data/chapterGroups.js'
import { renderTour } from '../plugins/tours.js'
import { pages } from '../tours/course/player.js'
import { softmax, sum } from '../tours/course/ink.js'

// Three.js 内部用计时器等候 GPU。逐个检查教程脚本和模板，避免引入定时播放。
const root=new URL('../tours/',import.meta.url)
for(const file of readdirSync(root,{recursive:true})) {
  if (/\.(js|html)$/.test(file)) {
    assert.doesNotMatch(readFileSync(new URL(file,root),'utf8'),/\bset(?:Interval|Timeout)\s*\(/,file)
  }
}

const experiments = new Map()
let steps=0, chapters=0, questions=0, labs=0
assert.deepEqual(stageTours.map(t=>t.id),Object.keys(chapterGroups).filter(k=>k!=='basic'))
for (const tour of stageTours) {
  const book=(await import(`../tours/course/${tour.id}.js`)).default
  const quiz=(await import(`../src/data/quiz/${tour.id}.js`)).default
  const routes=chapterGroups[tour.id].flatMap(g=>g.routes)
  assert.deepEqual(Object.keys(book.lessons).sort(),[...routes].sort())
  assert.deepEqual(tour.scenes.filter(s=>s.entry).map(s=>s.chapter),routes)
  chapters+=routes.length
  const list=pages(tour,book)
  steps+=list.length
  assert.equal(list[0].scene.id,'overview')
  assert.equal(list.at(-1).scene.id,'review')
  for (const id of routes) {
    const entries=list.filter(p=>p.scene.chapter===id)
    assert.equal(episodeRoute(tour,entries[0].scene).query.scene,id)
    assert(quiz[id].length>0)
    for (const item of quiz[id]) {
      assert(item.why && item.options[item.answer])
      questions++
    }
    experiments.set(id,entries)
    const drawings=new Set()
    for (const [n,{step,count,run,i,label}] of entries.entries()) {
      assert.equal(step,n+1)
      assert.equal(count,entries.length)
      assert(label && run.question && run.lead && run.labels.length>1)
      const knob=run.dial
      if (knob && !i) labs++
      for (const value of knob?[knob.value,knob.min,knob.max]:[undefined]) {
        const [svg,result,working]=run.draw(i,value)
        assert(!/NaN|undefined|Infinity|<script/.test(svg+result+(working||'')),id)
        assert(svg.includes('<text') && result && (working||run.proof),id)
        for (const [,k] of svg.matchAll(/data-pick="(\d+)"/g)) assert(Number(k)<run.labels.length,id)
        if (value===knob?.value) drawings.add(svg)
      }
    }
    assert(drawings.size>=entries.length,id+' 存在未变化的步骤')
  }
  const html=renderTour(tour)
  // 只排除创建 DOM 元素使用的 XHTML 命名空间。其他 URL 仍视为离线依赖。
  const offline=html.replaceAll('createElementNS("http://www.w3.org/1999/xhtml",','createElementNS(')
  assert.doesNotMatch(offline,/<script[^>]*src=|<link |https?:\/\/|setInterval\(/i,tour.id)
  assert(html.includes('原理与自测') && !html.includes('<!--script-->'))
}

const snapshot=(id,step=1,value)=>{
  const {run,i}=experiments.get(id)[step-1]
  return run.draw(i,value).join(' ')
}
assert(Math.abs(sum(softmax([1000,1001]))-1)<1e-12)
assert.match(snapshot('attention',2,64),/512 B/)
assert.match(snapshot('position',2),/相似度 0.5/)
assert.match(snapshot('train-memory',4,4),/28 GB/)
assert.match(snapshot('train-pipeline-schedules',2),/峰值 2 份.*20%/)
assert.match(snapshot('train-eval',2,2),/70%/)
assert.match(snapshot('train-collectives-loop',7),/2.5/)
assert.equal(snapshot('infer-compute',2).match(/加权结果 ([\d.]+)/)[1],snapshot('infer-compute',3).match(/加权结果 ([\d.]+)/)[1])
assert.match(snapshot('finetune-lora',3,32),/训练 128 个数/)
assert.match(snapshot('finetune-ppo',3,1),/0.8 的优势/)
assert.match(snapshot('infer-kv-footprint',4,4096),/144 MiB/)
assert.match(snapshot('infer-kv-memory',3),/P1 → P3 → P6/)
assert.match(snapshot('agent-evals',3,70),/97.3%.*34.3%/)
assert.match(snapshot('agent-agent-society',3),/总收益 12/)
console.log(`阶段交互演示通过　${chapters} 章，${steps} 步，${labs} 个参数实验，${questions} 道练习。`)
