import assert from 'node:assert/strict'
import './check-basic.mjs'
import './check-course.mjs'
import './check-story.mjs'
import './check-recaps.mjs'
import { chapterGroups } from '../src/data/chapterGroups.js'
import { episodes } from '../src/data/episodes.js'
import { renderTour } from '../plugins/tours.js'
import { positions, kvBytes, allocate, shared, attend, dot, rotated,
  samples, mean, partition, aggregate, update, ring } from '../tours/calculations.js'

const routes = new Set(Object.values(chapterGroups).flatMap(g => g.flatMap(s => s.routes)))
const entries = new Set()
for (const episode of episodes) {
  const { default: scenes, example } = await import(`../tours/episodes/${episode.id}.js`)
  assert(episode.question && example.art && example.actions && example.results)
  for (const pair of [example.results, example.actions, example.questions].filter(Boolean)) {
    assert.equal(pair.length, 2)
    assert(pair.every(text => text && !/NaN|undefined/.test(text)))
    assert.notEqual(pair[0], pair[1])
  }
  assert(!episode.scenes.some(s=>s.id === 'simple'))
  assert.deepEqual(Object.keys(scenes), episode.scenes.map(s => s.id))
  for (const s of episode.scenes) {
    assert(routes.has(s.chapter), s.chapter)
    if (s.entry) entries.add(s.chapter)
    const scene = scenes[s.id]
    assert(scene.hint && scene.note && scene.options.length >= 2)
    scene.options.forEach((_,i) => {
      const hint = typeof scene.hint === 'function' ? scene.hint(i) : scene.hint
      for (const text of [hint,scene.result(i),scene.math ? scene.math(i) : '']) {
        assert(typeof text === 'string' && !/NaN|undefined/.test(text), s.id)
      }
    })
  }
  const html = renderTour(episode)
  assert(!/<script[^>]*src=|<link |https?:\/\//i.test(html), '离线放映不能依赖外部资源')
}
assert(episodes.every(e => e.scenes.every(s => entries.has(s.chapter))))
assert.deepEqual(positions(6,4,false),[6,7,8,9])
assert.deepEqual(positions(6,4,true),[6,1,1,1])
assert.equal(kvBytes(8192,8),2**30)
assert.equal(kvBytes(16384,8),2**31)
assert.equal(kvBytes(8192,32),4*2**30)
assert.equal(allocate([9,5,7],4,32,16).rows.length,2)
assert.equal(allocate([9,5,7],4,32).used,28)
assert.equal(allocate([9,5,7],2,32).used,24)
assert.equal(shared([1,2,3,4,5,6],[1,2,3,4,5,7],4),4)
assert.equal(shared([1,2,3,4],[2,2,3,4],4),0)

const close = (a,b) => assert(Math.abs(a-b)<1e-10, `${a} != ${b}`)
const {weights,output} = attend([2,0],[[2,0],[0,2],[100,0]],[[1,0],[0,1],[0,0]],1,2)
close(weights[0]+weights[1],1)
assert.equal(weights[2],0)
assert.deepEqual(output,weights.slice(0,2))
close(dot(rotated(1),rotated(3)),dot(rotated(4),rotated(6)))

const weighted=partition(4,true)
assert.equal(aggregate(weighted,false),5.25)
assert.equal(aggregate(weighted,true),mean(samples))
assert.equal(update(mean(samples)),8)
const inputs=partition(4).map(({avg})=>[avg,avg+1,avg+2,avg+3])
const frames=ring(inputs)
assert.equal(frames.length,7)
assert.deepEqual(frames[3].rows.map((r,i)=>r[(i+1)%4]),[20,24,28,16])
for (const row of frames.at(-1).rows) assert.deepEqual(row,[16,20,24,28])
assert.deepEqual(inputs[0],[1,2,3,4])
console.log(`通过　${episodes.length} 集，${episodes.flatMap(e=>e.scenes).length} 幕，${entries.size} 个章节入口。KV、Attention 与环形归约数值一致。`)
