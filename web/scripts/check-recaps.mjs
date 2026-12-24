import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { frames } from './recap-frames.mjs'
import { chapterGroups } from '../src/data/chapterGroups.js'

const index = JSON.parse(readFileSync(new URL('../src/data/recaps.json',import.meta.url)))
const chapters = Object.values(chapterGroups).flatMap(groups => groups.flatMap(g => g.routes))
assert.deepEqual(Object.keys(index).sort(), chapters.sort(), '章节与回看索引不一致')
const expected = {}
for (const {stage, chapter, scene, step, order, point, title} of frames) {
  const image = new URL(`../src/assets/recaps/${stage}-${scene}-${step}.webp`,import.meta.url)
  assert.equal(readFileSync(image).toString('ascii',8,12), 'WEBP', image.pathname)
  assert(order > 0 && title, chapter)
  ;(expected[chapter] ??= []).push({scene,step,order,point,title})
}
assert.deepEqual(index, expected, '分镜已经改变，请重新运行 scripts/capture-recaps.py')
console.log(`回看图通过　${chapters.length} 章，${frames.length} 张图`)
