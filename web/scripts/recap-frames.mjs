// 用总览和实验自己的索引选帧，站内回放也使用这里的 scene 和 step。
import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import { basicTour, stageTours } from '../src/data/episodes.js'
import { readingAt } from '../src/data/tourReading.js'
import { atlas } from '../tours/story/atlas.js'
import { sequence } from '../tours/story/frames.js'
import { guide } from '../tours/basic/guide.js'
import { pages } from '../tours/course/player.js'

export const frames = []
const basicSteps = {
  data: [1.1, 2], forward: [1.2, 3, 5, 6, 9.1, 11, 12], backward: [1.1, 2.1, 3.1, 6], optim: [1.2, 2.2, 4],
}
for (const tour of [basicTour, ...stageTours]) {
  const stage = tour.id
  const story = (await import(`../tours/story/${stage}.js`)).default
  const slides = sequence(atlas[stage], story, {})
  const add = (chapter, scene, step, title, extra = {}) => {
    const { point } = readingAt(stage, { chapter, step, ...extra })
    const order = stage === 'basic' && scene !== 'overview'
      ? guide[scene].findIndex(p => p.id === step) + 1 : step
    frames.push({ stage, chapter, scene, step, order, point, title })
  }
  slides.forEach((slide,i) => {
    const chapter = tour.scenes.find(s => s.id === slide.labs[0]).chapter
    add(chapter, 'overview', i+1, slide.note.title, slide)
  })
  const experiments = tour.course ? pages(tour, (await import(`../tours/course/${stage}.js`)).default) : []
  for (const {id, chapter} of tour.scenes.filter(s => s.entry)) {
    if (!tour.course) {
      for (const step of basicSteps[id]) add(chapter, id, step, guide[id].find(p => p.id === step).action)
    } else {
      // 对没有进入故事主线的技术章也保留自己的实验。每个对照实验选操作后的代表帧。
      for (const {scene, step, run, i} of experiments) {
        if (scene.id === id && i === Math.floor(run.labels.length/2)) add(chapter, id, step, run.question)
      }
    }
    assert(frames.some(f => f.chapter === chapter), chapter+' 缺少回看画面')
  }
}
if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(JSON.stringify(frames))
