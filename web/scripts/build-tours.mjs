import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { renderTour } from '../plugins/tours.js'
import { atlas } from '../tours/story/atlas.js'
import { tours } from '../src/data/episodes.js'

const dir = process.argv[2] || 'dist/tours'
mkdirSync(dir, { recursive: true })
for (const episode of tours) {
  const out = join(dir, episode.id + '.html')
  writeFileSync(out, renderTour(episode))
  const plan = atlas[episode.id]
  console.log(out, plan ? plan.acts.length+' 幕，'+Object.keys(plan.topics).length+' 个技术章' : episode.scenes.length+' 幕')
}
