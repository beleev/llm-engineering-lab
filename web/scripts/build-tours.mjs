import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { renderTour } from '../plugins/tours.js'
import { episodes } from '../src/data/episodes.js'

const dir = process.argv[2] || 'dist/tours'
mkdirSync(dir, { recursive: true })
for (const episode of episodes) {
  const out = join(dir, episode.id + '.html')
  writeFileSync(out, renderTour(episode))
  console.log(out, episode.scenes.length+' 幕')
}
