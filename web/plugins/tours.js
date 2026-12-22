import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { buildSync } from 'esbuild'
import { episodes } from '../src/data/episodes.js'

// 预览、生产构建、离线导出共用同一个打包入口。每集只包含自己的分镜。
const root = fileURLToPath(new URL('../tours/', import.meta.url))
export function renderTour(episode) {
  const { outputFiles } = buildSync({
    stdin: {
      contents: `import { start } from './player.js'
        import scenes, { example } from './episodes/${episode.id}.js'
        start(${JSON.stringify(episode)}, scenes, example)`,
      resolveDir: root,
    },
    bundle: true, write: false, format: 'iife', target: 'es2022', charset: 'utf8',
  })
  return readFileSync(root + 'player.html', 'utf8')
    .replace('<!--title-->', () => episode.name + ' · ' + episode.question)
    .replace('<!--style-->', () => `<style>${readFileSync(root + 'player.css', 'utf8')}\n${readFileSync(root + 'example.css', 'utf8')}</style>`)
    .replace('<!--script-->', () => `<script>${outputFiles[0].text}</script>`)
}

export default function tours() {
  return {
    name: 'interactive-tours',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const path = req.url.split('?')[0]
        const match = episodes.find(e => path === `${server.config.base}tours/${e.id}.html`)
        if (!match) return next()
        res.setHeader('Content-Type', 'text/html; charset=utf-8')
        res.setHeader('Cache-Control', 'no-cache')
        res.end(renderTour(match))
      })
    },
    generateBundle() {
      for (const e of episodes) {
        this.emitFile({ type: 'asset', fileName: `tours/${e.id}.html`, source: renderTour(e) })
      }
    },
  }
}
