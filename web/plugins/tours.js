import { atlas } from '../tours/story/atlas.js'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { tourQuiz } from './tourQuiz.js'
import { trainingSources } from './training.js'
import { buildSync } from 'esbuild'
import { tours } from '../src/data/episodes.js'

// 预览、生产构建、离线导出共用同一个打包入口。每集只包含自己的分镜。
const root = fileURLToPath(new URL('../tours/', import.meta.url))
export function renderTour(episode) {
  const basic = episode.id === 'basic'
  const course = episode.course
  const plan = JSON.stringify(atlas[episode.id])
  const { outputFiles } = buildSync({
    stdin: {
      contents: course
        ? `import { start } from './course/player.js'
           import story from './story/${episode.id}.js'
           import book from './course/${episode.id}.js'
           start(${JSON.stringify(episode)}, book, ${JSON.stringify(tourQuiz(episode))}, ${plan}, story)`
        : basic
        ? `import { start } from './basic/main.js'
           import story from './story/basic.js'
           start(${JSON.stringify(episode)}, ${JSON.stringify(trainingSources())}, ${plan}, story)`
        : `import { start } from './player.js'
        import scenes, { example } from './episodes/${episode.id}.js'
        start(${JSON.stringify(episode)}, scenes, example)`,
      resolveDir: root,
    },
    bundle: true, write: false, format: 'iife', target: 'es2022', charset: 'utf8',
    // 阶段演示内嵌 Three.js 和许可。离线可用，也不增加首页的依赖。
    ...((basic || course) && { minify:true, banner:{js:'/*! '+readFileSync(new URL('../node_modules/three/LICENSE',import.meta.url),'utf8')+' */'} }),
  })
  const template = course ? 'course/index.html' : basic ? 'basic/index.html' : 'player.html'
  const styles = basic || course ? ['basic/player.css', 'basic/guide.css'] : ['player.css', 'example.css']
  if (course) styles.push('course/course.css')
  if (basic || course) styles.push('story/story.css')
  return readFileSync(root + template, 'utf8')
    .replace('<!--title-->', () => basic || course ? episode.name : episode.name + ' · ' + episode.question)
    .replace('<!--style-->', () => `<style>${styles.map(path => readFileSync(root + path,'utf8')).join('\n')}</style>`)
    .replace('<!--script-->', () => `<script>${outputFiles[0].text.replace(/<\/script/gi, '<\\/script')}</script>`)
}

export default function interactiveTours() {
  const documents = new Map()
  return {
    name: 'interactive-tours',
    config(_, { command }) {
      if (command !== 'build') return
      // 下载版保留固定文件名，站内按实际 HTML 版本加载，避免新页面读到旧播放器。
      const versions = {}
      for (const episode of tours) {
        const html = renderTour(episode)
        documents.set(episode.id, html)
        versions[episode.id] = createHash('sha256').update(html).digest('hex').slice(0, 12)
      }
      return { define: { 'import.meta.env.TOUR_VERSIONS': JSON.stringify(versions) } }
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const path = req.url.split('?')[0]
        const match = tours.find(e => path === `${server.config.base}tours/${e.id}.html`)
        if (!match) return next()
        res.setHeader('Content-Type', 'text/html; charset=utf-8')
        res.setHeader('Cache-Control', 'no-cache')
        res.end(renderTour(match))
      })
    },
    generateBundle() {
      for (const [id, source] of documents) {
        this.emitFile({ type: 'asset', fileName: 'tours/' + id + '.html', source })
      }
    },
  }
}
