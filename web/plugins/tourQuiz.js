import katex from 'katex'
import models from '../src/data/quiz/models.js'
import train from '../src/data/quiz/train.js'
import finetune from '../src/data/quiz/finetune.js'
import infer from '../src/data/quiz/infer.js'
import agent from '../src/data/quiz/agent.js'

const byStage = { models, train, finetune, infer, agent }

// 在构建期排好本阶段题目的算式。浏览器原生显示 MathML，离线文件无需加载字体或 KaTeX。
function format(value) {
  return value.split(/(\$[^$\n]+\$)/).map((part,i) => {
    if (!(i%2)) return part.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
    return katex.renderToString(part.slice(1,-1), { output:'mathml', trust:false, strict:'ignore' })
      .replace(' xmlns="http://www.w3.org/1998/Math/MathML"','')
      .replace(/<annotation[^>]*>.*?<\/annotation>/g,'')
  }).join('')
}

export function tourQuiz(tour) {
  const quiz = byStage[tour.id]
  return Object.fromEntries(tour.scenes.filter(s=>s.entry).map(({chapter})=>[
    chapter, quiz[chapter].map(({q,options,answer,why})=>({
      q:format(q), options:options.map(format), answer, why:format(why),
    })),
  ]))
}
