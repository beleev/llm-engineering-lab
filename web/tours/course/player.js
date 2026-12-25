import { play } from '../story/player.js'
import { createSpace } from '../basic/space.js'
import { walkthrough } from '../basic/walk.js'

const $ = s => document.querySelector(s)
const html = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')

// 实验中的每个状态都是可分享的一步。拖动刻度或点图中的对象，可在本实验内往返。
export function pages(tour,book) {
  const list = []
  for (const scene of tour.scenes) {
    if (!scene.entry) {
      list.push({ scene, chapter:book[scene.id], step:1, count:1 })
      continue
    }
    const chapter = book.lessons[scene.id]
    const count = chapter.runs.reduce((n,r)=>n+r.labels.length,0)
    let step=0
    for (const run of chapter.runs) {
      run.labels.forEach((label,i)=>list.push({ scene,chapter,step:++step,count,run,i,label }))
    }
  }
  return list
}

// 每个旋钮只做一次单变量对照。选在参数真正起作用的那幅图，避免例如
// 还没命中前缀就改变读取单价，或在 DPO 分差为零时比较 β。
const trials={
  attention:[0,128,'同样的头数，改变每头宽度后要存多少字节？'],
  position:[0,12,'位置差保持两格。每格的转角变了，点积还相同吗？'],
  diffusion:[0,42,'换一份噪声。总比例没变，比较左上角那一格的颜色。'],
  'train-memory':[3,8,'三类状态都分片后，加卡能省多少显存？'],
  'train-eval':[0,4,'仍只抽一份，改变五份里能答对的份数。'],
  'finetune-lora':[1,32,'固定秩为 1，观察旁路和基座的参数量怎样增长。'],
  'finetune-dpo':[1,2,'概率比不变，改变 β 会怎样缩放偏好分差？'],
  'finetune-ppo':[1,2,'只改变末尾的奖励，看看前面的动作能分到多少。'],
  'infer-kv-footprint':[0,16384,'头数不变。存下更长的对话需要多少空间？'],
  'infer-decode-control':[1,50,'温度不变，改变概率范围后还有几个词能被抽到？'],
  'agent-prompt-caching':[1,1,'命中同一段前缀，读一次还划算吗？'],
  'agent-evals':[1,90,'同样尝试两次。至少成功一次和两次都成功相差多少？'],
}
export function trialFor(page,chosen,preview) {
  const {run,i,scene}=page, knob=run?.dial
  if (!knob) return
  const [stop,target,hint]=trials[scene.id]
  if (i!==stop) return
  const alternative=chosen===target ? knob.value : target
  const format=n=>knob.format?.(n)??String(n)
  return {name:knob.name, value:preview?alternative:chosen, hint, prev:preview,
    change:format(chosen)+' → '+format(alternative), next:preview?null:'对照 '+format(alternative)}
}

function quizCard(question,n) {
  const card = document.createElement('article')
  // 只使用构建时已逐段转义并排版的题面。
  card.innerHTML = '<h3>'+n+'. '+question.q+'</h3>'+
    question.options.map((s,i)=>`<button data-answer="${i}">${String.fromCharCode(65+i)}　${s}</button>`).join('')+
    '<p role="status"></p>'
  card.onclick = event => {
    const button=event.target.closest('button')
    if (!button) return
    const correct=Number(button.dataset.answer)===question.answer
    card.querySelectorAll('button').forEach(b=>b.className='')
    button.className=correct?'ok':'wrong'
    card.querySelector('p').innerHTML=correct?'答对了。'+question.why:'再想一下。正确选项是 '+String.fromCharCode(65+question.answer)+'。'+question.why
  }
  return card
}

export function start(tour,book,quiz,plan,story) {
  const session = window.frameElement?.lab
  const list=pages(tour,book), track=$('.track'), sketch=$('#sketch')
  const dial=document.createElement('input')
  dial.type='range'
  const choices=session?.choices ?? new Map()
  if (session) session.choices=choices
  const observations=session?.observations??new Map()
  if (session) session.observations=observations
  const output=document.createElement('output')
  let route, at=0, proof='', currentRun
  dial.oninput=()=>{
    const {run,i}=list[at]
    if (!run.dial) return route.goLab(at-i+Number(dial.value))
    route.resetLabs()
    choices.set(at-i,Number(dial.value))
    route.goLab(at)
  }
  function show(index,stops) {
    if (index<0) return
    at=index%list.length
    const {scene,chapter,run,i,step,count,label}=list[at]
    const night=!run
    $('#guide').classList.toggle('night',night)
    $('#guide').dataset.scene=scene.id
    $('#chapter').innerHTML='<span>'+html(scene.no+'　'+chapter.name)+'</span>'
    $('#rail').innerHTML=night?'':'<span>'+html(scene.group)+'</span>'
    $('#crumb').textContent=night?chapter.crumb:label
    $('#counter').textContent=night?chapter.meta:step+' / '+count
    track.setAttribute('aria-valuemax',count)
    track.setAttribute('aria-valuenow',step)
    $('.track i').style.width=(100*step/count)+'%'
    const knob=run?.dial
    const chosen=knob ? choices.get(at-i) ?? knob.value : i
    const trial=trialFor(list[at],chosen,!!stops[at])
    const value=trial?.value??chosen
    // 若图底给出的是固定条件，实验可额外返回随设置变化的对照读数。
    const [picture,result,working,reading]=night?chapter.draw():run.draw(i,knob?value:undefined)
    $('#question').textContent=(run||chapter).question
    $('#why').textContent=night?chapter.lead:Array.isArray(run.lead)?run.lead[i]:run.lead
    if(trial?.prev) {
      $('#crumb').textContent=trial.name+' '+trial.change
      $('#why').textContent=trial.hint
    }
    sketch.innerHTML=picture
    sketch.setAttribute('aria-label',$('#question').textContent+'　'+result)
    $('#takeaway').textContent=result
    $('#calc').hidden=night
    proof=[working,run?.proof].filter(Boolean).join('\n\n')
    if (run!==currentRun || !dial.isConnected) {
      currentRun=run
      $('#control').replaceChildren()
      if (!night) {
        dial.min=knob?.min??0
        dial.max=knob?.max??run.labels.length-1
        dial.step=knob?.step??1
        dial.setAttribute('aria-label',knob?.name??'对照本实验的不同状态')
        $('#control').append(knob?.name??'拖动对照',dial,output)
      }
    }
    if (!night) {
      dial.value=value
      output.textContent=knob ? knob.format?.(value)??String(value) : label
      dial.setAttribute('aria-valuetext',output.textContent)
    }
    $('#prev').disabled=at===0
    $('#coming').textContent=list[at+1]?.label||list[at+1]?.chapter.name||'回到开场'
    $('#next').textContent=at===list.length-1?'再看一遍 ↺':'下一步 →'
    if (document.documentElement.scrollHeight>innerHeight) window.scrollTo(0,0)
    if (night) return
    const measure=reading||sketch.querySelector('[data-outcome]')?.textContent||result
    const display=n=>knob?.format?.(n)??String(n)
    const name=trial?.prev ? display(chosen) : list[at-1]?.label
    const earlier=observations.get(trial?.prev ? at : at-1)
    const compare=(trial?.prev || i>0) && earlier?.setting===(knob?chosen:null)
    const rows=[]
    if (compare && earlier.measure!==measure) rows.push([name,earlier.measure])
    rows.push([trial?.prev ? display(value) : label,measure])
    if(!trial?.prev) observations.set(at,{setting:knob?chosen:null,measure})
    // 只在分步阅读里展示实验读数，连续阅读继续使用教材原文。
    return {...trial,note:{
      title:trial?.prev ? trial.name+' · '+trial.change : label,
      body:working||plan.topics[scene.id],
      caption:trial?.prev ? '只改变'+trial.name : rows.length>1 ? '前后两步对照' : '本次观察',
      rows,explain:run.proof,
    }}
  }
  $('#pathline').innerHTML=book.path.split('|').map(html).join('<i>→</i>')
  $('#directory').onclick=()=>{
    const menu=$('#directoryPanel'), {scene}=list[route.isStory()?0:at]
    $('#outlineTitle').textContent=tour.name
    const groups=new Map(), labs=[]
    for (const [n,page] of list.entries()) {
      if (page.run?.dial && !page.i) labs.push(`<button data-at="${n}">${html(page.run.dial.link)}</button>`)
      if (page.step!==1 || n===0) continue
      const title=page.scene.group||'阶段回顾'
      if (!groups.has(title)) groups.set(title,[])
      groups.get(title).push(`<button data-at="${n}"${scene===page.scene?' aria-current="step"':''}><small>${page.scene.no}</small>${html(page.chapter.name)}${page.scene.entry?'<span>'+html(plan.topics[page.scene.id])+'</span>':''}</button>`)
    }
    const active=route.isStory() ? null : at ? scene.group||'阶段回顾' : groups.keys().next().value
    $('#chapters').innerHTML='<aside>动手实验'+labs.join('')+'</aside>'+[...groups].map(([title,links])=>
      `<details ${active===title?'open':''}><summary>${html(title)} · ${links.length}</summary><div>${links.join('')}</div></details>`).join('')
    menu.showModal()
    menu.scrollTop=0
  }
  $('#browse').onclick=()=>{ $('#directoryPanel').close(); route.restartFrom(0); route.jump('overview') }
  $('#chapters').onclick=e=>{
    const target=e.target.closest('[data-at]')
    if (target) { $('#directoryPanel').close(); route.resetLabs(); route.goLab(Number(target.dataset.at)) }
  }
  $('#calc').onclick=()=>{
    const {scene,chapter,run}=list[at], panel=$('#arithmetic'), slot=$('#quiz')
    $('#numTitle').textContent=scene.no+'　'+chapter.name
    $('#numHint').textContent=run.question+'　·　以下为教学示例'
    $('#working').textContent=proof
    const questions=quiz[scene.chapter]||[]
    const more=document.createElement('details')
    more.innerHTML=`<summary>本章其余练习 · ${questions.length-1}</summary>`
    slot.replaceChildren()
    questions.forEach((q,i)=>(i?more:slot).append(quizCard(q,i+1)))
    if (questions.length>1) slot.append(more)
    panel.showModal()
    panel.scrollTop=0
  }
  function choose(target) {
    const cell=target.closest('[data-pick]')
    if (!cell || route.isStory()) return
    const {run,i}=list[at], choice=Number(cell.dataset.pick)
    if (run.labels[choice]) route.goLab(at-i+choice)
  }
  sketch.onclick=e=>choose(e.target)
  sketch.onkeydown=e=>{
    if (!e.repeat && ['Enter',' '].includes(e.key) && e.target.closest('[data-pick]')) {
      e.preventDefault()
      choose(e.target)
    }
  }
  route = play({tour,plan,story,steps:list,render:show,walkthrough,space:createSpace(sketch)})
}
