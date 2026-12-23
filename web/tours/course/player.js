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

export function start(tour,book,quiz) {
  const frame=window.frameElement, hosted=frame?.hasAttribute('data-loop'), session=frame?.lab
  const offline=!hosted && !frame?.hasAttribute('data-inline')
  const notify=(key,detail)=>frame?.dispatchEvent(new CustomEvent(key,{detail}))
  const list=pages(tour,book), track=$('.track'), sketch=$('#sketch')
  const dial=document.createElement('input')
  dial.type='range'
  const choices=session?.choices ?? new Map()
  if (session) session.choices=choices
  const output=document.createElement('output')
  let at=0, proof='', currentRun
  dial.oninput=()=>{
    const {run,i}=list[at]
    if (!run.dial) return show(at-i+Number(dial.value))
    choices.set(at-i,Number(dial.value))
    show(at)
  }
  function show(index) {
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
    const value=knob ? choices.get(at-i) ?? knob.value : i
    const [picture,result,working]=night?chapter.draw():run.draw(i,knob?value:undefined)
    $('#question').textContent=(run||chapter).question
    $('#why').textContent=night?chapter.lead:Array.isArray(run.lead)?run.lead[i]:run.lead
    sketch.innerHTML=picture
    sketch.setAttribute('aria-label',$('#question').textContent+'　'+result)
    $('#takeaway').textContent=result
    $('#calc').hidden=night
    proof=[working,run?.proof].filter(Boolean).join('\n\n')
    if (run!==currentRun) {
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
    const target={ scene:scene.id,step }
    if (hosted && session) session.resume=target
    notify('loop-scene',{...target,chapter:scene.chapter})
    if (offline) history.replaceState(null,'',`#${scene.id}/${step}`)
  }
  function jump(id,n=1) {
    const first=list.findIndex(p=>p.scene.id===id)
    const index=list.findIndex(p=>p.scene.id===id && p.step===n)
    show(index<0?Math.max(0,first):index)
  }
  $('#pathline').innerHTML=book.path.split('|').map(html).join('<i>→</i>')
  $('#directory').onclick=()=>{
    const menu=$('#directoryPanel'), {scene}=list[at]
    $('#outlineTitle').textContent=tour.name
    const groups=new Map(), labs=[]
    for (const [n,page] of list.entries()) {
      if (page.run?.dial && !page.i) labs.push(`<button data-at="${n}">${html(page.run.dial.link)}</button>`)
      if (page.step!==1 || n===0) continue
      const title=page.scene.group||'阶段回顾'
      if (!groups.has(title)) groups.set(title,[])
      groups.get(title).push(`<button data-at="${n}"${scene===page.scene?' aria-current="step"':''}><small>${page.scene.no}</small>${html(page.chapter.name)}</button>`)
    }
    const active=at ? scene.group||'阶段回顾' : groups.keys().next().value
    $('#chapters').innerHTML='<aside>动手实验'+labs.join('')+'</aside>'+[...groups].map(([title,links])=>
      `<details ${active===title?'open':''}><summary>${html(title)} · ${links.length}</summary><div>${links.join('')}</div></details>`).join('')
    menu.showModal()
    menu.scrollTop=0
  }
  $('#browse').onclick=()=>{ $('#directoryPanel').close(); show(0) }
  $('#chapters').onclick=e=>{
    const target=e.target.closest('[data-at]')
    if (target) { $('#directoryPanel').close(); show(Number(target.dataset.at)) }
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
  $('#prev').onclick=()=>show(at-1)
  $('#next').onclick=()=>show(at+1)
  function choose(target) {
    const cell=target.closest('[data-pick]')
    if (!cell) return
    const {run,i}=list[at], choice=Number(cell.dataset.pick)
    if (run.labels[choice]) show(at-i+choice)
  }
  sketch.onclick=e=>choose(e.target)
  document.addEventListener('keydown',e=>{
    if (e.ctrlKey||e.metaKey||e.altKey||e.repeat||$('dialog[open]')) return
    if (e.key==='Escape' && hosted) notify('loop-exit')
    else if (e.target.matches('input')) return
    else if (['Enter',' '].includes(e.key) && e.target.closest('[data-pick]')) choose(e.target)
    else if (e.key==='ArrowLeft') show(at-1)
    else if (e.key==='ArrowRight'||(e.key===' '&&!e.target.closest('button'))) show(at+1)
    else return
    e.preventDefault()
  })
  if (hosted) {
    frame.addEventListener('loop-view',({detail})=>jump(detail.scene,detail.step))
    notify('loop-ready')
    document.body.focus({preventScroll:true})
  } else if (offline) {
    const fromHash=()=>{
      const [id,n]=location.hash.slice(1).split('/')
      jump(id,Number(n))
    }
    window.addEventListener('hashchange',fromHash)
    fromHash()
  } else {
    if (!session?.resume) choices.clear()
    jump(session?.resume?.scene||tour.start,session?.resume?.step)
    if (session) delete session.resume
  }
}
