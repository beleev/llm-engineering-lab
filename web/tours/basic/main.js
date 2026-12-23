import { startMatrix, tensorTable } from './tensors.js'
import { diagram, location as positionInfo } from './map.js'
import { overview, data } from './data.js'
import { forwardSteps } from './forward.js'
import { backward } from './backward.js'
import { optim, generate } from './optim.js'

import { guide } from './guide.js'
import { createBook } from './storybook.js'

export const lessons = { overview, data, forward: forwardSteps, backward, optim }

const $ = selector=>document.querySelector(selector)

// 原有的变量对照和源码在独立对话框内，试错不改变主线的输入和计算结果。
function setupLab(tour,sources,session,jump) {
  const lab=$('#lab')
  const scenes = tour.scenes
  const dialog = $('#source')
  const structure = $('#structure')
  const tensors = $('#tensors')
  const initial = () => ({i:3, d:0})
  let scene, step, page, state
  const choices = session?.choices ?? new Map()
  const key = (s,n) => s.id + '/' + n

  $('nav').innerHTML = scenes.map(({no,title,id})=>
    `<button data-scene="${id}"><small>${no}</small><span>${title}</span></button>`
  ).join('')

  function update() {
    const active=page.pages?.[state.detail??0] ?? page
    $('#lab-title').textContent=active.title
    $('#hint').textContent=active.hint
    const [figure,result] = page.render(state)
    const [,where,shape]=positionInfo(scene.id,step,state)
    $('#stage').textContent=where+'　'+shape
    $('#viewTable').hidden=scene.id!=='forward'
    $('#map').innerHTML=diagram(scene.id,step,state)
    document.body.dataset.section=scene.id
    document.body.dataset.lesson=active.source
    $('#figure').innerHTML = figure
    $('#result').innerHTML = result
  }

  function show(id,requested) {
    scene = scenes.find(s=>s.id===id) || scenes[0]
    const pages = lessons[scene.id]
    step = Number.isInteger(requested) && requested>0 && requested<=pages.length ? requested : 1
    page = pages[step-1]
    if (page.source==='check' && scene.id==='backward' && !choices.has(key(scene,step))) {
      const previous=choices.get(key(scene,step-1))
      if (previous) choices.set(key(scene,step),{...initial(),missing:previous.missing,d:previous.d})
    }
    state = choices.get(key(scene,step)) || initial()
    choices.set(key(scene,step),state)
    for (const tab of $('nav').children) {
      if (tab.dataset.scene===scene.id) tab.setAttribute('aria-current','step')
      else tab.removeAttribute('aria-current')
    }
    $('#steps').innerHTML = pages.length===1 ? '' : `<span>${step} / ${pages.length}</span>`+
      pages.map((p,j)=>`<button title="${p.title}" aria-label="第 ${j+1} 步，${p.title}" data-step="${j+1}"
        class="${j+1<=step?'past':''}" ${j+1===step?'aria-current="step"':''}></button>`).join('')
    update()
    if (dialog.open) dialog.close()
    if (structure.open) structure.close()
    if (tensors.open) tensors.close()
    $('#jump').hidden=!guide[scene.id].some(p=>p.lab===step)
    lab.scrollTop=0
  }

  function reset() {
    state = initial()
    choices.set(key(scene,step),state)
    update()
  }
  $('nav').onclick = event => {
    const tab = event.target.closest('[data-scene]')
    if (tab) show(tab.dataset.scene,1)
  }
  $('#steps').onclick = event => {
    const jump = event.target.closest('[data-step]')
    if (jump) show(scene.id,Number(jump.dataset.step))
  }
  function showTable(index) {
    const row=page.source==='mask'?2:page.source==='stack'?3:state.i
    $('#tensors section').innerHTML=tensorTable(index,row)
  }
  $('#viewTable').onclick = () => {
    showTable(page.source==='qkv'?2+(state.kind??0):startMatrix[step-1])
    tensors.showModal()
    tensors.scrollTop=0
  }
  tensors.onclick = event => {
    const option=event.target.closest('[data-matrix]')
    if (!option) return
    showTable(Number(option.dataset.matrix))
    $('#tensors [aria-pressed=true]').focus({preventScroll:true})
  }
  $('#showMap').onclick = () => {
    $('#structure aside').innerHTML=$('#map').innerHTML
    structure.showModal()
  }
  function navigateMap(event) {
    const target=event.target.closest('[data-node]')
    if (!target) return
    const {dest,at,detail}=target.dataset
    const id=key({id:dest},at)
    const carry=['forward','backward'].includes(dest)?{i:state.i,d:state.d}:{}
    choices.set(id,{...initial(),...choices.get(id),...carry,detail:Number(detail)})
    show(dest,Number(at))
    $('#resume').focus({preventScroll:true})
  }
  $('#map').onclick = navigateMap
  $('#structure aside').onclick = navigateMap

  $('#again').onclick = reset
  $('#more').onclick = () => {
    const active=page.pages?.[state.detail??0] ?? page
    const excerpt=sources[active.source]
    $('#detail').textContent=active.title
    $('#explain').textContent=active.note
    $('#path').textContent=excerpt.path
    $('code').textContent=excerpt.code
    dialog.showModal()
    dialog.scrollTop=0
  }
  $('#figure').onclick = event => {
    const control = event.target.closest('[data-key]')
    if (!control) return
    const {key,value} = control.dataset
    const number = Number(value)
    if (key==='cell') {
      state.i=Math.floor(number/4)
      state.j=number%4
    } else if (key==='generate') state.word=generate(state,Math.random())
    else if (key==='restart') state.word='h'
    else {
      state[key]=number
      if (key==='i') delete state.letter
    }
    update()
    const same = $(`[data-key="${key}"][data-value="${value}"]`)
    const focus = same || $('#figure .action')
    focus?.focus({preventScroll:true})
  }

  $('#resume').onclick=()=>lab.close()
  $('#jump').onclick=()=>{
    const target=guide[scene.id].find(p=>p.lab===step)
    if (target) {
      lab.close()
      jump(scene.id,target.id)
    }
  }
  return (id,n,options)=>{
    if(options){
      const entry=key({id},n)
      choices.set(entry,{...initial(),...choices.get(entry),...options})
    }
    show(id,n)
    lab.showModal()
    lab.scrollTop=0
  }
}

export function start(tour,sources) {
  const frame = window.frameElement
  const hosted = frame?.hasAttribute('data-loop')
  const standalone = !hosted && !frame?.hasAttribute('data-inline')
  const notify = (name,detail) => frame?.dispatchEvent(new CustomEvent(name,{detail}))
  const session=frame?.lab
  const sequence=tour.scenes.flatMap(scene=>guide[scene.id].map((page,index)=>({
    scene,page,number:index+1,count:guide[scene.id].length,
  })))
  const lab=setupLab(tour,sources,session,show)
  let at=0

  const showPage=createBook(sequence,present,lab,session)
  function present(index) {
    at=index
    const {scene,page}=sequence[index]
    showPage(index)
    const target={scene:scene.id,step:page.id}
    if (hosted && session) session.resume=target
    notify('loop-scene',{...target,chapter:scene.chapter})
    if (standalone) history.replaceState(null,'',`#${scene.id}/${page.id}`)
  }
  function show(id,n) {
    const start=sequence.findIndex(s=>s.scene.id===id)
    const found=sequence.findIndex(s=>s.scene.id===id && s.page.id===n)
    // 旧链接 data/4 直达原分词实验，退出回到主线的分词对照。
    if (id==='data' && n===4) {
      present(start+guide.data.findIndex(p=>p.lab===4))
      lab('data',4)
    } else present(found>=0?found:Math.max(start,0))
  }
  function move(delta) {
    if (at+delta<0) return
    present((at+delta)%sequence.length)
  }
  $('#prev').onclick=()=>move(-1)
  $('#next').onclick=()=>move(1)
  document.addEventListener('keydown',event=>{
    if (event.ctrlKey || event.metaKey || event.altKey || event.repeat || event.target.matches('input')) return
    if ($('dialog[open]')) {
      if (event.key.toLowerCase()==='r' && $('#lab').matches(':modal') && !$('dialog[open]:not(#lab)')) $('#again').click()
      return
    }
    if (event.key==='Escape' && hosted) notify('loop-exit')
    else if (event.key==='ArrowLeft') move(-1)
    else if (event.key==='ArrowRight' || (event.key===' ' && !event.target.closest('button,[data-cell]'))) move(1)
    else return
    event.preventDefault()
  })
  if (hosted) {
    frame.addEventListener('loop-view',({detail})=>show(detail.scene,detail.step))
    notify('loop-ready')
    document.body.focus({preventScroll:true})
  } else if (standalone) {
    const fromHash=()=>{
      const [id,n]=location.hash.slice(1).split('/')
      show(id,Number(n))
    }
    window.addEventListener('hashchange',fromHash)
    fromHash()
  } else {
    show(session?.resume?.scene ?? tour.start,session?.resume?.step ?? 1)
    if (session) delete session.resume
  }
}
