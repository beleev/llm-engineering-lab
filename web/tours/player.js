import { initCanvas, cv, pick, render, resize, clamp, mix, smooth } from './draw.js'

const $ = id => document.getElementById(id)
const pad = v => String(v).padStart(2, '0')

export function start(episode, storyboard, example) {
  initCanvas()
  const { name, color, scenes } = episode
  const host = window.frameElement?.hasAttribute('data-loop') ? window.frameElement : null
  const notify = (type, detail) => host?.dispatchEvent(new CustomEvent(type, { detail }))
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const main = document.querySelector('main')
  const panel = $('panel'), choices = $('choices'), segments = $('segments')
  document.documentElement.style.setProperty('--tone', color)
  scenes.forEach((scene, i) => {
    const button = document.createElement('button')
    button.title = '第 ' + (i+1) + ' 幕　' + scene.title
    button.setAttribute('aria-label', button.title)
    button.onclick = () => jump(i)
    segments.append(button)
  })

  // 一步就是一个可选状态。只有输入事件能选下一步，动画只画两次选择之间的变化。
  let at = -1, view, selected = 0, prior = 0, presenting = null
  let animation = 0, progress = 1, allBlocks = false
  function draw() {
    if (!view) return
    const u = smooth(progress)
    render(allBlocks ? view.drawAll : view.draw, color, { i:selected, from:prior, t:progress, u, v:mix(prior,selected,u) })
  }
  function transition(animate) {
    cancelAnimationFrame(animation)
    progress = animate && !reduced.matches && prior !== selected ? 0 : 1
    draw()
    if (progress === 1) return
    let last
    function tick(stamp) {
      if (reduced.matches) progress = 1
      else if (last && !document.hidden && !panel.open) {
        progress = Math.min(1, progress + Math.min(stamp-last, 80) / (1000*(view.transition || 1.35)))
      }
      last = stamp
      draw()
      if (progress < 1) animation = requestAnimationFrame(tick)
    }
    animation = requestAnimationFrame(tick)
  }
  function controls() {
    choices.replaceChildren()
    if (view.slider) {
      const label = document.createElement('label')
      const range = document.createElement('input')
      Object.assign(range, {type:'range', min:0, max:view.options.length-1, step:1})
      range.setAttribute('aria-label', view.slider)
      range.oninput = () => select(range.valueAsNumber, false)
      label.append(view.slider, range, document.createElement('output'))
      choices.append(label)
    } else {
      view.options.forEach((option,i) => {
        const btn = document.createElement('button')
        btn.textContent = option
        btn.onclick = () => select(i)
        choices.append(btn)
      })
    }
  }
  function updateHint(i) {
    $('hint').textContent = allBlocks ? '刚才跟着走的是 A 组。其他三组也在同时传，彩色格子是算完的结果。' :
      typeof view.hint === 'function' ? view.hint(i) : view.hint
    $('detail').textContent = allBlocks ? '按同一个字母看。A、B、C、D 各自传递。' : view.detail || ''
    $('allBlocks').hidden = !view.drawAll
    $('allBlocks').textContent = allBlocks ? '只看一组' : '看四组'
    $('allBlocks').setAttribute('aria-pressed',allBlocks)
  }
  $('allBlocks').onclick = () => {
    allBlocks = !allBlocks
    updateHint(selected)
    transition(false)
  }
  function remember({id,chapter}, step) {
    if (host) notify('loop-scene', {scene:id, chapter, step})
    else {
      // 离线文件保留 #幕名 的旧入口。从第二步起附加步号。
      try { history.replaceState(null,'','#'+id+(step>1 ? '/'+step : '')) } catch { /* 本机预览器可能禁止改写地址 */ }
    }
  }
  function select(i, animate=true, fresh=false) {
    if (!fresh && i === selected) return
    prior = fresh ? Math.max(0,i-1) : selected
    selected = i
    if (view.slider) {
      const slider = choices.querySelector('input')
      slider.value = i
      slider.setAttribute('aria-valuetext',view.options[i])
      choices.querySelector('output').textContent = view.options[i]
    } else {
      choices.querySelectorAll('button').forEach((b,n) => b.setAttribute('aria-pressed', i === n))
    }
    updateHint(i)
    $('explain').textContent = view.result(i)
    $('step').textContent = '第 '+(i+1)+'/'+view.options.length+' 步'
    $('back').disabled = !at && !i
    $('back').querySelector('span').textContent = at && !i ? '上一幕' : '上一步'
    $('next').querySelector('span').textContent = i+1 < view.options.length ? '下一步' :
      at+1 < scenes.length ? '下一幕' : '回到开头'
    $('again').disabled = prior === i || reduced.matches
    $('next').title = (i+1 < view.options.length ? '下一步 · '+view.options[i+1] :
      scenes[at+1] ? '下一幕 · '+scenes[at+1].title : '回到开头')+'（→ 或空格）'
    transition(animate)
    refreshSpeaker()
    remember(scenes[at], selected+1)
  }
  function jump(n, step=1) {
    if (panel.open) panel.close()
    main.classList.remove('simple')
    at = clamp(n,0,scenes.length-1)
    const s = scenes[at]
    view = storyboard[s.id]
    $('question').textContent = s.title
    $('episode').textContent = at === 0 ? '目录' : name
    if (!view.drawAll) allBlocks = false
    $('number').textContent = '第 '+(at+1)+'/'+scenes.length+' 幕'
    Array.from(segments.children).forEach((bar,j) => {
      bar.toggleAttribute('data-done', j<at)
      bar.setAttribute('aria-current', j===at ? 'step' : 'false')
    })
    controls()
    const i = Number.isSafeInteger(+step) && step>0 && step<=view.options.length ? step-1 : 0
    select(i, false, true)
  }
  function back() {
    if (selected) select(selected-1)
    else if (at) jump(at-1,storyboard[scenes[at-1].id].options.length)
  }
  function next() {
    if (selected+1 < view.options.length) select(selected+1)
    else if (at+1 < scenes.length) jump(at+1)
    else jump(0)
  }
  function replay() {
    if (prior !== selected) transition(true)
  }
  function openPanel(notes) {
    $('body').replaceChildren()
    panel.querySelector('h2').textContent = notes ? scenes[at].title : name + '　共 '+scenes.length+' 幕'
    if (notes) {
      for (const text of ['这一步　'+view.result(selected), view.math?.(selected), view.note].filter(Boolean)) {
        const p=document.createElement('p')
        p.textContent=text
        $('body').append(p)
      }
    } else {
      scenes.forEach((s,j) => {
        const b=document.createElement('button'), k=document.createElement('b')
        k.textContent=pad(j+1)
        b.append(k,s.title)
        b.setAttribute('aria-current',j===at)
        b.onclick=()=>jump(j)
        $('body').append(b)
      })
    }
    panel.showModal()
  }
  function refreshSpeaker() {
    if (!presenting || presenting.closed) return
    const doc=presenting.document
    doc.querySelector('h1').textContent=pad(at+1)+'　'+scenes[at].title+' · 第 '+(selected+1)+' 步'
    doc.querySelector('article').textContent=[view.math?.(selected),view.note].filter(Boolean).join(' ')
    doc.querySelector('p').textContent=view.result(selected)
    doc.querySelector('aside').textContent=selected+1<view.options.length ? '下一步　'+view.options[selected+1] :
      scenes[at+1] ? '下一幕　'+scenes[at+1].title : '全场结束'
  }
  function speaker() {
    if (panel.open) panel.close()
    if (presenting && !presenting.closed) return presenting.focus()
    presenting=window.open('', '_blank', 'popup,width=750,height=700')
    if (!presenting) return openPanel(true)
    const doc=presenting.document
    doc.title=name+' · 讲者台'
    doc.documentElement.lang='zh-CN'
    doc.body.innerHTML='<style>body{background:#11264b;color:#fff;font:21px/1.8 system-ui;padding:5%}h1{font-size:32px}p{color:#ffc672}aside{color:#90e5e2}button{margin:28px 8px 10px 0;font:inherit;padding:2px 12px;border-radius:18px;border:0;cursor:pointer}</style><h1></h1><article></article><p></p><aside></aside>'
    for (const [label,run] of [['上一步',back],['再看这步',replay],['下一步',next],['下一幕',()=>jump(at+1)]]) {
      const b=doc.createElement('button')
      b.textContent=label
      b.onclick=run
      doc.body.append(b)
    }
    presenting.onkeydown=e=>e.key==='Escape' ? presenting.close() : keys(e)
    refreshSpeaker()
  }
  function cycle() { select((selected+1)%view.options.length) }
  function fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen()
    else document.documentElement.requestFullscreen?.().catch(()=>{})
  }
  function keys(e) {
    if (e.altKey || e.ctrlKey || e.metaKey || panel.open) return
    if (e.target.closest?.('button') && [' ','Enter'].includes(e.key)) {
      if (e.repeat) e.preventDefault()
      return
    }
    if (main.classList.contains('simple')) {
      const key = e.key.toLowerCase()
      if (!['arrowleft','arrowright',' ','enter','x','f','escape'].includes(key)) return
      e.preventDefault()
      if (e.repeat) return
      if (key==='escape') notify('loop-exit')
      else if (key==='f') fullscreen()
      else if (key==='arrowleft') compare(0)
      else if (key==='arrowright') compare(1)
      else compare(1-variant)
      return
    }
    if (!view) return
    if (e.target.type==='range' && !['Escape',' ','m','n','r','s','x','f'].includes(e.key.toLowerCase())) return
    const actions = {
      arrowleft:back, arrowright:next, pagedown:()=>jump(at+1), pageup:()=>jump(at-1),
      ' ':next, enter:next, m:()=>openPanel(false), n:()=>openPanel(true),
      x:cycle, r:replay, s:speaker, f:fullscreen, escape:()=>notify('loop-exit'),
      home:()=>jump(0), end:()=>jump(scenes.length-1),
    }
    const action=Object.hasOwn(actions,e.key.toLowerCase()) && actions[e.key.toLowerCase()]
    if (typeof action==='function') { e.preventDefault(); if (!e.repeat) action() }
  }
  panel.addEventListener('close',()=>cv.focus({preventScroll:true}))
  $('back').onclick=back
  $('next').onclick=next
  $('again').onclick=replay
  $('menu').onclick=()=>openPanel(false)
  $('notes').onclick=()=>openPanel(true)
  $('speaker').onclick=speaker
  $('fullscreen').onclick=fullscreen
  const world = $('world')
  function zoom(on) {
    world.classList.toggle('zoomed',on)
    $('zoom').textContent = on ? '左右滑动查看 · 还原' : '放大画面'
    $('zoom').setAttribute('aria-pressed',on)
    resize()
    world.scrollLeft = (world.scrollWidth-world.clientWidth)/2
    draw()
  }
  $('zoom').onclick = () => zoom(!world.classList.contains('zoomed'))
  matchMedia('(max-width:720px) and (orientation:portrait)').addEventListener('change',()=>zoom(false))
  let x0
  cv.onpointerdown=e=>{x0=e.clientX; cv.setPointerCapture(e.pointerId)}
  cv.onpointermove=e=>{cv.style.cursor=pick(e)!==undefined?'pointer':'default'}
  cv.onpointerup=e=>{
    const dx=e.clientX-x0, index=pick(e)
    if (world.classList.contains('zoomed') && Math.abs(dx)>8) return
    if (Math.abs(dx)>45) dx<0 ? next() : back()
    else if (index!==undefined) select(index)
  }
  window.addEventListener('keydown',keys)
  window.addEventListener('pagehide',()=>presenting?.close())
  new ResizeObserver(()=>{
    if (!main.classList.contains('simple')) { resize(); draw() }
  }).observe(world)

  // 首页用同一幅图对照两个结果。旧幕号和章节链接直接进入分步版。
  let variant = 0
  $('art').innerHTML = example.art
  function compare(i) {
    cancelAnimationFrame(animation)
    if (panel.open) panel.close()
    if (presenting && !presenting.closed) presenting.close()
    variant = i
    main.classList.add('simple')
    main.classList.toggle('changed', i===1)
    $('question').textContent = example.questions?.[i] || episode.question
    $('explain').textContent = example.results[i]
    $('change').textContent = example.actions[i]
    $('dive').querySelector('span').textContent = at<0 ? '分步看原理' : '回到分步讲解'
    remember({id:'simple'}, i+1)
  }
  $('change').onclick = () => compare(1-variant)
  $('overview').onclick = () => {
    compare(variant)
    $('change').focus({preventScroll:true})
  }
  $('dive').onclick = () => {
    if (at<0) jump(0)
    else jump(at,selected+1)
    document.body.tabIndex = -1
    document.body.focus({preventScroll:true})
  }
  function show(id, step) {
    const n = scenes.findIndex(s=>s.id===id)
    if (n<0) compare(+step===2 ? 1 : 0)
    else jump(n,step)
  }
  if (host) {
    host.addEventListener('loop-view',({detail})=>{
      show(detail.scene,detail.step)
      document.body.tabIndex = -1
      document.body.focus({preventScroll:true})
    })
    notify('loop-ready')
  } else {
    const openHash = () => show(...location.hash.slice(1).split('/'))
    window.addEventListener('hashchange',openHash)
    openHash()
  }
}
