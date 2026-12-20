import { initCanvas, cv, pick, render, resize, clamp, mix, smooth } from './draw.js'

const $ = id => document.getElementById(id)
const pad = v => String(v).padStart(2, '0')
const time = s => pad(Math.floor(s/60)) + ':' + pad(Math.floor(s%60))

export function start(episode, storyboard) {
  initCanvas()
  const { name, color, scenes, duration, seconds } = episode
  const host = window.frameElement?.hasAttribute('data-loop') ? window.frameElement : null
  const notify = (type, detail) => host?.dispatchEvent(new CustomEvent(type, { detail }))
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches
  const panel = $('panel'), choices = $('choices'), timeline = $('timeline')
  const starts = [0]
  document.documentElement.style.setProperty('--tone', color)
  $('episode').textContent = name
  timeline.max = seconds
  for (const s of scenes) {
    const segment = document.createElement('span')
    segment.style.flex = s.seconds
    $('segments').append(segment)
    starts.push(starts.at(-1) + s.seconds)
  }

  // 时间轴决定每幕内的自动操作。手动选择会暂停并停到对应动作，拖动时可确定性重建。
  let at = -1, elapsed = 0, playing = false, view, track, selected = -1, prior = 0
  let now = 0, changed = -1, cut = -1, prev = null, presenting = null, dirty = true
  let scrub = false, resume = false, last = 0
  function frame() {
    const u = reduced ? 1 : smooth((now - changed) / (view.transition || .65))
    return { i:selected, from:prior, t:reduced ? 0 : now, u, v:mix(prior,selected,u) }
  }
  function draw() {
    render(view, color, frame(), prev, reduced ? 1 : clamp((now-cut)/.8))
    dirty = false
  }
  function transport() {
    $('playing').querySelector('use').setAttribute('href', playing ? '#pause' : '#play')
    $('playing').querySelector('span').textContent = playing ? '暂停' : elapsed >= seconds ? '从头播放' : '播放'
    $('back').disabled = !at
    $('next').disabled = at === scenes.length-1
    $('number').textContent = pad(at+1) + ' / ' + pad(scenes.length)
  }
  function position() {
    timeline.value = elapsed
    $('clock').textContent = time(elapsed) + ' / ' + duration
    const bar = $('segments').children[at]
    bar.style.setProperty('--p', 100*(elapsed-starts[at])/scenes[at].seconds+'%')
  }
  function choice(i, immediate=false) {
    if (i === selected && !immediate) return
    prior = selected < 0 || immediate || reduced ? i : selected
    selected = i
    changed = immediate || reduced ? -10 : now
    if (view.slider) {
      const slider = choices.querySelector('input')
      slider.value = i
      slider.setAttribute('aria-valuetext',view.options[i])
      choices.querySelector('output').textContent = view.options[i]
    } else {
      choices.querySelectorAll('button').forEach((b,n) => b.setAttribute('aria-pressed', i === n))
    }
    $('explain').textContent = view.result(i)
    dirty = true
    refreshSpeaker()
  }
  function manual(i) {
    playing = false
    const stop = track.indexOf(i)
    if (stop >= 0) elapsed = starts[at]+scenes[at].seconds*(stop+.1)/track.length
    choice(i)
    transport()
    position()
  }
  function controls() {
    choices.replaceChildren()
    if (view.slider) {
      const label = document.createElement('label')
      const range = document.createElement('input')
      Object.assign(range, {type:'range', min:0, max:view.options.length-1, step:1})
      range.setAttribute('aria-label', view.slider)
      range.oninput = () => manual(range.valueAsNumber)
      label.append(view.slider, range, document.createElement('output'))
      choices.append(label)
    } else {
      view.options.forEach((option,i) => {
        const btn = document.createElement('button')
        btn.textContent = option
        btn.onclick = () => manual(i)
        choices.append(btn)
      })
    }
  }
  function locate(n, offset=0, animate=false) {
    n = clamp(n,0,scenes.length-1)
    const s = scenes[n]
    elapsed = starts[n]+offset
    if (at !== n) {
      prev = animate && at>=0 ? {view, data:frame()} : null
      cut = prev && !reduced ? now : -10
      at = n
      view = storyboard[s.id]
      track = view.track || view.options.map((_,i)=>i)
      selected = -1
      document.querySelector('h1').textContent = s.title
      $('hint').textContent = view.hint
      $('detail').textContent = view.detail || view.note.split('。')[0]+'。'
      controls()
      Array.from($('segments').children).forEach((bar,j) => bar.style.setProperty('--p', j<n?'100%':'0%'))
      if (host) notify('loop-scene',{scene:s.id, chapter:s.chapter})
      else {
        // 有些本地文件预览器禁止改写地址，仍需保证放映可用。
        try { history.replaceState(null,'','#'+s.id) } catch { /* 继续离线播放 */ }
      }
    } else if (!animate) {
      prev = null
      cut = -10
    }
    const i = track[Math.min(track.length-1,Math.floor(offset/s.seconds*track.length))]
    choice(i,true)
    transport()
    position()
    draw()
  }
  function jump(n, auto=false, animate=false) {
    if (panel.open) panel.close()
    playing = auto
    locate(n,0,animate)
  }
  function seek(s) {
    const n = starts.findIndex(end => end > s)
    const idx = n < 0 ? scenes.length-1 : n-1
    locate(idx,s-starts[idx])
  }
  function toggle() {
    if (!playing && elapsed >= seconds) return jump(0,true)
    playing = !playing
    transport()
  }
  function tick(stamp) {
    requestAnimationFrame(tick)
    const dt = last ? Math.min((stamp-last)/1000,.15) : 0
    last = stamp
    if (panel.open || document.hidden || scrub || at<0) return
    if (!playing && !dirty && now-changed>=(view.transition || .65) && now-cut>=.8) return
    now += dt
    if (playing) {
      elapsed = Math.min(elapsed+dt,seconds)
      if (elapsed >= seconds) {
        playing = false
        transport()
      } else if (elapsed >= starts[at+1]) {
        locate(at+1, elapsed-starts[at+1],true)
      }
      const progress = (elapsed-starts[at])/scenes[at].seconds
      choice(track[Math.min(track.length-1,Math.floor(progress*track.length))])
      position()
    }
    if (dirty || !reduced) draw()
  }
  function openPanel(notes) {
    playing = false
    transport()
    $('body').replaceChildren()
    panel.querySelector('h2').textContent = notes ? scenes[at].title : name + '　' + duration
    if (notes) {
      for (const text of [view.note, '动手试试　'+view.hint, view.result(selected)]) {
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
    doc.querySelector('h1').textContent=pad(at+1)+'　'+scenes[at].title
    doc.querySelector('article').textContent=view.note
    doc.querySelector('p').textContent=view.result(selected)
    doc.querySelector('aside').textContent=scenes[at+1] ? '下一幕　'+scenes[at+1].title : '全场结束'
  }
  function speaker() {
    if (panel.open) panel.close()
    playing=false
    transport()
    if (presenting && !presenting.closed) return presenting.focus()
    presenting=window.open('', '_blank', 'popup,width=750,height=700')
    if (!presenting) return openPanel(true)
    const doc=presenting.document
    doc.title=name+' · 讲者台'
    doc.documentElement.lang='zh-CN'
    doc.body.innerHTML='<style>body{background:#11264b;color:#fff;font:21px/1.8 system-ui;padding:5%}h1{font-size:32px}p{color:#ffc672}aside{color:#90e5e2}button{margin:28px 8px 10px 0;font:inherit;padding:2px 12px;border-radius:18px;border:0;cursor:pointer}</style><h1></h1><article></article><p></p><aside></aside>'
    for (const [label,run] of [['上一幕',()=>jump(at-1)],['切换条件',cycle],['重播',()=>jump(at,true)],['下一幕',()=>jump(at+1)]]) {
      const b=doc.createElement('button')
      b.textContent=label
      b.onclick=run
      doc.body.append(b)
    }
    presenting.onkeydown=e=>e.key==='Escape' ? presenting.close() : keys(e)
    refreshSpeaker()
  }
  function cycle() { manual((selected+1)%view.options.length) }
  function fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen()
    else document.documentElement.requestFullscreen?.().catch(()=>{})
  }
  function keys(e) {
    if (e.altKey || e.ctrlKey || e.metaKey || panel.open) return
    if (e.target.closest?.('button') && [' ','Enter'].includes(e.key)) return
    if (e.target.type==='range' && !['Escape',' ','m','n','r','s','x','f'].includes(e.key.toLowerCase())) return
    const actions = {
      arrowleft:()=>jump(at-1), arrowright:()=>jump(at+1), pagedown:()=>jump(at+1), pageup:()=>jump(at-1),
      ' ':toggle, enter:()=>jump(at+1), m:()=>openPanel(false), n:()=>openPanel(true),
      x:cycle, r:()=>jump(at,true), s:speaker, f:fullscreen, escape:()=>notify('loop-exit'),
      home:()=>jump(0), end:()=>jump(scenes.length-1),
    }
    const action=Object.hasOwn(actions,e.key.toLowerCase()) && actions[e.key.toLowerCase()]
    if (typeof action==='function') { e.preventDefault(); if (!e.repeat) action() }
  }
  panel.addEventListener('close',()=>cv.focus({preventScroll:true}))
  $('back').onclick=()=>jump(at-1)
  $('next').onclick=()=>jump(at+1)
  $('again').onclick=()=>jump(at,true)
  $('playing').onclick=toggle
  $('menu').onclick=()=>openPanel(false)
  $('notes').onclick=()=>openPanel(true)
  $('speaker').onclick=speaker
  $('fullscreen').onclick=fullscreen
  timeline.onpointerdown=()=>{scrub=true; resume=playing}
  timeline.oninput=()=>{playing=false; seek(timeline.valueAsNumber)}
  function release() {
    if (!scrub) return
    scrub=false
    playing=resume && elapsed<seconds
    transport()
  }
  window.addEventListener('pointerup',release)
  window.addEventListener('pointercancel',release)
  const world = $('world')
  function zoom(on) {
    world.classList.toggle('zoomed',on)
    $('zoom').textContent = on ? '左右滑动查看 · 还原' : '放大画面'
    $('zoom').setAttribute('aria-pressed',on)
    resize()
    world.scrollLeft = (world.scrollWidth-world.clientWidth)/2
    dirty = true
  }
  $('zoom').onclick = () => zoom(!world.classList.contains('zoomed'))
  matchMedia('(max-width:720px) and (orientation:portrait)').addEventListener('change',()=>zoom(false))
  let x0
  cv.onpointerdown=e=>{x0=e.clientX; cv.setPointerCapture(e.pointerId)}
  cv.onpointermove=e=>{cv.style.cursor=pick(e)!==undefined?'pointer':'default'}
  cv.onpointerup=e=>{
    const dx=e.clientX-x0, index=pick(e)
    if (world.classList.contains('zoomed') && Math.abs(dx)>8) return
    if (Math.abs(dx)>45) jump(at+(dx<0?1:-1))
    else if (index!==undefined) manual(index)
    else toggle()
  }
  window.addEventListener('keydown',keys)
  window.addEventListener('pagehide',()=>presenting?.close())
  new ResizeObserver(()=>{resize();if(at>=0)draw()}).observe($('world'))
  resize()
  function find(id) { return Math.max(0,scenes.findIndex(s=>s.id===id)) }
  if (host) {
    host.addEventListener('loop-view',({detail})=>{
      jump(find(detail.scene),detail.play && !reduced)
      // 将按键交给放映页。画布的焦点边框只在用户主动 Tab 进入时出现。
      document.body.tabIndex = -1
      document.body.focus({preventScroll:true})
    })
    notify('loop-ready')
  } else {
    const hash = location.hash.slice(1)
    jump(find(hash), !hash && !reduced && !new URLSearchParams(location.search).has('manual'))
    window.onhashchange=()=>jump(find(location.hash.slice(1)))
  }
  requestAnimationFrame(tick)
}
