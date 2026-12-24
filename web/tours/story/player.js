import { paints, accents } from './art.js'
import { sequence } from './frames.js'

const $ = selector => document.querySelector(selector)
const make = (tag, text) => {
  const el = document.createElement(tag)
  el.textContent = text
  return el
}
function link(text, fn) {
  const button = make('button', text)
  button.onclick = fn
  return button
}

// 相邻镜头按物体标识衔接。只移动前后都出现的物体，正文滚动定位时直接显示终态。
function illustrate(svg, picture, motion) {
  const animate = motion && !matchMedia('(prefers-reduced-motion: reduce)').matches
  const positions = new Map()
  const oldAngle=svg.querySelector('[data-needle]')?.dataset.needle
  if (animate) {
    for (const node of svg.querySelectorAll('[data-prop]')) {
      positions.set(node.dataset.prop,node.getBBox())
    }
  }
  svg.innerHTML = paints + picture
  if (!animate) return
  const timing = { duration:540, easing:'cubic-bezier(.2,.65,.22,1)' }
  for (const node of svg.querySelectorAll('[data-prop]')) {
    const from=positions.get(node.dataset.prop)
    if (!from) {
      node.animate([{opacity:.1},{opacity:1}],timing)
      continue
    }
    const to=node.getBBox()
    if (!to.width || !to.height) continue
    const stretch=node.hasAttribute('data-stretch')
    const ratio=Math.min(from.width/to.width,from.height/to.height)
    const sx=stretch?from.width/to.width:ratio, sy=stretch?from.height/to.height:ratio
    const dx=from.x+from.width/2-sx*(to.x+to.width/2)
    const dy=from.y+from.height/2-sy*(to.y+to.height/2)
    if (Math.abs(dx)+Math.abs(dy)>.5 || Math.abs(sx-1)+Math.abs(sy-1)>.01) {
      node.animate([{transform:'translate('+dx+'px,'+dy+'px) scale('+sx+','+sy+')'},{transform:'none'}],timing)
    }
  }
  const needle=svg.querySelector('[data-needle]')
  if (needle && oldAngle!=null) {
    needle.animate([{transform:'rotate('+oldAngle+'deg)'},{transform:needle.style.transform}],timing)
  }
  if (!CSS.supports('offset-path','path("M0 0L1 1")')) return
  for (const node of svg.querySelectorAll('[data-travel]')) {
    node.style.offsetPath='path("'+node.dataset.travel+'")'
    node.animate({offsetDistance:['0%','100%'],opacity:[0,1,1,1,0]}, {duration:850,delay:160})
  }
}

// 总览和技术实验共用画布与地址栏。只有主动打开实验才切换路线。
export function play({tour, plan, story, steps, render, openDataLab, space, walkthrough}) {
  const frame = window.frameElement
  const hosted = frame?.hasAttribute('data-loop')
  const inline = frame?.hasAttribute('data-inline')
  if (inline) document.body.dataset.inline = ''
  const lesson = hosted || inline
  if (lesson) document.body.dataset.lesson = ''
  const fromChapter = frame?.hasAttribute('data-chapter')
  const following = (hosted || inline) && plan.next
  const notify = (type, detail) => frame?.dispatchEvent(new CustomEvent(type, {detail}))
  const session = frame?.lab ?? {}
  const state = session.story ??= {choices:{}, at:0}
  const guide = $('#guide'), sketch = $('#sketch'), menu = $('#directoryPanel')
  const techMenu = $('#directory').onclick, explain = $('#calc').onclick
  const contents = document.createElement('section')
  contents.id = 'routes'
  $('#browse').before(contents)
  const back = link('', () => goStory(state.at))
  back.id = 'resumeStory'
  $('#chapter').after(back)
  const panel = document.createElement('dialog')
  panel.id = 'insight'
  panel.setAttribute('aria-labelledby','insightTitle')
  panel.innerHTML = '<div class="panel-top"><h2 id="insightTitle"></h2><form method="dialog"><button>收起 ×</button></form></div><p></p><section></section>'
  const table = document.createElement('table')
  panel.querySelector('p').after(table)
  document.body.append(panel)
  let frames = sequence(plan, story, state.choices)
  let at = -1
  const isStory = () => at < 0
  // 章节链接、回看和正文仍按原来的主步骤定位。图内光标保存在本次阅读会话里。
  const previews=state.previews??={}
  let walk,preview
  const current = () => preview??frames[state.at]
  function select(key,value,scrubbing=false) {
    delete previews[key]
    state.choices[key]=value
    frames=sequence(plan,story,state.choices)
    goStory(state.at,scrubbing)
  }
  const labIndex = (id, step) => steps.findIndex(s => s.scene.id===id && s.step===step)

  // 手机初次进入阶段时，嵌入框常有一半在屏幕外。打开目录前先让下沿可见。
  function reveal() {
    if (!inline) return
    const {top,bottom} = frame.getBoundingClientRect()
    if (top<0 || bottom>window.parent.innerHeight) frame.scrollIntoView({block:'center',behavior:'instant'})
  }

  // 页面阅读顺序取自当前分支。只传定位信息，不把图和实验状态复制到正文。
  const chapterOf = f => tour.scenes.find(s => s.id === f.labs[0]).chapter
  let reading = false, pages, previousFrames, previousScene
  function announce(scene, step, chapter) {
    if (hosted && frame.lab) session.resume = {scene,step}
    if (frame && (previousScene !== scene || previousFrames !== frames)) {
      previousScene = scene
      previousFrames = frames
      pages = isStory()
        ? frames.map((f,i) => ({ chapter:chapterOf(f), act:f.act, part:f.part, step:i+1 }))
        : steps.filter(s => s.scene.id === scene).map(s => ({ chapter, step:s.step }))
    }
    const f = isStory() ? current() : null
    notify('loop-scene', {
      scene, step, chapter, pages, reading, act:f?.act, part:f?.part,
      heading: f ? f.action : tour.name, note:f?.note,
      total: plan.acts.length,
    })
    if (!hosted && !inline) history.replaceState(null,'','#'+scene+'/'+step)
  }

  const controls = $('#control')
  // 直接碰画面中的道具，与用键盘选择下方的同名按钮等价。
  sketch.addEventListener('click', e => {
    const item = e.target.closest('[data-tap]')
    if (isStory() && item) controls.querySelectorAll('[data-choice]')[Number(item.dataset.tap)]?.click()
  })
  function goStory(n,scrubbing=false) {
    const motion = !reading && guide.dataset.mode==='story' && Math.abs(n-state.at)<=1
    at = -1
    state.at = frames[n] ? n : 0
    delete state.branch
    state.started = true
    const main=frames[state.at]
    walk=walkthrough?.(main,state.choices,previews)
    preview=walk?.preview
      ? sequence(plan,story,{...state.choices,[walk.key]:walk.value})[state.at]
      : null
    if(walk?.focus!=null) {
      const source=current()
      preview={...source,...source.closeups[walk.focus]}
    }
    const f = current(), next = frames[state.at+1]
    guide.dataset.mode = 'story'
    guide.dataset.scene = 'overview'
    guide.dataset.act = f.act
    delete guide.dataset.node
    guide.className = ''
    guide.style.setProperty('--studio',accents[tour.id])
    back.hidden = true
    $('#chapter').textContent = lesson ? '第 '+f.act+' 幕　·　'+f.action
      : tour.scenes[0].no+'　'+tour.name
    $('#rail').textContent = '从写出 hello，到准时提醒我带伞'
    $('#crumb').textContent = '第 '+f.act+' / '+plan.acts.length+' 幕　·　'+f.action
    if(walk) {
      const part=make('span',(tour.course && walk.preview?'对照 ':'图内 ')+(walk.index+1)+'/'+walk.total)
      part.className='case-count'
      $(lesson?'#chapter':'#crumb').append(part)
    }
    $('#counter').textContent = '第 '+(state.at+1)+' / '+frames.length+' 步'
    $('.track').setAttribute('aria-valuenow',state.at+1)
    $('.track').setAttribute('aria-valuemax',frames.length)
    $('.track i').style.width = (state.at+1)*100/frames.length+'%'
    $('#question').textContent = f.title || f.name
    $('#why').textContent = f.why
    sketch.classList.remove('draggable')
    sketch.onpointerdown = sketch.onpointermove = null
    sketch.setAttribute('viewBox','0 0 660 290')
    sketch.setAttribute('role','img')
    sketch.setAttribute('aria-label',f.title+' '+f.result)
    if (f.world) space.show(f.world, motion && !scrubbing)
    else {
      space?.hide()
      illustrate(sketch, f.picture, motion)
    }
    if (!scrubbing) controls.replaceChildren()
    if (f.dial) {
      if (!scrubbing) {
        const {key,label}=f.dial
        const input=make('input','')
        input.type='range'
        input.max=1000
        input.setAttribute('aria-label',label)
        // 保留同一个输入框，拖动时只替换这一帧的读数和几何体。
        input.oninput=()=>{
          select(key,Number(input.value),true)
        }
        controls.append(make('span',label),input,make('output',''))
      }
      const input=controls.querySelector('input')
      input.value=f.dial.value
      input.setAttribute('aria-valuetext',f.dial.text)
      controls.querySelector('output').textContent=f.dial.text
    } else if (f.choice) {
      const {key, label, items} = f.choice
      const group = document.createElement('div')
      group.setAttribute('role','group')
      group.setAttribute('aria-label',label)
      const order=walk?.order??items.map((_,i)=>i)
      const chosen=walk?.value??state.choices[key]??f.choice.initial??0
      order.forEach(i => {
        const button = link(items[i], () => {
          select(key,i)
          controls.querySelector('[aria-pressed=true]').focus({preventScroll:true})
        })
        button.dataset.choice = key
        button.setAttribute('aria-pressed', !f.choice.pending && chosen===i)
        group.append(button)
      })
      controls.append(group)
    }
    $('#takeaway').textContent = f.result
    $('#calc').textContent = '深入原理'
    $('#calc').hidden = false
    const within=walk?.next
    $('#coming').textContent = next || within ? (lesson ? (state.at+1)+' / '+frames.length : '') : following ? '下一阶段' : '本阶段完成'
    $('#prev').disabled = !state.at && !walk?.prev
    const resume=walk && main.resume
    const action=within?.label || (next ? resume||next.action : following?.[1])
    $('#next').textContent = action ? action+' →' : '重新体验 ↺'
    $('#next').toggleAttribute('data-within',!!within)
    $('#next').title=within ? '下一步，图内查看'+action+'（→）' : '下一步（→）'
    window.scrollTo(0,0)
    announce('overview',state.at+1,chapterOf(f))
  }

  function goLab(index) {
    const {scene,step} = steps[index]
    if (scene.id==='overview') return goStory(0)
    at = index
    const branch = plan.branches[state.branch]
    if (branch && !branch[1].includes(scene.id)) delete state.branch
    space?.hide()
    $('#next').removeAttribute('data-within')
    $('#next').title='下一步（→）'
    guide.dataset.mode = 'lab'
    delete guide.dataset.act
    $('#calc').textContent = tour.course ? '原理与自测' : '看计算'
    sketch.removeAttribute('role')
    render(index)
    back.hidden = !state.started
    back.textContent = '← 回到第 '+current().act+' 幕'
    const last = steps[at+1]?.scene!==scene
    $('#prev').disabled = !previous()
    if (state.branch!=null) {
      const [task,ids,end] = plan.branches[state.branch]
      const part = ids.indexOf(scene.id)+1
      $('#crumb').textContent = '支线 '+part+'/'+ids.length+'　'+task
      if (last && part===ids.length) $('#takeaway').textContent = end
      else if (last) $('#coming').textContent = plan.topics[ids[part]]
    }
    if (last) {
      const another = neighbor(1)
      $('#next').textContent = another ? '继续支线 →' : state.started ? '回到故事 →' : fromChapter ? '返回本章 →' : '进入故事 →'
      if (!another) $('#coming').textContent = state.started ? current().name : ''
    }
    announce(scene.id,step,scene.chapter)
  }

  function neighbor(delta) {
    const branch = plan.branches[state.branch]
    if (!branch) return
    const ids = branch[1]
    return ids[ids.indexOf(steps[at].scene.id)+delta]
  }
  function previous() {
    return steps[at-1]?.scene===steps[at].scene || neighbor(-1) || state.started
  }
  function move(delta) {
    if (isStory()) {
      const stop=delta>0?walk?.next:walk?.prev
      if(stop) {
        previews[walk.key]=walk.index+delta
        return goStory(state.at)
      }
      if (delta<0 && !state.at) return
      if (state.at+delta===frames.length) {
        if (following) return notify('loop-open',following[0])
        state.choices = {}
        for(const key of Object.keys(previews)) delete previews[key]
        frames = sequence(plan,story,state.choices)
        return goStory(0)
      }
      return goStory(state.at+delta)
    }
    if (steps[at+delta]?.scene===steps[at].scene) return goLab(at+delta)
    const other = neighbor(delta)
    if (other) return goLab(delta>0 ? labIndex(other,1) : steps.findLastIndex(p=>p.scene.id===other))
    if (state.started) return goStory(state.at)
    if (delta<0) return
    if (fromChapter) return notify('loop-exit')
    goStory(0)
  }
  function jump(id,step=1) {
    if (id==='overview' || !id) return goStory(step-1)
    if (openDataLab && id==='data' && step===4) {
      goLab(labIndex('data',1.1))
      return openDataLab()
    }
    const index = labIndex(id,step)
    const dest = index<0 ? labIndex(id,1) : index
    if (dest<0) return goStory(0)
    goLab(dest)
  }
  function enter(id,step=1,branch) {
    if (menu.open) menu.close()
    if (panel.open) panel.close()
    state.branch = branch
    jump(id,step)
    $('#next').focus({preventScroll:true})
  }
  $('#calc').onclick = () => {
    reveal()
    if (!isStory()) return explain()
    const f = current()
    $('#insightTitle').textContent = f.title || f.name
    $('#insight p').textContent = f.proof
    table.replaceChildren()
    table.hidden = !f.trace
    f.trace?.forEach((row,i)=>{
      const tr = table.insertRow()
      row.forEach((value,j)=>tr.append(make(!i || !j ? 'th' : 'td',value)))
    })
    $('#insight section').replaceChildren(...f.labs.map((id,i) => {
      const scene = tour.scenes.find(s=>s.id===id)
      const step = i ? f.labSteps?.[id] ?? 1 : f.step ?? 1
      const target = steps[labIndex(id,step)]
      const topic = target.chapter?.name ?? target.page.action
      const b = link(scene.no+'　'+topic, () => {
        if (!i && f.preset!=null) target.preset = f.preset
        enter(id,step)
      })
      b.append(make('span',target.run?.question ?? target.page.title))
      b.dataset.lab = id
      return b
    }))
    panel.showModal()
    panel.scrollTop = 0
  }
  $('#directory').onclick = () => {
    reveal()
    contents.replaceChildren()
    const block = (name,open) => {
      const group = document.createElement('details')
      group.open = open
      group.append(make('summary',name))
      contents.append(group)
      return group
    }
    const source = steps[at]?.scene.id
    const act = plan.acts.findIndex(([,ids]) => ids.includes(source))
    const side = plan.branches.findIndex(([,ids]) => ids.includes(source))
    const acts = block('故事 · '+plan.title, isStory() || act!==-1)
    frames.forEach((f,i) => {
      if (f.part!==1) return
      const b = link(f.act+'　'+f.name, () => { menu.close(); goStory(i) })
      b.dataset.act = f.act
      if (isStory() && f.act===current().act) b.setAttribute('aria-current','step')
      if (f.labs.includes(source)) b.append(make('small','本章'))
      acts.append(b)
    })
    if (plan.branches.length) {
      const tasks = block('支线任务 · '+plan.branches.length,side!==-1)
      plan.branches.forEach(([task,ids],i) => {
        const button = link(task+'　· '+ids.length+' 章', () => enter(ids[0],1,i))
        if (i===side) button.append(make('small','本章'))
        button.dataset.branch = i
        tasks.append(button)
      })
    }
    contents.append(make('h3','技术实验'))
    techMenu()
    if (isStory()) $('#chapters [aria-current]')?.removeAttribute('aria-current')
  }
  $('#prev').onclick = () => move(-1)
  $('#next').onclick = () => move(1)
  document.addEventListener('keydown',e=>{
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || e.defaultPrevented || $('dialog[open]')) return
    if (e.key==='Escape' && hosted) notify('loop-exit')
    else if (e.target.matches('input')) return
    else if (e.key==='ArrowLeft') move(-1)
    else if (e.key==='ArrowRight' || (e.key===' ' && !e.target.closest('button,[data-cell]'))) move(1)
    else return
    e.preventDefault()
  })
  if (hosted || inline) {
    frame.addEventListener('loop-read', ({detail}) => {
      if ($('dialog[open]') || detail.scene !== previousScene) return
      reading = true
      try { jump(detail.scene, detail.step) }
      finally { reading = false }
    })
  }
  if (hosted) {
    frame.addEventListener('loop-view',({detail})=>jump(detail.scene,detail.step))
    notify('loop-ready')
    document.body.focus({preventScroll:true})
  } else if (inline) {
    jump(session.resume?.scene ?? tour.start,session.resume?.step)
    delete session.resume
  } else {
    const fromHash = () => {
      const [id,n] = location.hash.slice(1).split('/')
      jump(id,Number(n))
    }
    window.addEventListener('hashchange',fromHash)
    fromHash()
  }
  return {goLab, jump, isStory}
}
