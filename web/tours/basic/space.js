import {
  Scene, Group, WebGLRenderer, OrthographicCamera, Vector3, Mesh, MeshStandardMaterial,
  MeshBasicMaterial, HemisphereLight, DirectionalLight, CylinderGeometry, SphereGeometry, ConeGeometry,
} from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { box, dot, ln } from './art.js'

// 与讲解层共用 660 × 290 的正交投影。深度 z 朝向读者，旋转只改变视角。
const up = new Vector3(0,1,0)
const xyz = ([x,y,z=0]) => new Vector3(x-330,145-y,z)
const clamp = (n,limit) => Math.max(-limit,Math.min(limit,n))

function renderer(canvas) {
  const context=canvas.getContext('webgl2',{alpha:true,antialias:true})
  if (!context) return
  const gl=new WebGLRenderer({canvas,context,alpha:true,antialias:true})
  const camera=new OrthographicCamera(-330,330,145,-145,1,2400)
  camera.position.z=900
  const scene=new Scene(), root=new Group(), panel=new Group()
  const light=new DirectionalLight(0xfffbef,2.15)
  light.position.set(-260,480,340)
  const rim=new DirectionalLight(0x9acbff,1.45)
  rim.position.set(210,140,-275)
  scene.add(root,panel,light,rim,new HemisphereLight(0xffffff,0x879fcb,1.7))
  const shapes={
    tile:new RoundedBoxGeometry(1,1,1,3,.105),
    bead:new SphereGeometry(1,24,16),
    line:new CylinderGeometry(1,1,1,14), tip:new ConeGeometry(1,1,24),
  }
  const meshes=new Map()
  const fixed=new Set()
  function draw(nodes,yaw,pitch,pivot) {
    const keep=new Set()
    fixed.clear()
    // 有数值对照时，只转左侧的空间模型，读数留在右边。
    for (const {id,p} of nodes) if (pivot[0]<200 && p[0]>330) fixed.add(id)
    function solid(id,shape,color,pos,size,angles,axis) {
      keep.add(id)
      let m=meshes.get(id)
      if (m && m.geometry!==shapes[shape]) {
        m.removeFromParent()
        m.material.dispose()
        m=null
      }
      if (!m) {
        const material=shape==='line' && size[0]<1.5 ? new MeshBasicMaterial() :
          new MeshStandardMaterial({roughness:.42,metalness:.05})
        m=new Mesh(shapes[shape],material)
        if (id.startsWith('axis')) { m.material.depthWrite=false; m.renderOrder=-1 }
        meshes.set(id,m)
      }
      const parent=fixed.has(id)?panel:root
      if (m.parent!==parent) parent.add(m)
      m.material.color.set(color)
      m.position.copy(pos)
      m.scale.fromArray(size)
      if (axis) m.quaternion.setFromUnitVectors(up,axis)
      else m.rotation.fromArray(angles)
    }
    for (const n of nodes) {
      const {id,kind,color}=n
      const a=xyz(n.p)
      if (!n.end) {
        solid(id,kind,color,a,n.size,n.rot)
        continue
      }
      const b=xyz(n.end), dir=b.clone().sub(a), length=dir.length()
      if (length<.01) continue
      dir.normalize()
      const r=n.size[0]
      const head=kind==='arrow' ? Math.min(6+r*2.6,length*.38) : 0
      if (head) solid(id+'-tip','tip',color,b.clone().addScaledVector(dir,-head/2),
        [r*2.3,head,r*2.3],null,dir)
      solid(id,'line',color,a.addScaledVector(dir,(length-head)/2),[r,length-head,r],null,dir)
    }
    for (const [key,mesh] of meshes) if (!keep.has(key)) {
      mesh.material.dispose()
      mesh.removeFromParent()
      meshes.delete(key)
    }
    root.rotation.set(pitch,yaw,0,'YXZ')
    const center=xyz(pivot)
    // 环绕时防止深度很大的向量伸出画布。只对观察区做等比缩放。
    let zoom=1
    if (pivot[0]<200 && (yaw||pitch)) {
      for(const n of nodes) if(!fixed.has(n.id)&&!n.id.startsWith('axis')) {
        for(const p of n.end?[n.p,n.end]:[n.p]) {
          const v=xyz(p).sub(center).applyQuaternion(root.quaternion)
          zoom=Math.min(zoom,145/Math.max(1,Math.abs(v.x)),94/Math.max(1,Math.abs(v.y)))
        }
      }
    }
    root.scale.setScalar(zoom)
    root.position.copy(center).sub(center.clone().multiplyScalar(zoom).applyQuaternion(root.quaternion))
    gl.render(scene,camera)
  }
  function resize() {
    const {clientWidth:w,clientHeight:h}=canvas
    if(!w||!h) return
    const k=Math.min(w/660,h/290)
    camera.left=-w/(2*k)
    camera.right=-camera.left
    camera.top=h/(2*k)
    camera.bottom=-camera.top
    camera.updateProjectionMatrix()
    gl.setPixelRatio(Math.min(devicePixelRatio,2))
    gl.setSize(w,h,false)
  }
  return {draw,resize,project:(p,id)=>{
    if(fixed.has(id)) return p
    const v=xyz(p).applyMatrix4(root.matrixWorld)
    return [v.x+330,145-v.y]
  }}
}

// 无 WebGL 或上下文丢失时，沿用同一组物体、位置与标注，保留所有计算和选择。
function flat(nodes) {
  return nodes.map(({kind,p:[x,y],size:[w,h],color,end})=>{
    if (end) {
      const [u,v]=end, a=Math.atan2(v-y,u-x)
      return ln(x,y,u,v,color,2*w)+(kind==='arrow'?
        [-.5,.5].map(d=>ln(u,v,u-10*Math.cos(a+d),v-10*Math.sin(a+d),color,2*w)).join(''):'')
    }
    return kind==='bead'?dot(x,y,w,color):box(x-w/2,y-h/2,w,h,color,Math.min(w,h)*.15)
  }).join('')
}

const blend=(a,b,t)=>a.map((v,j)=>v+(b[j]-v)*t)
function interpolate(before,after,t) {
  const original=new Map(before.map(x=>[x.id,x]))
  const prev=new Map(original)
  const nodes=after.map(n=>{
    const source=prev.get(n.id), old=source?.kind===n.kind?source:null
    prev.delete(n.id)
    const start=old?.p ?? original.get(n.from)?.p ?? n.p
    const [enter,finish]=n.timing ?? (old?[0,1]:[.18,.94])
    const phase=Math.max(0,Math.min(1,(t-enter)/(finish-enter)))
    const p=blend(start,n.p,phase)
    p[2]+=Math.min(60,Math.hypot(start[0]-n.p[0],start[1]-n.p[1])*.23)*Math.sin(Math.PI*phase)
    const size=blend(old?.size??n.size.map(()=>.001),n.size,phase)
    return {...n,p,rot:blend(old?.rot??n.rot,n.rot,phase),size,end:n.end&&blend(old?.end??start,n.end,phase)}
  })
  if (t<.33) for(const old of prev.values()) nodes.push({...old,size:old.size.map(s=>s*(1-3*t))})
  return nodes
}

export function createSpace(svg) {
  const canvas=document.createElement('canvas')
  canvas.className='spatial'
  canvas.setAttribute('aria-hidden','true')
  svg.before(canvas)
  const hint=document.createElement('span')
  hint.className='orbit-hint'
  hint.textContent='拖动旋转 · 双击复位'
  svg.parentElement.after(hint)
  let engine, active, nodes=[], tags=[], animation, drag, yaw=0, pitch=0, lost=false
  function paint(turn=0) {
    if (!active || lost || !engine) return
    engine.draw(nodes,yaw+turn,pitch,active.pivot)
    const targets=new Map(nodes.map(n=>[n.id,n]))
    for (const el of tags) {
      const target=targets.get(el.dataset.follow)
      if (!target) continue
      const [x,y]=engine.project(target.p,target.id)
      const dx=x-Number(el.dataset.x), dy=y-Number(el.dataset.y)
      el.setAttribute('transform','translate('+dx+' '+dy+')')
    }
  }
  function reset() { yaw=pitch=0; paint() }
  function still() {
    if (!active) return
    cancelAnimationFrame(animation)
    canvas.hidden=hint.hidden=true
    svg.classList.remove('orbit')
    svg.removeAttribute('tabindex')
    svg.innerHTML=flat(active.nodes)+active.words
  }
  function show(view,motion) {
    cancelAnimationFrame(animation)
    const before=nodes, same=active?.name===view.name
    const animate=active && motion && !matchMedia('(prefers-reduced-motion: reduce)').matches
    active=view
    nodes=view.nodes
    if (engine===undefined) {
      try { engine=renderer(canvas) ?? null }
      catch { engine=null }
    }
    if (!engine || lost) return still()
    canvas.hidden=hint.hidden=false
    svg.classList.add('orbit')
    svg.tabIndex=0
    svg.innerHTML=view.words
    tags=svg.querySelectorAll('[data-follow]')
    engine.resize()
    drag=null
    if (!same) yaw=pitch=0
    if (!animate) return paint()
    const start=performance.now()
    const slow=view.name==='sum'||view.name==='multiply'
    const persistent=new Set(before.filter(n=>n.kind==='tile'&&n.size[0]>45).map(n=>n.id))
    const labels=Array.from(svg.children)
    const duration=same?460:slow?1550:1100
    const tick=now=>{
      const progress=Math.max(0,Math.min(1,(now-start)/duration))
      const t=progress*progress*(3-2*progress)
      nodes=t<1?interpolate(before,view.nodes,t):view.nodes
      // 保留搬动中的数，等新物体到位再揭示算式，防止标签挡住运动轨迹。
      for (const el of labels) {
        if (same || t===1 || persistent.has(el.dataset.follow)) el.style.opacity=''
        else el.style.opacity=String(Math.max(0,(t-.68)/.32))
      }
      paint((same?0:.19)*Math.sin(Math.PI*t))
      if (t<1) animation=requestAnimationFrame(tick)
    }
    tick(start)
  }
  function hide() {
    cancelAnimationFrame(animation)
    active=drag=null
    canvas.hidden=hint.hidden=true
    svg.classList.remove('orbit')
    svg.removeAttribute('tabindex')
    nodes=tags=[]
  }
  new ResizeObserver(()=>{if (active && engine && !lost) {engine.resize();paint()}}).observe(canvas)
  canvas.onwebglcontextlost=e=>{e.preventDefault();lost=true;still()}
  canvas.onwebglcontextrestored=()=>{lost=false;if(active)show(active,false)}
  svg.addEventListener('pointerdown',e=>{
    if (!active || lost || !engine || e.button!==0 || !e.isPrimary) return
    drag={x:e.clientX,y:e.clientY,yaw,pitch,id:e.pointerId}
    svg.setPointerCapture(e.pointerId)
  })
  svg.addEventListener('pointermove',e=>{
    if (!drag || drag.id!==e.pointerId) return
    const model=active.pivot[0]<200
    yaw=clamp(drag.yaw+(e.clientX-drag.x)*.007,model?1.35:.4)
    pitch=clamp(drag.pitch+(e.clientY-drag.y)*.006,model ? .74:.18)
    paint()
  })
  svg.addEventListener('lostpointercapture',()=>{drag=null})
  svg.addEventListener('dblclick',()=>{if (active) reset()})
  svg.addEventListener('keydown',e=>{
    if(!active || !engine || lost) return
    if(e.key==='Home') reset()
    else if(e.key==='ArrowLeft'||e.key==='ArrowRight') {
      yaw=clamp(yaw+(e.key==='ArrowRight' ? .14 : -.14),active.pivot[0]<200?1.35:.4)
      paint()
    } else return
    e.preventDefault()
    e.stopPropagation()
  })
  hide()
  return {show,hide}
}
