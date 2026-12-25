import {
  Scene, Euler, Color, WebGLRenderer, PerspectiveCamera, Vector3, Mesh, MeshStandardMaterial,
  MeshBasicMaterial, HemisphereLight, DirectionalLight, CylinderGeometry, SphereGeometry,
  PlaneGeometry, CanvasTexture, ConeGeometry, CubicBezierCurve3, TubeGeometry, DoubleSide, BufferGeometry, Float32BufferAttribute,
} from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { dot,ln } from './art.js'

const lerp=(a,b,t)=>a+(b-a)*t
const blend=(a,b,t)=>a.map((v,j)=>lerp(v,b[j],t))
const limit=(x,a,b)=>Math.max(a,Math.min(x,b))
const vector=p=>new Vector3(...p)
const up=new Vector3(0,1,0)
const arc=n=>new CubicBezierCurve3(...[n.p,...n.via,n.end].map(vector))
const focal=530

// 相机围绕整组数据运动。拟合时按每个顶点离镜头的距离计算透视，给右侧读数留白。
function corners({p:[x,y,z],size:[a,b,c]}) {
  return Array.from({length:8},(_,i)=>[x+(i&1?a:-a)/2,y+(i&2?b:-b)/2,z+(i&4?c:-c)/2])
}
function bounds(nodes) {
  return nodes.flatMap(n=>{
    if(n.grid)return n.grid
    if(n.via)return arc(n).getPoints(8).map(v=>v.toArray())
    if(n.end)return n.third?[n.p,n.end,n.third]:[n.p,n.end]
    return corners(n)
  })
}

// 对每点分别求刚好能放进视野左右边界所需的距离，取两边约束的中点。
// 这样近处的物体不会出界，倾斜的整座模型也能充分利用画幅。
function fit(points,across,vertical,eye,w,h) {
  let left=-Infinity,right=-Infinity,top=-Infinity,bottom=-Infinity
  for(const p of points) {
    const v=vector(p),x=v.dot(across)*focal/w,y=v.dot(vertical)*focal/h,z=v.dot(eye)
    left=Math.max(left,z-x)
    right=Math.max(right,z+x)
    top=Math.max(top,z+y)
    bottom=Math.max(bottom,z-y)
  }
  return [(right-left)*w/(2*focal),(top-bottom)*h/(2*focal),Math.max(top+bottom,left+right)/2]
}
function lens() {
  const camera=new PerspectiveCamera(360/Math.PI*Math.atan(145/focal),660/290,.1,10000)
  function look(points,yaw,pitch,[left,top,right,bottom],previous,t) {
    const eye=new Vector3(Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch))
    const across=up.clone().cross(eye).normalize(), vertical=eye.clone().cross(across)
    const halfW=(right-left)/2,halfH=(bottom-top)/2
    const end=fit(points,across,vertical,eye,halfW,halfH)
    const [x,y,d]=previous?blend(fit(previous,across,vertical,eye,halfW,halfH),end,t):end
    camera.position.copy(across).multiplyScalar(x).addScaledVector(vertical,y).addScaledVector(eye,d)
    camera.lookAt(camera.position.clone().sub(eye))
    camera.updateMatrixWorld()
    camera.setViewOffset(660,290,330-left-halfW,145-top-halfH,660,290)
  }
  function project(p) {
    const v=vector(p).project(camera)
    return [330+v.x*330,145-v.y*145,v.z]
  }
  return {camera,look,project}
}

// 每个顶点都是一次真实的损失采样。相邻四点共用边，颜色从低处的青色过渡到高处的蓝色。
function surface(points) {
  const edge=Math.sqrt(points.length)
  const indices=[],colors=[]
  const low=new Color('#66e4c7'),high=new Color('#3761d5')
  points.forEach((p,j)=>{
    if(j%edge&&j>=edge) indices.push(j-edge-1,j-1,j,j,j-edge,j-edge-1)
    colors.push(...low.clone().lerp(high,p[1]/105).toArray())
  })
  const mesh=new BufferGeometry()
  mesh.setAttribute('position',new Float32BufferAttribute(points.flat(),3))
  mesh.setAttribute('color',new Float32BufferAttribute(colors,3))
  mesh.setIndex(indices)
  mesh.computeVertexNormals()
  return mesh
}

function renderer(canvas,camera) {
  const context=canvas.getContext('webgl2',{alpha:true,antialias:true})
  if (!context) return
  const gl=new WebGLRenderer({canvas,context,alpha:true,antialias:true})
  const scene=new Scene()
  const sun=new DirectionalLight(0xfff8e6,2.25)
  sun.position.set(-260,480,230)
  const rim=new DirectionalLight(0x99cfff,1.7)
  rim.position.set(210,150,-275)
  scene.add(sun,rim,new HemisphereLight(0xffffff,0x7292c4,1.65))
  // 仅在需要接触阴影时生成一次灰度贴图。各个物体共用，不依赖网络资源。
  let fade
  function softSpot() {
    if(fade) return fade
    const el=document.createElement('canvas')
    el.width=el.height=96
    const ctx=el.getContext('2d'),g=ctx.createRadialGradient(48,48,0,48,48,48)
    g.addColorStop(0,'#fff')
    g.addColorStop(.42,'#ffffff9a')
    g.addColorStop(1,'#ffffff00')
    ctx.fillStyle=g
    ctx.fillRect(0,0,96,96)
    fade=new CanvasTexture(el)
    return fade
  }
  const shapes={
    halo:new PlaneGeometry(1,1),
    light:new RoundedBoxGeometry(1,1,1,3,.44),
    case:new RoundedBoxGeometry(1,1,1,5,.31),
    disk:new CylinderGeometry(.5,.5,1,48),
    shade:new CylinderGeometry(.275,.5,1,48),
    beam:new CylinderGeometry(.24,.5,1,32),

    tile:new RoundedBoxGeometry(1,1,1,2,.09),
    bead:new SphereGeometry(.5,24,16),
    line:new CylinderGeometry(1,1,1,12), tip:new ConeGeometry(1,1,24),
  }
  const meshes=new Map()
  function dispose(mesh) {
    mesh.removeFromParent()
    mesh.material.dispose()
    if (mesh.userData.dynamic) mesh.geometry.dispose()
  }
  function draw(nodes) {
    const keep=new Set()
    function solid(id,kind,n,pos,size,axis) {
      keep.add(id)
      let m=meshes.get(id)
      if (m && m.userData.kind!==kind) { dispose(m); m=null }
      if (!m) {
        const material=kind==='halo'? new MeshBasicMaterial({map:softSpot(),side:DoubleSide}) :
          kind==='line' || kind==='face' || kind==='beam' || kind==='light' ? new MeshBasicMaterial({side:DoubleSide}) :
          new MeshStandardMaterial({roughness:.36,metalness:.08})
        if(kind==='surface') {material.vertexColors=true;material.side=DoubleSide}
        m=new Mesh(shapes[kind]??new BufferGeometry(),material)
        m.userData={kind,dynamic:!shapes[kind]}
        meshes.set(id,m)
        scene.add(m)
      }
      if (m.userData.dynamic && m.userData.source!==n) {
        m.geometry.dispose()
        if(kind==='surface') m.geometry=surface(n.grid)
        else if (kind==='curve') m.geometry=new TubeGeometry(arc(n),28,n.size[0],8)
        else m.geometry=new BufferGeometry().setAttribute('position',new Float32BufferAttribute([n.p,n.end,n.third].flat(),3))
        m.userData.source=n
      }
      const opacity=n.opacity??1
      m.material.color.set(n.color)
      m.material.opacity=opacity
      m.material.transparent=opacity<1
      m.material.depthWrite=opacity>=1
      if(pos) m.position.copy(pos)
      if(size) m.scale.fromArray(size)
      if(axis) m.quaternion.setFromUnitVectors(up,axis)
      else if (kind==='halo') m.rotation.x=-Math.PI/2
      else if (n.rotate) m.rotation.set(...n.rotate)
      else m.rotation.set(0,0,0)
    }
    for(const n of nodes) {
      const {kind,id,size}=n
      if (kind==='surface'||kind==='face'||kind==='curve') {
        solid(id,kind,n)
      } else if(!n.end) {
        solid(id,kind,n,vector(n.p),size)
      } else {
        const a=vector(n.p),b=vector(n.end),dir=b.clone().sub(a), length=dir.length()
        if(length<.01) continue
        dir.normalize()
        const r=size[0],head=kind==='arrow'?Math.min(5+r*3.4,length*.38):0
        if(head) solid(id+'-tip','tip',n,b.clone().addScaledVector(dir,-head/2),[r*2.4,head,r*2.4],dir)
        solid(id,'line',n,a.addScaledVector(dir,(length-head)/2),[r,length-head,r],dir)
      }
    }
    for(const [key,m] of meshes) if (!keep.has(key)) {
      dispose(m)
      meshes.delete(key)
    }
    gl.render(scene,camera)
  }
  let lastW,lastH
  function resize() {
    const {clientWidth:w,clientHeight:h}=canvas
    if(!w||!h||(w===lastW&&h===lastH&&gl.getPixelRatio()===Math.min(devicePixelRatio,2))) return
    lastW=w
    lastH=h
    const k=Math.min(w/660,h/290)
    gl.setPixelRatio(Math.min(devicePixelRatio,2))
    gl.setSize(w,h,false)
    gl.setViewport((w-660*k)/2,(h-290*k)/2,660*k,290*k)
  }
  return {draw,resize}
}

// WebGL 不可用时投影同一批顶点。按离相机的距离绘制，保留转动、前后步和实验。
function flat(nodes,project) {
  const layers=[]
  const row=(z,body,n)=>layers.push([z,'<g opacity="'+(n.opacity??1)+'">'+body+'</g>'])
  function polygon(pts,n,shade=0) {
    const points=pts.map(a=>a.slice(0,2).join(',')).join(' ')
    const body='<polygon points="'+points+'" fill="'+n.color+'"/>'
    row(pts.reduce((s,p)=>s+p[2],0)/pts.length,body+(shade?'<polygon points="'+points+'" fill="#102857" opacity="'+shade+'"/>':''),n)
  }
  for(const n of nodes) {
    const {kind,color,p,end,size:[r]}=n
    const [x,y,z]=project(p)
    if(n.grid) {
      const edge=Math.sqrt(n.grid.length)
      const grid=n.grid.map(project)
      n.grid.forEach((pt,j)=>{
        if(j%edge&&j>=edge)polygon([grid[j-edge-1],grid[j-edge],grid[j],grid[j-1]],{color:pt[1]>55?'#678cdb':'#64cfcc'},.22*pt[1]/105)
      })
    } else if(kind==='halo') {
      const [w,,d]=n.size
      const [xx]=project([p[0]+w*.4,p[1],p[2]])
      row(z,'<ellipse cx="'+x+'" cy="'+y+'" rx="'+Math.abs(xx-x)+'" ry="'+d*.07+'" fill="'+color+'"/>',{...n,opacity:n.opacity*.5})
    } else if (kind==='light' || (kind==='case' && n.size[1]>=18)) {
      // 弧形外壳取圆角截面。把屏幕与指示灯按各自中心深度排序。
      const [w,h]=n.size
      const k=Math.hypot(...project([p[0],p[1]+h,p[2]]).slice(0,2).map((v,i)=>v-[x,y][i]))/h
      row(z,'<rect x="'+(x-w*k/2)+'" y="'+(y-h*k/2)+'" width="'+w*k+'" height="'+h*k+'" rx="'+Math.min(w,h)*.32*k+'" fill="'+color+'"/>',n)
    } else if(['disk','shade','beam'].includes(kind)) {
      const [w,h,d]=n.size
      const ring=sign=>Array.from({length:20},(_,j)=>{
        const a=j*Math.PI/10,k=sign===1&&kind!=='disk' ? .27 : .5
        return project([p[0]+w*Math.cos(a)*k,p[1]+sign*h/2,p[2]+d*Math.sin(a)*k])
      })
      const top=ring(1),base=ring(-1)
      for(let i=0;i<20;i++) {
        const j=(i+1)%20
        polygon([top[i],base[i],base[j],top[j]],n,.12)
      }
      polygon(top,n)
      polygon(base,n,.21)
    } else if(kind==='tile'||kind==='case') {
      const turn=n.rotate&&new Euler(...n.rotate),center=vector(n.p)
      // 同时投影厚度与纵深。桌板固定画在桌上物体之后，避免俯视时遮住书。
      const deck=['desk-base','desk-top','desk-trim'].includes(n.id)
      const corners2=corners(n).map(pt=>{
        if(turn) pt=vector(pt).sub(center).applyEuler(turn).add(center).toArray()
        const xyz=project(pt)
        if(deck)xyz[2]+=.005
        return xyz
      })
      for(const [i,ids] of [[0,1,3,2],[4,5,7,6],[0,2,6,4],[1,3,7,5],[0,1,5,4],[2,3,7,6]].entries()) {
        polygon(ids.map(j=>corners2[j]),n,[.08,.12,.24,.22,.35,0][i])
      }
    } else if (kind==='face') polygon([p,end,n.third].map(project),n)
    else if (kind==='bead') row(z,dot(x,y,r/2,color),n)
    else if (n.via) {
      const line=arc(n).getPoints(18).map(v=>project(v.toArray()).slice(0,2).join(',')).join(' ')
      row(z,'<polyline points="'+line+'" fill="none" stroke="'+color+'" stroke-width="'+2*r+'"/>',n)
    } else {
      const [u,v,d]=project(end),a=Math.atan2(v-y,u-x)
      row((z+d)/2,ln(x,y,u,v,color,2*r)+(kind==='arrow'?
        [-.5,.5].map(k=>ln(u,v,u-10*Math.cos(a+k),v-10*Math.sin(a+k),color,2*r)).join(''):''),n)
    }
  }
  return layers.sort((a,b)=>b[0]-a[0]).map(x=>x[1]).join('')
}

function interpolate(before,after,t) {
  const initial=new Map(before.map(x=>[x.id,x]))
  const prev=new Map(initial)
  const nodes=after.map(n=>{
    const source=prev.get(n.id), old=source?.kind===n.kind?source:null
    prev.delete(n.id)
    const [start,finish]=old?[0,1]:n.timing??[.18,.78]
    const phase=limit((t-start)/(finish-start),0,1)
    if (phase===1 || n===old) return n
    if (!old) {
      const donor=initial.get(n.origin)
      const a=Array.isArray(n.origin)?n.origin:donor?.end??donor?.p
      if(!a) return {...n,opacity:(n.opacity??1)*phase}
      if(n.end) return {...n,p:blend(a,n.p,phase),end:blend(a,n.end,phase),
        via:n.via?.map(v=>blend(a,v,phase)),opacity:(n.opacity??1)*Math.min(1,4*phase)}
      return {...n,p:blend(a,n.p,phase),size:n.size.map(d=>Math.max(.001,d*phase))}
    }
    const mix=k=>n[k]&&blend(old[k]??n[k],n[k],phase)
    return {...n,p:mix('p'),end:mix('end'),size:mix('size'),third:mix('third'),rotate:mix('rotate'),
      color:old.color===n.color?n.color:'#'+new Color(old.color).lerp(new Color(n.color),phase).getHexString(),
      grid:n.grid?.map((v,i)=>blend(old.grid[i],v,phase)),via:n.via?.map((v,i)=>blend(old.via[i],v,phase)),opacity:lerp(old.opacity??1,n.opacity??1,phase)}
  })
  if (t<.46) for (const old of prev.values()) nodes.push({...old,opacity:(old.opacity??1)*(1-t/.46)})
  return nodes
}

// 用跟随锚点的短引线标出关键数据。环看时重新排布文字，读数永远朝向屏幕。
function place(tags,targets,project,{width,floor}) {
  const boxes=[]
  for (const tag of tags) {
    const {follow,dx,dy,w}=tag.dataset, anchor=targets.get(follow)
    if(!anchor) continue
    const [a,b]=project(anchor.end??anchor.p).map(v=>Math.round(v*1000)/1000)
    const half=Number(w)/2
    const x=limit(a+Number(dx),half+3,width-half-3)
    const y=limit(b+Number(dy),17,floor-17)
    let best, cost=Infinity
    for (const i of [0,-1,1,-2,2,-3,3,-4,4]) for (const j of [0,-1,1,-2,2]) {
      const u=limit(x+j*(half+16),half+3,width-half-3),v=limit(y+i*32,17,floor-17)
      const d=(u-x)**2+(v-y)**2
      if (d>=cost||boxes.some(([px,py,r])=>Math.abs(px-u)<r+half+4&&Math.abs(py-v)<32)) continue
      best=[u,v,half]
      cost=d
    }
    const [u,v]=best??[x,y,half]
    boxes.push([u,v,half])
    tag.setAttribute('transform','translate('+u+' '+v+')')
    const line=tag.firstElementChild
    line.setAttribute('x2',a-u)
    line.setAttribute('y2',b-v)
  }
}

export function createSpace(svg) {
  const canvas=document.createElement('canvas')
  canvas.className='spatial'
  canvas.setAttribute('aria-hidden','true')
  svg.before(canvas)
  const hint=document.createElement('span')
  hint.className='orbit-hint'
  hint.textContent='拖动画面环看 · 双击复位'
  svg.parentElement.after(hint)
  const {camera,look,project}=lens()
  let engine,active,nodes=[],tags=[],animation,drag,grip,lost=false
  let yaw=0,pitch=0,frame,points=[],fallback
  function paint(previous,t) {
    if(!active) return
    look(points,yaw,pitch,frame,previous,t)
    if(engine&&!lost) engine.draw(nodes)
    else fallback.innerHTML=flat(nodes,project)
    const targets=new Map(nodes.map(n=>[n.id,n]))
    place(tags,targets,project,active)
    if(grip) {
      const [x,y]=project(targets.get(active.handle.ids[0]).p)
      grip.setAttribute('cx',x)
      grip.setAttribute('cy',y)
    }
  }
  function show(view,motion) {
    cancelAnimationFrame(animation)
    const before=nodes, old=active, same=old?.name===view.name
    const animate=active && motion && !matchMedia('(prefers-reduced-motion: reduce)').matches
    active=view
    svg.parentElement.classList.toggle('workshop',!!view.workshop)
    if (engine===undefined) {
      try { engine=renderer(canvas,camera)??null }
      catch { engine=null }
    }
    canvas.hidden=!engine||lost
    hint.hidden=false
    svg.classList.add('orbit')
    svg.tabIndex=0
    svg.innerHTML=(canvas.hidden?'<g></g>':'')+view.words
    fallback=svg.firstElementChild
    tags=svg.querySelectorAll('[data-follow]')
    grip=svg.querySelector('[data-grip]')
    hint.textContent=grip?'拖绿书换位置 · 拖空白环看':'拖动画面环看 · 双击复位'
    if(!canvas.hidden) engine.resize()
    drag=null
    const from=[yaw,pitch]
    const to=same&&!animation?[view.orbit[0]+(yaw-old.orbit[0]),limit(view.orbit[1]+(pitch-old.orbit[1]),-1.47,1.47)]:view.orbit
    const oldFrame=frame
    const oldPoints=animation?bounds(before):points
    points=bounds(view.reference??view.nodes)
    const begin=performance.now(), duration=view.duration??(same?760:1150)
    const labels=Array.from(svg.children).filter(el=>!canvas.hidden||el!==fallback)
    function tick(now) {
      const progress=animate?limit((now-begin)/duration,0,1):1
      const t=progress*progress*(3-2*progress)
      nodes=t===1?view.nodes:interpolate(before,view.nodes,t)
      frame=t===1?view.frame:blend(oldFrame,view.frame,t)
      // 把单次点击前的手动视角平滑带回下一镜。跨过正背面时走短弧。
      const delta=to[0]-from[0]
      yaw=t===1?to[0]:from[0]+Math.atan2(Math.sin(delta),Math.cos(delta))*t
      pitch=t===1?to[1]:lerp(from[1],to[1],t)
      for(const el of labels) el.style.opacity=t===1?'':String(same?1:limit((t-.61)/.37,0,1))
      paint(t===1?null:oldPoints,t)
      animation=t<1?requestAnimationFrame(tick):null
    }
    tick(begin)
  }
  function hide() {
    cancelAnimationFrame(animation)
    animation=null
    active=drag=null
    canvas.hidden=hint.hidden=true
    svg.classList.remove('orbit')
    svg.parentElement.classList.remove('workshop')
    svg.removeAttribute('tabindex')
    nodes=tags=[]
  }
  function settle() {
    if (animation) show(active,false)
  }
  function reset() {
    settle()
    ;[yaw,pitch]=active.orbit
    paint()
  }
  new ResizeObserver(()=>{if(active&&engine&&!lost) {engine.resize();paint()}}).observe(canvas)
  canvas.onwebglcontextlost=e=>{e.preventDefault();lost=true;if(active)show(active,false)}
  canvas.onwebglcontextrestored=()=>{lost=false;if(active)show(active,false)}
  svg.addEventListener('pointerdown',e=>{
    if (!active || e.button!==0 || !e.isPrimary || e.target.closest('[data-tap]')) return
    const movable=active.handle && e.target===grip
    settle()
    drag={x:e.clientX,y:e.clientY,yaw,pitch,id:e.pointerId}
    if(movable) {
      // 把桌面横轴投到屏幕，旋转视角后依然沿桌面移动。
      const {start,end,ids}=active.handle
      const screen=p=>{
        const [x,y]=project(p)
        return new DOMPoint(x,y).matrixTransform(svg.getScreenCTM())
      }
      const a=screen(start),b=screen(end)
      drag.slide={dx:b.x-a.x,dy:b.y-a.y,axis:end[0]-start[0],ids:new Set(ids),t:0}
    }
    svg.setPointerCapture(e.pointerId)
  })
  svg.addEventListener('pointermove',e=>{
    if (!drag || drag.id!==e.pointerId) return
    if(drag.slide) {
      const slide=drag.slide,{dx,dy,ids,axis}=slide
      const d=(e.clientX-drag.x)*dx+(e.clientY-drag.y)*dy
      slide.t=limit(d/Math.max(16,dx*dx+dy*dy),0,1)
      nodes=active.nodes.map(n=>ids.has(n.id)?{...n,p:[n.p[0]+axis*slide.t,n.p[1],n.p[2]]}:n)
      paint()
      return
    }
    const k=2*Math.PI/Math.max(300,svg.clientWidth*.87)
    yaw=drag.yaw-(e.clientX-drag.x)*k
    pitch=limit(drag.pitch+(e.clientY-drag.y)*k,-1.47,1.47)
    paint()
  })
  svg.addEventListener('pointerup',e=>{
    if(!drag?.slide||drag.id!==e.pointerId) return
    const select=drag.slide.t>=.5 || Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5
    drag=null
    if(select) svg.dispatchEvent(new CustomEvent('spatial-select',{detail:active.handle.choice}))
    else { nodes=active.nodes;paint() }
  })
  svg.addEventListener('lostpointercapture',()=>{
    if(drag?.slide) { nodes=active.nodes;paint() }
    drag=null
  })
  svg.addEventListener('dblclick',()=>{if(active) reset()})
  svg.addEventListener('keydown',e=>{
    if(!active||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home'].includes(e.key)) return
    settle()
    if(e.key==='Home') reset()
    else {
      if(e.key==='ArrowLeft'||e.key==='ArrowRight') yaw+=(e.key==='ArrowRight'?-.22:.22)
      else pitch=limit(pitch+(e.key==='ArrowUp' ? 0.15:-.15),-1.47,1.47)
      paint()
    }
    e.preventDefault()
    e.stopPropagation()
  })
  hide()
  return {show,hide}
}
