import { progressMap } from './guide.js'
import { cellInfo,stackedProduct } from './matrices.js'
import { fmt } from './figures.js'

const $=id=>document.getElementById(id)
const names={overview:'第一阶段总览',data:'准备数据',forward:'Transformer 前向计算',backward:'反向传播',optim:'更新与生成'}

// 矩阵可以从右边的结果格反查左边的一行和中间的一列。键盘使用方向键选格。
export function createBook(sequence,go,openLab,session){
  const index=$('directoryPanel'),calc=$('arithmetic')
  const sketch=$('sketch'),control=$('control'),counter=$('counter')
  const selections=session?(session.drawing??=new Map()):new Map()
  let current,state
  const narrow=window.matchMedia('(max-width:520px)')
  narrow.addEventListener('change',()=>{if($('guide').dataset.mode==='lab' && (current?.page.matrix||current?.page.compact))render()})
  const phases=sequence.filter(s=>s.number===1)
  $('directory').onclick=()=>{
    $('chapters').innerHTML=phases.map(({scene})=>{
      const items=sequence.map((item,j)=>item.scene===scene?
        `<button data-index="${j}" ${item===current?'aria-current="step"':''}><small>${item.number}</small>${item.page.action}</button>`:'').join('')
      return `<details ${scene===current.scene && $('guide').dataset.mode!=='story'?'open':''}><summary>${scene.no}　${names[scene.id]}</summary><div>${items}</div></details>`
    }).join('')
    index.showModal()
    index.scrollTop=0
  }
  $('chapters').onclick=event=>{
    const link=event.target.closest('[data-index]')
    if(link) {
      index.close()
      go(Number(link.dataset.index))
      $('next').focus({preventScroll:true})
    }
  }
  $('browse').onclick=$('tryLab').onclick=()=>{
    if(index.open) index.close()
    if($('guide').dataset.mode==='story') return openLab('overview',1)
    if(calc.open) calc.close()
    const kind=[1,2,3].indexOf(Math.round((current.page.id-3)*10))
    const options=current.scene.id==='forward'&&kind>=0?{i:state.row,kind}:null
    openLab(current.scene.id,current.page.lab,options)
  }
  $('calc').onclick=()=>{
    const {page}=current
    $('numTitle').textContent=page.matrix?`${page.matrix.label} · 选中格的计算`:page.title
    $('numHint').textContent=page.matrix?
      `当前选中第 ${state.row+1} 行、第 ${state.col+1} 列。上表展示这格的每一对乘积，下表展示结果矩阵。`:
      page.hint
    $('working').innerHTML=page.calc(state.value,state)
    calc.showModal()
    calc.scrollTop=0
  }
  function render(){
    const {page}=current
    const value=state.value
    const compact=narrow.matches&&(page.matrix||page.compact)
    sketch.setAttribute('viewBox',compact?'0 0 410 364':'0 0 660 290')
    sketch.innerHTML=compact?(page.compact?page.compact():stackedProduct(page.matrix,state)):page.draw(value,state)
    $('takeaway').innerHTML=typeof page.result==='function'?page.result(value):page.result
    if(page.matrix){
      const {row,col,value}=cellInfo(page.matrix,state.row,state.col)
      $('cellReadout').textContent=`第 ${row+1} 行 × 第 ${col+1} 列　→　${fmt(value)}`
      const m=page.matrix
      if(row!==m.row||col!==m.col){
        const first=['h₁','e₂','l₃','l₄'][row]
        const which=m.columns?.[col]??('第 '+(col+1)+' 列')
        $('why').textContent=`现在看 ${first}。把「${m.left}」的第 ${row+1} 行与「${m.middle}」的第 ${col+1} 列逐项相乘后求和${m.divisor?'，再除以 √3':''}。`
        $('takeaway').textContent=`${first} 在「${m.label}」中对应 ${which} 的结果为 ${fmt(value)}。换一格试试，或展开计算看每一项。`
      } else $('why').textContent=page.hint
    }
  }
  function select(row,col,focus){
    state.row=row
    state.col=col
    render()
    if(focus)sketch.querySelector('[aria-pressed="true"]').focus({preventScroll:true})
  }
  sketch.addEventListener('click',e=>{
    const cell=e.target.closest('[data-cell]')
    if(!cell)return
    const [row,col]=cell.dataset.cell.split(',').map(Number)
    select(row,col,e.detail===0)
  })
  sketch.addEventListener('keydown',e=>{
    if ($('guide').dataset.mode==='story') return
    const {matrix}=current.page
    if(!matrix)return
    const delta={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key]
    if(!delta)return
    e.preventDefault()
    e.stopPropagation()
    const clamp=(i,n)=>Math.min(n-1,Math.max(i,0))
    select(clamp(state.row+delta[0],matrix.out.length),clamp(state.col+delta[1],matrix.out[0].length),true)
  })
  function widgets(page){
    control.innerHTML=''
    sketch.onpointerdown=sketch.onpointermove=null
    sketch.classList.toggle('draggable',page.id===1.1&&current.scene.id==='backward')
    if(page.matrix){
      control.innerHTML='<span>可点选结果格</span><output id="cellReadout" aria-live="polite"></output>'
    }
    if(!page.slider)return
    const [min,max,,lo,hi,desc]=page.slider
    control.innerHTML=`<span>${lo}</span><input type="range" min="${min}" max="${max}" value="${state.value}" aria-label="${desc}"><span>${hi}</span>`
    const dial=control.querySelector('input')
    dial.oninput=()=>{state.value=Number(dial.value);render()}
    if(sketch.classList.contains('draggable')){
      function drag(e){
        const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(sketch.getScreenCTM().inverse())
        dial.value=Math.round((point.x-340)/4.1)
        dial.oninput()
      }
      sketch.onpointerdown=e=>{sketch.setPointerCapture(e.pointerId);drag(e)}
      sketch.onpointermove=e=>{if(sketch.hasPointerCapture(e.pointerId))drag(e)}
    }
  }
  return position=>{
    current=sequence[position]
    const {scene,page,number,count}=current
    const next=sequence[position+1]
    const id=scene.id+'/'+page.id
    if(!selections.has(id))selections.set(id,{value:page.slider?.[2],row:page.matrix?.row,col:page.matrix?.col})
    state=selections.get(id)
    if(current.preset!=null) {
      state.value=current.preset
      delete current.preset
    }
    $('guide').dataset.scene=scene.id
    $('guide').dataset.node=page.node
    $('guide').classList.toggle('night',!next||position===0)
    $('guide').classList.toggle('product-view',!!(page.matrix||page.compact))
    $('chapter').textContent=scene.no+'　'+names[scene.id]
    $('rail').innerHTML=scene.id==='overview'?'':progressMap(page.node,scene.id)
    counter.textContent=count===1?'单层 · 单头':`${number} / ${count}`
    const track=document.querySelector('.track')
    track.setAttribute('aria-valuenow',number)
    track.setAttribute('aria-valuemax',count)
    track.firstElementChild.style.width=(100*number/count)+'%'
    $('crumb').textContent=page.action
    $('question').textContent=page.title
    $('why').textContent=page.hint
    $('calc').hidden=!page.calc
    $('prev').disabled=!position
    $('coming').textContent=next?next.page.action:'第一阶段完成'
    $('next').textContent=next?'下一步 →':'再走一遍 ↺'
    sketch.setAttribute('role',page.matrix?'group':'img')
    sketch.setAttribute('aria-label',page.title)
    widgets(page)
    render()
    if(!position&&$('prev').matches(':focus'))$('next').focus({preventScroll:true})
    window.scrollTo(0,0)
  }
}
