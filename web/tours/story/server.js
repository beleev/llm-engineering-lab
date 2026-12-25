import { shared } from '../calculations.js'

export const promptA = [...'帮我把书旁的灯调','暗']
export const promptD = [...'帮我把书旁的灯调','亮']
const lengths = [promptA.length,5,7,promptD.length]

// 页表存物理页号。释放一条序列后仍有其他读者的页不能分给新请求。
export function pool(size) {
  const tables = new Map()
  function free() {
    const used = new Set([...tables.values()].flat())
    return Array.from({length:32/size},(_,i)=>i).filter(p=>!used.has(p))
  }
  function add(id,reuse=0) {
    const prefix = tables.get(0)?.slice(0,reuse/size) ?? []
    const pages = free(), need = Math.ceil(lengths[id]/size)-prefix.length
    if (pages.length<need) return false
    tables.set(id,prefix.concat(pages.slice(0,need)))
    return true
  }
  return {tables, free, add}
}

export function admission(size, release=false, arrive=false, match=0) {
  const {tables,free,add} = pool(size)
  for (const id of [0,1,2]) add(id)
  if (release) tables.delete(1)
  const before = free().length*size
  const ok = arrive && add(3,match)
  const need = Math.ceil((promptD.length-match)/size)*size
  const slots = Array.from({length:32},()=>({owners:[]}))
  for (const [id,pages] of tables) {
    pages.forEach((page,i)=>{
      for (let j=0; j<size; j++) {
        const slot=slots[page*size+j]
        slot.owners.push(id)
        slot.filled=i*size+j<lengths[id]
      }
    })
  }
  return {size,slots,tables,need,before,ok,left:free().length*size}
}

export function reusable(size,scenario) {
  if (scenario===2) return 0 // 不同授权范围
  const tokens=scenario===1 ? ['请',...promptD.slice(1)] : promptD
  return shared(promptA,tokens,size)
}

// 两段固定到达记录。第一段只测入场时机，首轮计算可容纳当轮的所有输入。
// 每条请求的输出都能放进已分的尾页，收齐后再释放，首字在获准的这一轮末尾返回。
export function replay(size,match=0) {
  const {tables,add}=pool(size)
  const requests=[4,1,2,4].map((duration,id)=>({id,duration,start:id===3?1:0}))
  for (let tick=0; requests.some(r=>r.first==null); tick++) {
    const fixed=size===16
    if (fixed && requests.some(r=>r.end>tick)) continue
    for (const r of requests) if (r.end<=tick) tables.delete(r.id)
    for (const r of requests) {
      if (r.start>tick || r.first!=null) continue
      if (!add(r.id,r.id===3?match:0)) break
      r.first=tick-r.start+1
      r.end=tick+r.duration
    }
  }
  return requests.map(r=>r.first)
}

// 第二段只测字间隔。长输入有 12 格，每轮最多处理 4 格，短回答还需 4 次解码。
export function schedule(chunk) {
  const timeline=[]
  let read=0, written=0, last=0, gap=0
  while (read<12 || written<4) {
    const n=Math.min(chunk,12-read)
    read+=n
    const write=n<4 && written<4
    if (write) {
      written++
      gap=Math.max(gap,timeline.length+1-last)
      last=timeline.length+1
    }
    timeline.push({n,write})
  }
  return {timeline,gap}
}
