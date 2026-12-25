// 图内光标与读者明确选定的条件分开。翻过一个对照不会改变后续算例。
export function walkthrough({choice,dial,closeups,act,part},choices,previews,paths={}) {
  if(!choice&&!dial&&!closeups) return
  const key=choice?.key??dial?.key??('detail-'+act+'-'+part)
  let stops,selected,order
  if(dial) {
    selected=dial.value
    // 拖到两个停靠点之间，后退时仍回到实际停下的那个值。
    stops=dial.stops.map((stop,i)=>i===dial.index?{...stop,value:selected}:stop)
  } else if(choice) {
    const first=choice.initial??0
    selected=choice.pending?-1:(choices[key]??first)
    order=choice.order??choice.items.map((_,i)=>(i+first)%choice.items.length)
    stops=order.map(i=>({value:i,label:choice.actions?.[i]??choice.items[i]}))
    // 断线恢复页的起点是尚未选择策略。回退时也能回到日志未知的状态。
    if('pending' in choice) stops.unshift({value:-1})
  } else {
    selected=0
    stops=[{value:selected}]
  }
  if(closeups) stops=stops.flatMap(stop=>stop.value===-1?[stop]:[
    stop,...closeups.map(({action},focus)=>({value:stop.value,label:action,focus})),
  ])
  // 只记对照顺序。回头改变可见窗口后，原份额必须从新窗口重新读取。
  const start=choice?.order&&choices[key]==null ? 0 : stops.findIndex(stop=>stop.value===selected)
  // 手动点到后面的条件时，未走完的对照排在它后面。状态里只保存序号，
  // 画面、公式和下一步提示仍从本次计算中读，避免把旧数值带到新的条件。
  const path=paths[key]??stops.map((_,i)=>i)
  stops=path.map(i=>stops[i])
  const index=previews[key]??start
  const {value,focus}=stops[index]
  return {key,value,order,focus,path,stops,preview:value!==selected,index,total:stops.length,next:stops[index+1],prev:stops[index-1]}
}

// 保留已走过的顺序，将点中的条件及其计算特写移到队首，不丢弃中间的步骤。
export function pickStop(walk,value) {
  const {path,stops,index}=walk
  const target=stops.findIndex(s=>s.value===value && s.focus==null)
  if(target<=index) return {path,index:target}
  const before=path.slice(0,index+1), group=[], rest=[]
  for(let i=index+1;i<path.length;i++) {
    if(stops[i].value===value) group.push(path[i])
    else rest.push(path[i])
  }
  return {path:[...before,...group,...rest],index:before.length}
}
