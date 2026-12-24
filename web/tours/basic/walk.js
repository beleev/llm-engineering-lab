// 图内光标与读者明确选定的条件分开。翻过一个对照不会改变后续算例。
export function walkthrough({choice,dial},choices,previews) {
  if(!choice&&!dial) return
  const key=(choice??dial).key
  let stops,selected,order
  if(dial) {
    selected=dial.value
    // 拖到两个停靠点之间，后退时仍回到实际停下的那个值。
    stops=dial.stops.map((stop,i)=>i===dial.index?{...stop,value:selected}:stop)
  } else {
    const first=choice.initial??0
    selected=choices[key]??first
    order=choice.order??choice.items.map((_,i)=>(i+first)%choice.items.length)
    stops=order.map(i=>({value:i,label:choice.actions?.[i]??choice.items[i]}))
  }
  // 只记对照顺序。回头改变可见窗口后，原份额必须从新窗口重新读取。
  const start=choice?.order&&choices[key]==null ? 0 : stops.findIndex(stop=>stop.value===selected)
  const index=previews[key]??start
  const {value}=stops[index]
  return {key,value,order,preview:value!==selected,index,total:stops.length,next:stops[index+1],prev:stops[index-1]}
}
