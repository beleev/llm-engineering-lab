import { frame } from './frames.js'
import { blue,ink,white,box,label } from './art.js'

// 故事里的道具仍能直接点。下方固定一行读图提示，后半句随本次实验重算。
export function diagram(picture,read,outcome,color=blue) {
  return '<g transform="translate(48 0) scale(.854)">'+picture+'</g>'+
    '<g data-description="">'+box(9,249,642,39,white,11,'#c8daee',1)+
    label(170,268,read,ink,303,20)+label(332,268,'→',color,28,23)+
    label(494,268,outcome,color,289,20)+'</g>'
}

// 有些页直接画出立体计算，其余页从故事图推进到局部算例。两者共用章节和阅读位置。
export function lesson(action,title,why,view,result,proof,options) {
  const world=typeof view==='string'?{}:{world:view}
  return frame(action,title,why,view.words??view,result,proof,{...options,...world})
}

export function closeup(action,title,why,world,result,note,proof) {
  return {action,title,why,world,picture:world.words,result,note,proof}
}
