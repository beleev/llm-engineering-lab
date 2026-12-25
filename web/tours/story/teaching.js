import { frame } from './frames.js'

// 主视图与计算特写都保留相同的阅读位置。
export function lesson(action,title,why,world,result,proof,options) {
  return frame(action,title,why,world.words,result,proof,{...options,world})
}

export function closeup(action,title,why,world,result,note,proof) {
  return {action,title,why,world,picture:world.words,result,note,proof}
}
