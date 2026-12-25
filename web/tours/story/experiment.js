import { note } from './frames.js'
import { lesson,closeup } from './teaching.js'

// 主图、随读讲解和深入原理共用同一组实算数据。近景沿用章节位置。
export function experiment(action,title,why,world,result,explain,
  [heading,body,caption,rows],options={}) {
  return lesson(action,title,why,world,result,explain,{
    note:note(heading,body,caption,rows,explain),trace:rows,...options,
  })
}
export function detail(action,title,why,world,result,explain,[heading,body,caption,rows]) {
  return {...closeup(action,title,why,world,result,note(heading,body,caption,rows,explain),explain),trace:rows}
}
