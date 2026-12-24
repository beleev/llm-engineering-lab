// 每次按当前选择重建确定的画面。后退或跳幕从同一份选择还原画面，不会重复执行操作。
export function frame(action, title, why, picture, result, proof, options = {}) {
  return { action, title, why, picture, result, proof, ...options }
}

// 讲解随分镜一起重算，表格中的数字直接来自本次选择。
export const note = (title, body, caption, rows, explain) => ({ title, body, caption, rows, explain })

export const choose = (key, label, ...items) => ({ key, label, items })

export function sequence(plan, story, choices) {
  return story(choices).flatMap((act, i) => act.map((item, j) => ({
    ...item, act: i+1, part: j+1,
    name: item.actTitle ?? plan.acts[i][0], labs: plan.acts[i][1],
  })))
}
