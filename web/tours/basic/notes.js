// 主线每一页只解释当前画面。插图、算例和自由实验取自相同的训练快照。
import { first, round, fmt, percent } from './figures.js'
import { encode, vocab, text, difference } from './model.js'

const { w, f, b } = first
const updated = round(1)
const p = f.probs[3][3]
const g = b.grads.tok[2][0]
const check = difference(w, 'tok', 2, 0).numeric
const word = text.slice(0, -1)
const note = (title, body, caption, rows, explain, highlight) => ({ title, body, caption, rows, explain, highlight })

export const notes = {
  alphabet: note('给每个字母一个编号',
    '先把问题缩小。假设键盘上只有六个字母，模型每次只能按一个键。把 hell 递给模型，它会给这六个键各打一个分。',
    '这台模型的词表', [['字母', ...vocab], ['编号', ...encode(vocab)]],
    '分词器负责把字母换成编号。于是 hell 变成了 1、0、2、2。两个 l 用同一个编号，模型还得靠位置分清它们。\n这些编号只用来查表。编号大，和被选中的机会大小无关。', 2),

  labels: note('答案就藏在原文里',
    '把 hello 抄成两行。第一行去掉最后的 o，第二行去掉开头的 h。上下对齐，每一列下方的字母就是上方那个位置要预测的答案。',
    '输入和监督标签错开一格', [['输入', ...word], ['答案', ...text.slice(1)]],
    '训练时，模型一次读入上面四格，但每个位置只能看到自己和左边。第一个 h 看不到 e，最后一个 l 能看到完整的 hell。\n这道遮住未来的屏障叫因果掩码。', 3),

  position: note('同一行字母表，两种位置',
    '模型先用字母编号查出一排数，这叫词嵌入。两处 l 都取第 2 号，所以得到完全相同的三个数。接下来，各自再加一排和位置有关的数。',
    '只看每排的第一个数', [2,3].map(i => ['第 ' + (i+1) + ' 格', fmt(w.tok[2][0]) + ' + ' + fmt(w.pos[i][0]) + ' ≈ ' + fmt(f.x[i][0])]),
    '这一加，两个 l 就能发出不同的问题。下一步只跟着第四格，看它要从前面的字母里找什么。'),

  merge: note('两条路径，共用一个参数',
    '把两处 l 想成共用一个旋钮。只要拧一下，两处输入都会变。为了知道总影响，要把沿两条路径传回来的梯度加起来。',
    '核对第一个参数的梯度', [
      ['合计', fmt(b.dx[2][0]) + ' + ' + fmt(b.dx[3][0]) + ' ≈ ' + fmt(g)],
      ['数值校验', fmt(check, 5)],
    ],
    '校验时，分别把参数加减一个很小的量，重新算两次损失。用损失之差除以参数之差，结果应当接近反向传播算出的梯度。'),

  average: note('平均进步，单题可能退步',
    '这四道题共享一套参数。给 h 配上 e 和给 hell 配上 o，对同一个参数的调整要求可能相反。更新时采用四道题合起来的梯度。',
    '同一次更新的两张成绩单', [
      ['平均损失', fmt(first.loss) + ' → ' + fmt(updated.loss)],
      ['末题损失', fmt(-Math.log(p)) + ' → ' + fmt(-Math.log(updated.f.probs[3][3]))],
    ],
    '只看最后一题会误判这次更新。先看整体目标，再拉长时间看单题走势，才能知道模型有没有逐渐学会这个单词。'),
}

export function checkpoint(count, snapshot) {
  return note('把训练停在这一刻',
    '每次训练都做完四道题，算一次梯度，再更新一遍参数。图上的每个点都保存了当时的模型。换一个练习次数，接下来写字的就是那一版。',
    '当前选中第 ' + count + ' 次练习', [
      ['平均损失', fmt(snapshot.loss)], ['末题 P(o)', percent(snapshot.f.probs[3][3])],
    ],
    '接下来不再告诉模型正确答案，也不更新参数。它得从 h 开始，拿自己写出的字母继续往下猜。试着比较练习 1 次、5 次和 20 次的结果。')
}

export function generation({ prefix, next, probs, best }, index) {
  const runnerUp = Math.max(...probs.filter((_, j) => j !== best))
  const out = prefix + next
  const [title, body, explain] = [
    ['只选概率最高的字母', '输入只剩一个 h。模型给六个候选字母分配概率，选出排第一的那个。每一步都直接选第一名，叫贪心生成。',
      '排在第一只说明它比其余候选更可能。哪怕概率不到一半，只要没有其他字母超过它，它也会被选中。'],
    ['把上一步的选择写回去', '现在的输入是 ' + prefix + '。后一个字母来自模型自己的上一次预测。输入变了，每个候选字母的概率也要重新计算。',
      '这种不断把输出接到输入末尾的方式叫自回归生成。此时只做前向计算，变化的是上下文，模型参数保持固定。'],
    ['为什么会连写两个 l？', '同一个字母可以被多次选中。模型看到了不同长度的前文，所以即使上一步写过 l，这一步仍然要重新比较六个候选。',
      '训练时每次都给正确的前文。生成时如果前面选错，后面的题目也会跟着变。这就是为什么单看一道题的表现不够。'],
    ['写完了，算学会了吗？', '从 h 到 ' + out + '，模型连续做了四次选择。这次练习只检查它能否复现训练时见过的单词。',
      out === text ? '换一个没练过的单词，还需要单独测试。想比较练习次数的影响，可以在目录里回到第六幕，换一个时刻再试一次。'
        : '逐字对照 hello，找到第一个写错的位置。此后的输入已经偏离训练时的前文，即使最后一题单独练好了，也未必能写对。'],
  ][index]
  return note(title, body, '读到 ' + prefix + ' 时，谁排在前两位？', [
    ['第一名', next + '　  ' + percent(probs[best])],
    ['第二名', vocab[probs.findIndex((v, j) => j !== best && v === runnerUp)] + '　  ' + percent(runnerUp)],
  ], explain)
}
