import assert from 'node:assert/strict'
import { basicTour, episodeRoute } from '../src/data/episodes.js'
import { renderTour } from '../plugins/tours.js'
import { trainingSources } from '../plugins/training.js'
import { lessons } from '../tours/basic/main.js'
import { guide, greedySteps, progressMap } from '../tours/basic/guide.js'
import { cellInfo, multiplications } from '../tours/basic/matrices.js'
import { first, round } from '../tours/basic/figures.js'
import { matrices, startMatrix, tensorTable } from '../tours/basic/tensors.js'
import { diagram } from '../tours/basic/map.js'
import { mergeExamples, stackProbe, recoverAttention, normCheck, overwrittenUpdate,
  headContributions, updateComparison, trial } from '../tours/basic/experiments.js'
import { generate } from '../tours/basic/optim.js'
import { forward, difference, distribution, sum, sample, targets } from '../tours/basic/model.js'

const close = (a,b,eps=1e-10) => assert(Math.abs(a-b)<eps,`${a} vs ${b}`)
const sources = trainingSources()
assert.deepEqual(Object.keys(lessons),basicTour.scenes.map(s=>s.id))
assert.deepEqual(Object.keys(guide),Object.keys(lessons))
assert.deepEqual(Object.values(guide).map(steps=>steps.length),[1,4,30,10,15])
assert.deepEqual(basicTour.scenes.filter(s=>s.entry).map(s=>s.chapter),
  ['basic-data','basic-forward','basic-backward','basic-optim-sample'])
for (const scene of basicTour.scenes) {
  assert.deepEqual(episodeRoute(basicTour,scene,2).query,{episode:'basic',scene:scene.id,step:2})
  let lastId=0
  for (const step of guide[scene.id]) {
    assert(step.id>lastId && lessons[scene.id][step.lab-1])
    lastId=step.id
    assert(step.action && step.title && step.hint && step.result)
    const rail=progressMap(step.node,scene.id)
    if (scene.id!=='overview') assert.match(rail,/aria-current="step"/)
    const [lo,hi]=step.slider??[0,0]
    for (let n=lo;n<=hi;n++){
      const result=typeof step.result==='function'?step.result(n):step.result
      const svg=step.draw(n)
      assert.match(svg,/<text/)
      assert.doesNotMatch(rail+svg+result+(step.calc?.(n)??''),/<button|<input|<select|NaN|undefined|Infinity/)
    }
  }
  for (const [index,step] of lessons[scene.id].entries()) {
    for (const [detail,page] of (step.pages ?? [step]).entries()) {
      assert(page.title && page.hint && page.note && sources[page.source].code)
      const map=diagram(scene.id,index+1,{detail})
      assert.doesNotMatch(map,/undefined/)
      for (const [,target,n] of map.matchAll(/data-dest="(\w+)" data-at="(\d+)"/g)) assert(lessons[target][n-1])
      for (let i=0;i<4;i++) for (let d=0;d<3;d++) {
        assert.doesNotMatch(step.render({i,d,detail}).join(''),/NaN|undefined|Infinity/)
      }
    }
  }
}
// Three.js 使用 XHTML 命名空间创建元素。它不会发出 HTTP 请求。
assert.doesNotMatch(renderTour(basicTour).replaceAll('http://www.w3.org/1999/xhtml',''),/<script[^>]*src=|<link |https?:\/\//i)

// 每一个可选的结果格都应从屏幕上对应的行、列、缩放和偏置算出。
for (const matrix of Object.values(multiplications)) {
  assert.equal(matrix.a[0].length,matrix.b.length)
  assert.equal(matrix.a.length,matrix.out.length)
  assert.equal(matrix.b[0].length,matrix.out[0].length)
  for (const [i,row] of matrix.out.entries()) for (const [j,z] of row.entries()) {
    const {parts}=cellInfo(matrix,i,j)
    close(sum(parts)/(matrix.divisor??1)+(matrix.bias?.[j]??0),z)
  }
}
const {w,f,b} = first
assert.deepEqual(f.ids,[1,0,2,2])
assert.deepEqual(targets,[0,2,2,3])
assert.deepEqual(f.probs[2],forward(w,'help').probs[2])
assert.notDeepEqual(forward(w,'hell',false).probs[2],forward(w,'help',false).probs[2])
for (let i=0;i<f.ids.length;i++) {
  close(sum(f.attn[i]),1)
  close(sum(f.probs[i]),1)
  close(sum(b.ds[i]),0)
  for (let j=i+1;j<f.ids.length;j++) {
    close(f.attn[i][j],0)
    close(b.dScore[i][j],0)
  }
}
close(b.grads.tok[2][0],b.dx[2][0]+b.dx[3][0])
assert.equal(startMatrix.length,lessons.forward.length)
for (const [index,[,axis,table]] of matrices.entries()) {
  assert.equal(table.length,4)
  assert(table.every(row=>row.length===({D:3,H:6,T:4,V:6})[axis]))
  assert.doesNotMatch(tensorTable(index,2),/NaN|undefined|Infinity/)
}
const merges=mergeExamples()
assert.deepEqual(merges.map(step=>step.pieces.length),[10,8,6,4,2])
for (const step of merges) assert.equal(step.pieces.map(p=>p.label).join(''),'hellohello')
assert.deepEqual(stackProbe('hell',1,4).logits,f.logits)
assert.deepEqual(stackProbe('hell',1,2).logits[3],stackProbe('hpll',1,2).logits[3])
assert.notDeepEqual(stackProbe('hell',2,2).logits[3],stackProbe('hpll',2,2).logits[3])
for (let i=0;i<4;i++) {
  assert.equal(recoverAttention(i,1).grad,null)
  assert.deepEqual(recoverAttention(i,2).grad,b.dScore[i])
  assert.deepEqual(recoverAttention(i,0).grad,b.dScore[i])
  for (let j=0;j<3;j++) {
    const {correct,numeric}=normCheck(i,j)
    close(correct,numeric,1e-7)
    close(sum(b.paths.map(path=>path[i][j])),b.combined[i][j])
    close(b.mlp[i][j]+b.dBlock[i][j],b.dh[i][j])
    close(sum(headContributions(3,j)),b.grads.head[j][3])
  }
}
assert(Math.abs(normCheck(2,0).direct-normCheck(2,0).numeric)>.1)
assert(overwrittenUpdate().loss<round(1).loss)
const [big,small]=updateComparison()
assert(Math.abs(big.sgd/small.sgd)>200)
close(Math.abs(big.adam/small.adam),1,1e-5)
close(trial(0)[20].loss,round(20).loss)
for (const mode of [1,2,3]) assert(Math.abs(trial(mode)[20].loss-trial(0)[20].loss)>.01)
close(trial(3)[20].lr,.004)

let count=0
for (const [key,weight] of Object.entries(w)) {
  weight.forEach((row,i)=>row.forEach((_,j)=>{
    close(b.grads[key][i][j],difference(w,key,i,j).numeric,1e-6)
    count++
  }))
}
assert.equal(count,138)
assert(round(1).loss<first.loss && round(1).f.probs[3][3]<first.f.probs[3][3])
assert(round(20).loss<round(1).loss)
const final=round(20).w
const writes=greedySteps(final)
assert.deepEqual(writes.map(({prefix})=>prefix),['h','he','hel','hell'])
assert.equal(writes.map(({next})=>next).join(''),'ello')
for (const {best,probs} of writes) close(probs[best],Math.max(...probs))
const cold=distribution(final,'hell',.5)
const hot=distribution(final,'hell',2)
assert(cold[3]>hot[3])
assert.equal(distribution(final,'hell',1,3).filter(p=>p>0).length,3)
assert.equal(sample([0,0,1,0,0,0],0),'l')
let word='h'
for (let i=0;i<4;i++) word=generate({word},.5)
assert.equal(word,'hello')
console.log(`第一阶段 60 步图解与矩阵逐格检查通过，覆盖 ${count} 个参数的数值梯度。`)
