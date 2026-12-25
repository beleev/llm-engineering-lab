import assert from 'node:assert/strict'
import { basicTour,stageTours } from '../src/data/episodes.js'
import { adapterSample, lossAt } from '../tours/story/alignment.js'
import { walkthrough,pickStop } from '../tours/basic/walk.js'
import { guide } from '../tours/basic/guide.js'
import { pages,trialFor } from '../tours/course/player.js'
import { atlas } from '../tours/story/atlas.js'
import { sequence } from '../tours/story/frames.js'
import { readingAt, readingByAct, storyBlocks, chapterBlocks } from '../src/data/tourReading.js'
import { admission,pool,replay,reusable,schedule } from '../tours/story/server.js'
import { kvBytes,kvHeads } from '../tours/calculations.js'
import { matchInfo } from '../tours/basic/spatial-views.js'
import { sharedLoss,scoreLoss,pairUpdate } from '../tours/basic/loss-views.js'
import { adamStep,probeScore,probeKV,probeMask,moveShare,windowRun } from '../tours/story/basic.js'
import { first,maxIndex } from '../tours/basic/figures.js'
import { rate,vocab } from '../tours/basic/model.js'
import { selectLogs } from '../tours/story/models.js'
import { readClues,streamAttention } from '../tours/story/attention.js'
import { locateBook } from '../tours/story/workbench.js'
import { combine,gatherCost,restore,memorySizes,moments } from '../tours/story/train.js'
import { preference,firstUpdate,advantages } from '../tours/story/finetune.js'
import { reduceRounds } from '../tours/story/parallel.js'
import { clippedTerm } from '../tours/story/alignment.js'
import { verifyGreedy } from '../tours/story/paging.js'
import { recover,runCommand,guardedWrite,replayLevels } from '../tours/story/recovery.js'

function checkView(f,key) {
  assert(f.action && f.title && f.why && f.picture.includes('<text') && f.result && f.proof,key)
  assert.doesNotMatch(JSON.stringify(f),/NaN|undefined|Infinity|<script|data-pick/,key)
  assert(f.world,key+' 缺少三维计算场景')
  const nodes=f.world.nodes
  assert.equal(new Set(nodes.map(n=>n.id)).size,nodes.length,key+' 重复三维物体')
  assert(nodes.every(n=>[...n.p,...(n.end??[]),...n.size,...(n.grid?.flat()??[]),...(n.via?.flat()??[]),...(n.third??[])].every(Number.isFinite)),key+' 无效三维坐标')
  assert(nodes.every(n=>n.size.every(v=>v>0)),key+' 物体没有体积')
  for(const [,name] of f.picture.matchAll(/data-follow="([^"]+)"/g)) {
    assert(nodes.some(n=>n.id===name),key+' 标注没有对应物体 '+name)
  }
  if(f.world.handle) {
    assert(f.world.handle.ids.every(id=>nodes.some(n=>n.id===id)),key+' 拖动的物体不在场景内')
    assert(f.choice.items[f.world.handle.choice],key+' 拖动没有对应的选项')
  }
  assert(f.note?.title && f.note.body && f.note.caption && f.note.explain && f.note.rows.length, key+' 缺少本步讲解')
  assert(f.note.rows.every(row=>row.length === f.note.rows[0].length), key+' 算例列数不一致')
  assert.notEqual(f.note.body,f.why,key+' 讲解重复操作提示')
  assert.notEqual(f.note.explain,f.result,key+' 讲解重复图下结论')
  assert.match(f.picture,/data-description/,key+' 缺少图内解读')
}

const tours=[basicTour,...stageTours]
let count=0,branches=0,choices=0
const coverage=[0,0,0]
for (const [i,tour] of tours.entries()) {
  const {id}=tour, plan=atlas[id], {default:story}=await import(`../tours/story/${id}.js`)
  const tech=tour.course?pages(tour,(await import(`../tours/course/${id}.js`)).default):[]
  const { default:{ pages:articles } }=await import(`../src/data/topics/${id}.js`)
  const manual=new Set(['attention','position','blocks','moe','diffusion'])
  const checkReading = slide => {
    const focus = readingAt(id, slide)
    const article = articles[slide.chapter]
    if (slide.act) {
      assert(readingByAct[id][slide.act-1][slide.part-1] != null, slide.chapter+' 缺少分步阅读')
    }
    if (focus.point) assert(article?.points[focus.point-1]?.body, slide.chapter+' 找不到正文要点 '+focus.point)
    else assert(article?.tldr || manual.has(slide.chapter), slide.chapter+' 找不到导读')
  }
  for (const scene of tour.scenes.filter(s=>s.entry)) {
    const steps = tour.course ? tech.filter(s => s.scene === scene).map(s => s.step) : guide[scene.id].map(p => p.id)
    const article = manual.has(scene.chapter) ? { tldr:scene.chapter } : articles[scene.chapter]
    const slides = steps.map(step=>({ chapter:scene.chapter, step }))
    const blocks = chapterBlocks(id, slides, article)
    for (const slide of slides) {
      checkReading(slide)
      assert(blocks[readingAt(id, slide).point].step != null, scene.chapter+' 无法从正文返回实验')
    }
  }
  const main=[...new Set(plan.acts.map(([,labs])=>labs[0]))]
  const deep=plan.acts.flatMap(([,labs])=>labs.slice(1))
  const side=plan.branches.flatMap(([title,ids,end])=>{assert(title && end && ids.length);return ids})
  const expected=tour.scenes.filter(s=>s.entry).map(s=>s.id).sort()
  assert.deepEqual([...main,...deep,...side].sort(),expected,id+' 技术章节遗漏或重复')
  assert.deepEqual(Object.keys(plan.topics).sort(),expected)
  assert.equal(plan.next?.[0],tours[i+1]?.id)
  coverage[0]+=main.length
  coverage[1]+=deep.length
  coverage[2]+=side.length
  count+=plan.acts.length
  branches+=plan.branches.length

  const walk=state=>{
    const frames=sequence(plan,story,state)
    assert.equal(new Set(frames.map(f=>f.act)).size,plan.acts.length)
    for (const f of frames) {
      const key=id+' / '+f.act+' / '+f.part
      checkView(f,key)
      for(const detail of f.closeups??[]) {
        assert(detail.world,key+' 缺少计算特写')
        checkView(detail,key+' / '+detail.action)
      }
      for (const [lab,step] of Object.entries(f.labSteps??{})) {
        assert(f.labs.includes(lab) && tech.some(p=>p.scene.id===lab && p.step===step), key+' 无效深入入口 '+lab)
      }
      const scene=f.labs[0],step=f.step??1
      checkReading({ ...f, chapter:tour.scenes.find(s => s.id === scene).chapter })
      assert(tour.course ? tech.some(p=>p.scene.id===scene && p.step===step) : guide[scene].some(p=>p.id===step),key+' 无效入口')
    }
    const refs = frames.map((f,i) => ({
      act:f.act, part:f.part, chapter:tour.scenes.find(s=>s.id===f.labs[0]).chapter, step:i+1,
    }))
    const article = chapter => manual.has(chapter) ? { tldr:chapter } : articles[chapter]
    const joined = new Map()
    const code = new Set()
    for (const block of storyBlocks(id,refs,article)) {
      const { chapter,point,body } = block
      const key = chapter + '/' + point
      assert(body?.trim(), key+' 缺少段落')
      if (block.code) {
        assert(!code.has(chapter), chapter+' 重复展示了代码')
        code.add(chapter)
      }
      if (!joined.has(key)) joined.set(key, [])
      joined.get(key).push(body)
    }
    for (const [key,parts] of joined) {
      const [chapter,n] = key.split('/')
      const page = article(chapter)
      assert.equal(parts.join('\n'), Number(n) ? page.points[n-1].body : page.tldr, key+' 段落重复或遗漏')
    }
    return frames
  }
  const base=walk({})
  // 支线必须由真实问题引出，所有章节都能从这一幕继续走到。
  for (const [,ids,,trigger] of plan.branches) {
    assert(trigger.why && base.some(f=>f.act===trigger.act),id+' 支线缺少主线入口')
    for(const name of ids) assert(tech.some(p=>p.scene.id===name && p.step===1))
  }
  for(const page of tech.filter(p=>p.run?.dial && !p.i)) {
    const {run}=page
    const tests=tech.filter(p=>p.run===run && trialFor(p,run.dial.value,false))
    assert.equal(tests.length,1,run.dial.name)
    const [test]=tests
    for(const chosen of [run.dial.min,run.dial.value,run.dial.max]) {
      const sample=trialFor(test,chosen,true)
      assert(sample.prev && !sample.next && sample.value!==chosen,run.dial.name)
      const baseResult=run.draw(test.i,chosen)
      const changed=run.draw(test.i,sample.value)
      assert.notEqual(baseResult[0],changed[0],run.dial.name)
      if(baseResult[3]!=null) assert.notEqual(baseResult[3],changed[3],run.dial.name)
    }
  }
  // 只点下一步也能看到每个选项和它的计算过程，原始教学条件保持不变。
  for (const f of base) {
    const previews={}, selected={}, cases=new Set()
    let cursor=walkthrough(f,selected,previews)
    const first=cursor
    while(cursor) {
      assert(cursor.index>=0 && cursor.index<16,id+' 图内导航异常')
      if(cursor.value!==-1 && cursor.focus==null) cases.add(cursor.value)
      if(!cursor.next) break
      assert(cursor.next.label,id+' 缺少下一步提示')
      previews[cursor.key]=cursor.index+1
      const next=walkthrough(f,selected,previews)
      assert.equal(next.prev.value,cursor.value)
      assert.equal(next.prev.focus,cursor.focus)
      cursor=next
    }
    if(f.choice) assert.equal(cases.size,f.choice.items.length,id+' 有跳过的选择 '+f.choice.key)
    if(tour.course && f.choice) {
      // 先手点最后一个按钮。前面未访问的条件和每张特写仍在路径中，按键后退也有定义。
      const last=first.order.at(-1)
      const picked=pickStop(first,last)
      const path=walkthrough(f,{[first.key]:last},{[first.key]:picked.index},{[first.key]:picked.path})
      assert.equal(path.value,last)
      assert.equal(path.prev.value,first.value)
      assert.equal(new Set(path.path).size,first.total)
      assert.deepEqual(new Set(path.stops.map(s=>s.value)),new Set(first.stops.map(s=>s.value)))
      assert.deepEqual(path.stops.slice(picked.index+1,picked.index+1+(f.closeups?.length??0)).map(s=>s.focus),
        (f.closeups??[]).map((_,i)=>i))
    }
    if(f.closeups) assert.equal(first.total,cases.size*(1+f.closeups.length)+Number(!!f.choice?.pending))
    assert.deepEqual(selected,{})
  }
  for (const [n,f] of base.entries()) {
    if (!f.choice) continue
    choices++
    for (let j=1;j<f.choice.items.length;j++) {
      const variant=walk({[f.choice.key]:j})
      assert.deepEqual(variant.slice(0,n),base.slice(0,n),id+' 选择提前改变了上一步')
      assert.notDeepEqual(variant[n],f,f.choice.key+' 未改变当前画面')
    }
  }
}
assert.deepEqual(coverage,[33,29,58])
assert.equal(count,44)
assert.equal(branches,20)

const basic=(await import('../tours/story/basic.js')).default
assert.match(basic().flat().at(-1).title,/hell，.*o/)
assert.match(basic({training:1}).flat().at(-1).result,/hlllo/)
// 对照可见窗口、有限差分求导，以及梯度变号时 Adam 的实际位移。
const windows=[4,3,2].map(windowRun)
const [base]=windows
for(const i of [0,1,2,3]) {
  const pair=matchInfo(i)
  assert(Math.abs(pair.qLength*pair.projection/Math.sqrt(3)-base.scores[3][i])<1e-12)
  assert(Math.abs(Math.cos(pair.angle)*Math.hypot(...pair.k)-pair.projection)<1e-12)
}
// 填 0 会让第 4 格的指数变为 1。它在这里比原来的负分还高。
assert.deepEqual(probeMask(0).attn,base.attn)
assert(probeMask(1).attn[2][3]>probeMask(2).attn[2][3])
assert.equal(probeMask(1).attn[2][3].toFixed(3),'0.301')
const removed=probeKV(3)
const swapped=probeKV(1), cleared=probeKV(2)
assert.deepEqual(swapped.v,base.v)
assert.equal(swapped.attn[3][1],swapped.attn[3][3])
assert.equal(swapped.attn[3][1].toFixed(3),'0.188')
assert.deepEqual(cleared.attn,base.attn)
assert.equal(cleared.ctx[3][0].toFixed(3),'0.317')
assert.deepEqual(probeKV(0).ctx,base.ctx)
assert.deepEqual(probeKV(0).probs,base.probs)
assert.equal(removed.attn[3][1],0)
assert.equal(vocab[maxIndex(removed.probs[3])],'p')
assert.equal(removed.probs[3][4].toFixed(3),'0.268')
assert.equal(removed.probs[3][2].toFixed(3),'0.230')
assert.equal(vocab[maxIndex(cleared.probs[3])],'s')
for(const [d,v] of cleared.ctx[3].entries()) {
  assert(Math.abs(v-removed.ctx[3][d]*(1-base.attn[3][1]))<1e-12)
}
// 验证两种截面标出的斜率，以及只更新两项和更新全部参数的差异。
const slope=fn=>(fn(1e-6)-fn(-1e-6))/2e-6
assert(Math.abs(slope(x=>scoreLoss(x,0))-probeScore(0).grad)<1e-8)
assert(Math.abs(slope(x=>sharedLoss(x,x))-first.b.grads.tok[2][0])<1e-8)
const fourthPair=pairUpdate(4)
assert(fourthPair.pair>fourthPair.before && fourthPair.all<fourthPair.before)
assert.equal(basic().flat().filter(f=>f.world).length,26)
for (const span of [0,1,2]) {
  const current=windows[span],leader=maxIndex(current.attn[3])
  assert.deepEqual(moveShare(current,1000).ctx[3],current.v[leader])
  for(const tick of [0,293,777,1000]) {
    const moved=moveShare(current,tick)
    assert(moved.attn[3].every((p,i)=>p>=0 && (i>=span||p===0)))
    assert(Math.abs(moved.attn[3].reduce((a,b)=>a+b)-1)<1e-12)
    const p=moved.attn[3][leader]
    const start=moveShare(current,0).ctx[3]
    moved.ctx[3].forEach((v,d)=>assert(Math.abs(start[d]*(1-p)+p*current.v[leader][d]-v)<1e-12))
  }
  const sumView=basic({span}).flat().find(f=>f.world?.name==='sum').world
  const chain=sumView.nodes.filter(n=>n.id.startsWith('contrib'))
  const total=sumView.nodes.find(n=>n.id==='result')
  assert.deepEqual(chain[0].p,total.p)
  assert.deepEqual(chain.at(-1).end,total.end)
  for (let i=1;i<chain.length;i++) assert.deepEqual(chain[i].p,chain[i-1].end)
}
assert.deepEqual(windows.map(f=>vocab[maxIndex(f.probs[3])]),['s','h','s'])
for (const [n,f] of windows.entries()) {
  assert(f.attn[3].slice(0,n).every(p=>p===0))
  assert(Math.abs(f.attn[3].reduce((a,b)=>a+b,0)-1)<1e-12)
}
for (const shift of [-.5,0,.5]) {
  const h=1e-5, slope=(probeScore(shift+h).loss-probeScore(shift-h).loss)/(2*h)
  assert(Math.abs(probeScore(shift).grad-slope)<1e-9)
}
const fourth=adamStep(4)
assert(fourth.gradient<0 && fourth.m>0 && fourth.end<fourth.start)
assert(Math.abs(fourth.end-fourth.start+rate*fourth.m/(fourth.rms+1e-8))<1e-12)
for(const side of [0,1]) {
  const {distances,target}=locateBook(side)
  assert.deepEqual(readClues(side).inputs[side],[1,0,1-side,side])
  assert.equal(target,side)
  assert(distances[side]<distances[1-side])
  for(const far of [0,1]) {
    const {focus,answer,weights,values,out}=readClues(side,far)
    assert.equal(focus,far?1-side:side)
    assert.equal(answer,['左灯','右灯'][focus])
    assert(Math.abs(weights[focus]-0.89428521)<1e-8)
    const noV=readClues(side,far,1),noK=readClues(side,far,2)
    assert.deepEqual(noV.weights,weights)
    assert.equal(noV.out[focus],0)
    assert.equal(noV.after[focus+2],.1)
    for(const probe of [readClues(side,far),noK,noV]) {
      assert.deepEqual(probe.delta,[0,0,...probe.out])
      assert.deepEqual(probe.after,[...probe.question.slice(0,2),...probe.out.map(x=>x+.1)])
    }
    assert.equal(noV.answer,'先确认')
    assert.deepEqual(noK.values,values)
    assert(noK.weights.every(x=>Math.abs(x-1/3)<1e-12))
    for(const blocks of [[[1,2],[0]],[[2],[0],[1]],[[0,1,2]]]) {
      const last=streamAttention(readClues(side,far),blocks).at(-1)
      out.forEach((x,i)=>assert(Math.abs(last.out[i]-x)<1e-12))
    }
  }
  for(const before of [0,1,2])for(const retry of [-1,0,1,2,3]){
    const cfg={place:side,before,retry}
    const ok=runCommand(cfg),fail=runCommand({...cfg,fault:1})
    assert.equal(ok.levels[side],30)
    assert.equal(ok.levels[1-side],80)
    assert.equal(ok.ok,ok.entries.length===1)
    assert.deepEqual(fail.entries,ok.entries)
    assert(!fail.ok && !fail.reached)
    assert.deepEqual(runCommand({...cfg,denied:1}).entries,[])
  }
}
assert.equal(locateBook(2).target,null)
assert.deepEqual(runCommand({place:2}).entries,[])
assert.deepEqual([0,1,2].map(i=>selectLogs(i).hit),[6,0,undefined])
assert.deepEqual(selectLogs(2).top,[1,2])
assert.equal(selectLogs(2).answer,'缺少依据')
assert.deepEqual(moments([1,1]),{m:1,v:1,step:1})
assert.deepEqual(moments([3,0]),{m:1,v:3,step:1/Math.sqrt(3)})
assert.deepEqual(firstUpdate(0),{da:0,db:6,delta:0})
assert.equal(firstUpdate(-.6).da,-1.2)
assert.deepEqual(advantages([1,1,1,1]),[0,0,0,0])
assert.deepEqual(advantages([1,0,1,0]),[1,-1,1,-1])
assert.deepEqual([0,1,2].map(i=>gatherCost(i).received),[300,0,300])
assert.deepEqual([0,1,2].map(i=>gatherCost(i).total),[300,300,600])
assert.deepEqual([0,1,2,3].map(n=>memorySizes(n).reduce((x,y)=>x+y,0)),[112,49,38.5,28])
assert.equal(combine(false),2)
assert.equal(combine(true),2.5)
assert.deepEqual(restore(4),{saved:8,lost:3,cost:5})
assert.deepEqual([1,2,4].map(r=>adapterSample(r).updated),[5,4,4])
assert.deepEqual(adapterSample(4).parts,[2,-1,1,-1])
assert.equal(lossAt(.2,.15),lossAt(.4,.3))
for (let i=0;i<3;i++) {
  const {a,b,loss}=preference(i)
  assert.equal(lossAt(a,b),loss)
}
assert(preference(0).a<.4 && preference(0).loss<preference(1).loss)
assert.equal(preference(2).margin,0)
assert.equal(preference(2).loss,Math.log(2))
assert.deepEqual(kvHeads.map(h=>kvBytes(4096,h)/2**20),[2048,512,64])
assert.equal(admission(16).slots.filter(s=>!s.filled).length,18)
assert.deepEqual(replay(16),[1,1,5,4])
for(const size of [4,8]) {
  const released=admission(size,true,true)
  assert.equal(admission(size).left,size===4?4:0)
  assert.equal(released.before,size===4?12:8)
  assert.equal(released.ok,size===4)
  if (released.ok) assert.deepEqual(released.tables.get(3),[3,4,7])
  assert.deepEqual([0,1,2].map(i=>reusable(size,i)),[8,0,0])
  const joint=admission(size,true,true,8)
  assert.equal(joint.slots.filter(s=>s.owners.length===2).length,8)
  assert(joint.ok && joint.need===size)
  const p=pool(size)
  p.add(0)
  p.add(3,8)
  p.tables.delete(0)
  assert(!p.free().includes(0))
  p.tables.delete(3)
  assert.equal(p.free().length,32/size)
  assert.deepEqual(replay(size,8),[1,1,1,1])
}
assert.equal(replay(8,0)[3],2)
assert.equal(schedule(3).gap,1)
assert.equal(schedule(4).gap,4)
for(const before of [0,1]) {
  assert.deepEqual(recover(false,before,0),[7])
  assert.deepEqual(recover(false,before,2),[7])
  assert.deepEqual(recover(false,before,3),before?[7]:[7,7])
  for (const retry of [0,1,2,3]) assert.deepEqual(recover(true,before,retry),[])
}
assert.deepEqual(recover(false,false,1),[7,8])
assert.deepEqual(recover(false,true,1),[8])

// 主线各步共用一组输入，核对从中间读数到最终决策的边界情况。
for(const book of [0,1]) for(const query of [0,1]) {
  const full=readClues(book,query)
  assert.equal(full.answer,book===query?'左灯':'右灯')
  assert(full.gate[full.focus]>0 && full.gate[1-full.focus]===0)
  for(const edit of [1,2]) assert.deepEqual(readClues(book,query,edit).gate,[0,0])
}
for(const byCard of [true,false]) {
  const [,pairs,all]=reduceRounds([2,6,2,6],[1,3,1,3],byCard)
  assert(pairs.every(([a,b])=>a===(byCard?4:20)&&b===(byCard?2:8)))
  assert(all.every(([a,b])=>a/b===combine(!byCard)))
}
assert.deepEqual(reduceRounds([1,2,3,4],[1,2,3,4],false)[2],Array(4).fill([30,10]))
for(const [a,r,expected] of [[1,1.5,1.2],[-1,.5,-.8],[-1,1.5,-1.5],[1,.5,.5],[0,.5,0]]) {
  assert.equal(clippedTerm(a,r).used,expected)
}
assert.deepEqual(verifyGreedy([1,2,3],[0,2,3,4]),{keep:0,discard:3,committed:[0]})
assert.deepEqual(verifyGreedy([1,2,3],[1,4,3,4]).committed,[1,4])
assert.deepEqual(verifyGreedy([1,2,3],[1,2,3,4]).committed,[1,2,3,4])
assert.deepEqual(guardedWrite(3,3,80),{accepted:true,level:30,version:4})
assert.deepEqual(guardedWrite(3,4,60),{accepted:false,level:60,version:4})
assert.deepEqual(replayLevels([7,8]),{absolute:[80,30,30],relative:[80,30,0]})
console.log(`故事路线通过　${count} 幕，${choices} 处选择，${branches} 条支线。主讲、深入和支线章节分别为 ${coverage.join('、')}。`)
