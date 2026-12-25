import { locateBook } from './workbench.js'
import { dot } from '../calculations.js'
import { softmax,sum } from '../course/ink.js'

// 这是显式给定位置关系的教学头，便于分别干预一条键或一条值。
// 四维特征依次表示近、远、左、右。最后一个位置是背景。
const Wq=[[2,0],[0,2],[0,0],[0,0]]
const Wk=[[2,0],[0,2],[0,0],[0,0]]
const Wv=[[0,0],[0,0],[1,0],[0,1]]
// 从二维的头输出投回四维，只写回问题行的后两个通道。
const Wo=[[0,0,1,0],[0,0,0,1]]
const project=(x,w)=>w[0].map((_,j)=>dot(x,w.map(row=>row[j])))
const zero=()=>[0,0]

// 视觉编码器提供两个二值特征，仿射投影补齐互补维度。
// 此处只对灯位做计算，书的位置用于构造第一维，背景读数固定为零。
export function lampPatch(right,index) {
  const {target}=locateBook(Number(right))
  const x=[+(target===index),+(index===0)]
  const w=[[1,-1,0,0],[0,0,1,-1]],bias=[0,1,0,1]
  const y=project(x,w).map((v,i)=>v+bias[i])
  return {x,w,bias,y}
}

export function readClues(right=false,far=false,edit=0) {
  const near=Number(right)
  const inputs=[0,1].map(i=>lampPatch(right,i).y)
  inputs.push([0,0,0,0])
  const question=[+!far,+!!far,.1,.1],query=project(question,Wq)
  const keys=inputs.map(x=>project(x,Wk)), values=inputs.map(x=>project(x,Wv))
  const focus=far?1-near:near
  if(edit===1)values[focus]=zero()
  if(edit===2)keys[focus]=zero()
  const scores=keys.map(k=>dot(query,k)/Math.sqrt(query.length))
  const weights=softmax(scores)
  const contributions=values.map((v,i)=>v.map(x=>x*weights[i]))
  const out=zero().map((_,j)=>sum(contributions.map(v=>v[j])))
  const delta=project(out,Wo),after=question.map((x,i)=>x+delta[i])
  const gate=after.slice(2).map(x=>Math.max(0,x-.6))
  return {gate,inputs,question,query,keys,values,scores,weights,contributions,out,focus,delta,after,
    answer:!gate.some(Boolean)?'先确认':gate[0]>gate[1]?'左灯':'右灯'}
}

// 每块只保留行最大值、指数和、未归一化的加权向量。
// 变更参考最大值时，分母和两个分子要同步缩放。
export function streamAttention({scores,values},blocks) {
  let max=-Infinity,total=0,acc=values[0].map(()=>0)
  return blocks.map(ids=>{
    const next=Math.max(max,...ids.map(i=>scores[i]))
    const scale=Math.exp(max-next),old=total
    const weights=ids.map(i=>Math.exp(scores[i]-next))
    total=total*scale+sum(weights)
    acc=acc.map((x,j)=>x*scale+sum(ids.map((i,k)=>weights[k]*values[i][j])))
    max=next
    return {max,total,scale,old,acc,out:acc.map(x=>x/total)}
  })
}
