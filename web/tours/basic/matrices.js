// 同一张图正向读作「一行和一列算一格」，反过来也能从任意结果格追到原始输入。
import { first,percent } from './figures.js'
import { dot,vocab } from './model.js'
import { column,grid,math,short,precise,products } from './equations.js'
import { N,M,S,U,W,many,times,text,box,arrow,path } from './art.js'
const {w,f}=first
const purple='#754bc0',ocean='#087969'
const transpose=m=>m[0].map((_,j)=>column(m,j))

// X 是第一遍 RMSNorm 的输出。输入与模型实际计算共用数组，着色没有参与运算。
const locations=['h₁','e₂','l₃','l₄']
const tools=[
 ['q','Q','查询','用来找谁',U,w.wq,f.q],
 ['k','K','标记','用来匹配',purple,w.wk,f.k],
 ['v','V','内容','提供信息',ocean,w.wv,f.v],
]

function ink(value,limit,color) {
  // 同一矩阵以绝对值最大的元素为参照，正负另用符号标出。
  const opacity=Math.abs(value)/limit
  return {color,alpha:.12+opacity*.86,fg:opacity>.54?W:color}
}
function raster(data,x,y,pitch,color,options={}) {
  const n=data.length,m=data[0].length
  const {row,col,interactive,mini,labels,columns,masked}=options
  const left=x-pitch*m/2,top=y-pitch*n/2
  const peak=Math.max(1e-10,...data.flat().map(Math.abs))
  const labelSize=Math.min(22,pitch*.78)
  const stamp=many(data,(line,i)=>many(line,(v,j)=>{
    const a=left+pitch*j,b=top+pitch*i
    if(masked&&j>i)return box(a+1,b+1,pitch-2,pitch-2,'#e6ebf0',6)+text(a+pitch/2,b+pitch/2,'×',M,23)
    const marked=(row==null||i===row)&&(col==null||j===col)
    const {alpha,fg}=ink(v,peak,color)
    const desc=`第 ${i+1} 行第 ${j+1} 列，${short(v)}`
    const mark=box(a+1.6,b+1.6,pitch-3.2,pitch-3.2,color,Math.min(pitch/5,6))
    const base=`<g opacity="${alpha}">${mark}</g>`
    const sign=mini?'':text(a+pitch/2,b+pitch/2,Math.abs(v)<.000001?'·':v>0?'+':'−',fg,Math.min(21,pitch*.62),675)
    const cell=`<g opacity="${marked?1:.48}">${base}${sign}</g>`
    if(!interactive)return `<g><title>${desc}</title>${cell}</g>`
    return `<g data-cell="${i},${j}" tabindex="${marked?0:-1}" role="button" aria-label="${desc}" aria-pressed="${marked}">
      <title>${desc}</title>${box(a,b,pitch,pitch,'transparent',0)}${cell}</g>`
  }))
  const pointer=row!=null||col!=null ? box(left+(col??0)*pitch-1,top+(row??0)*pitch-1,
    (col!=null?1:m)*pitch+2,(row!=null?1:n)*pitch+2,'none',6,N,3.2):''
  return stamp+`<g pointer-events="none">${pointer}</g>`+
    (labels?many(labels,(t,i)=>text(left-22,top+(i+.5)*pitch,t,i===row?N:M,labelSize,i===row?770:510)):'')+
    (columns?many(columns,(t,j)=>text(left+(j+.5)*pitch,top-14,t,j===col?N:M,labelSize,j===col?770:510)):'')
}

export function compactProjections(){
  return text(112,35,'同一份输入 X',N,20,680)+text(112,63,'4 行 × 3 列',M,17)+
    raster(f.first.out,243,49,21,'#406480',{mini:true})+
    path('M243 96 V105 H205',M,2)+
    many(tools,([key,name,role,,color,weight,out],i)=>{
      const x=61+i*144
      return path(`M205 105 H${x} V121`,color,2.5)+
        text(x,137,'× W'+key,color,20,710)+raster(weight,x,184,19,color,{mini:true})+
        arrow(x,219,x,238,color,3,8)+raster(out,x,286,20,color,{mini:true})+
        text(x,347,name+' · '+role,color,20,690)
    })
}

export function projections(){
  return text(88,36,'同一份输入',N,23,680)+
    raster(f.first.out,88,139,32,'#406480',{mini:true,labels:locations})+text(88,239,'X　4 × 3',M,21)+
    many(tools,([key,name,role,,color,weight,out],i)=>{
      const y=50+i*95
      return path(`M146 145 C199 145 180 ${y} 226 ${y}`,color,3)+
        text(244,y,'×',M,26,620)+raster(weight,301,y,21,color,{mini:true})+
        text(367,y,'W'+key,color,22,670)+arrow(401,y,429,y,color,3,8)+
        raster(out,480,y,20,color,{mini:true})+text(588,y-11,name+' · '+role,color,23,710)+
        text(588,y+17,'4 × 3',M,19)
    })
}

function product(a,b,out,left,middle,label,color,row=3,col=0,options={}){
  return {a,b,out,left,middle,label,color,row,col,...options}
}
export const multiplications={
  q:product(f.first.out,w.wq,f.q,'输入 X','权重 Wq','查询 Q',U),
  k:product(f.first.out,w.wk,f.k,'输入 X','权重 Wk','标记 K',purple,1),
  v:product(f.first.out,w.wv,f.v,'输入 X','权重 Wv','内容 V',ocean,1),
  scores:product(f.q,transpose(f.k),f.scores,'查询 Q','转过来的 Kᵀ','匹配分','#ab5527',3,1,
    {divisor:Math.sqrt(3),columns:locations,ca:U,cb:purple}),
  pool:product(f.attn,f.v,f.ctx,'权重 A','内容 V','合并结果',ocean,3,0,{weighted:true,ca:'#ad5526'}),
  project:product(f.ctx,w.wo,f.projected,'合并结果','权重 Wo','注意力输出',U),
  up:product(f.second.out,w.w1,f.up,'归一化后','扩展 W₁','六个中间值',purple,3,0,{bias:w.b1[0]}),
  down:product(f.active,w.w2,f.down,'通过开关','压缩 W₂','前馈输出',ocean,3,0,{bias:w.b2[0]}),
  head:product(f.final.out,w.head,f.logits,'最后的表示','输出权重','每个字母的分',S,3,3,{columns:vocab})
}

export function cellInfo(m,row=m.row,col=m.col){
  const left=m.a[row],right=column(m.b,col)
  const total=dot(left,right)
  const value=m.out[row][col]
  return {left,right,total,value,row,col,parts:products(left,right)}
}
// 手机上把结果移到下方，给每一格留出足够的点按空间。
export function stackedProduct(m,selection){
  const {row,col,value}=cellInfo(m,selection.row,selection.col)
  const width=m.b[0].length
  const size=width===6?24:m.b.length===6?21:29
  return text(100,17,m.left,m.ca??N,20,650)+text(310,17,m.middle,m.cb??m.color,20,650)+
    raster(m.a,100,116,m.a[0].length===6?23:31,m.ca??'#315a87',{row,labels:locations})+
    text(205,115,'×',M,28,650)+raster(m.b,310,116,size,m.cb??m.color,{col,columns:m.columns})+
    path('M100 188 V199 H310 V188 M205 199 V219',M,2)+arrow(205,208,205,220,M,2,7)+
    text(102,254,m.label,m.color,21,690)+text(102,288,short(value),m.color,25,710)+
    text(102,327,m.divisor?'乘积相加 ÷ √3':'各项乘积相加',M,17)+
    raster(m.out,302,289,width===6?30:34,m.color,{row,col,interactive:true})
}

export function multiplication(m,selection){
  const {row,col,value}=cellInfo(m,selection?.row,selection?.col)
  const mid=m.b.length===6?23:m.b[0].length===6?25:32
  const pitchA=m.a[0].length===6?24:32,pitchC=m.out[0].length===6?25:32
  const title=m.divisor?'÷ √3':'＝'
  const rowName=locations[row]
  const colName=m.columns?m.columns[col]:`第 ${col+1} 列`
  return text(107,22,m.left,m.ca??N,24,680)+
    text(326,22,m.middle,m.cb??m.color,23,680)+text(554,22,m.label,m.color,23,680)+
    raster(m.a,107,133,pitchA,m.ca??'#315a87',{row,labels:locations})+
    text(219,133,'×',M,31,600)+
    raster(m.b,326,133,mid,m.cb??m.color,{col,columns:m.columns})+
    text(439,133,title,M,m.divisor?19:29,650)+
    raster(m.out,554,133,pitchC,m.color,{row,col,interactive:true,columns:m.columns})+
    text(107,222,`${rowName} 这一行`,N,20,610)+text(326,222,m.columns?colName+' 这一列':colName,N,20,610)+
    text(554,222,short(value),m.color,25,760)+
    box(41,247,578,39,'#eef4f8',14)+
    text(330,265,`${m.a[0].length} 对数字分别相乘后求和${m.divisor?'，再除以 √3':''}，得到 1 个${m.divisor?'匹配分':'结果'}`,N,21,580)
}
export function matrixArithmetic(m,selection){
  const {left,right,parts,total,value,row,col}=cellInfo(m,selection?.row,selection?.col)
  const terms=parts.map(v=>'('+precise(v)+')').join(' + ')
  return grid([[locations[row]+' 这一行',left,'',m.weighted?percent:short],['× 第 '+(col+1)+' 列',right,'warm'],
    ['各项贡献',parts,'out',precise]])+
    math(`${terms} ≈ ${precise(total)}`)+
    (m.divisor||m.bias?math(`${m.divisor?'再除以 √3':'加上初始偏置 0'} ≈ <em>${precise(value)}</em>`):'')+
    grid(m.out.map((line,i)=>[locations[i],line,i===row?'out':'']),col)
}

export function maskMap(){
  return text(180,24,'遮挡前',M,23,650)+text(506,24,'遮挡后',S,23,650)+
    raster(f.scores,180,144,40,'#a25426',{labels:locations,columns:locations})+
    arrow(289,144,376,144,S,4)+raster(f.scores,506,144,40,'#a25426',{labels:locations,columns:locations,masked:true})+
    text(180,258,'每格是一个匹配分',M,21)+text(506,258,'× 处的权重将为零',S,21,650)
}
