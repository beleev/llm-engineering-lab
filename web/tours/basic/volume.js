import { ink,blue,gray,white,label,box,ln } from '../story/art.js'

export const scale=(p,k)=>p.map(x=>x*k)
export const add=(a,b)=>a.map((x,i)=>x+b[i])
export const range=(n,fn)=>{for(let i=0;i<n;i++)fn(i)}

// 物体统一使用右手坐标。每一镜给出相机朝向、主体取景区域和少量屏幕标注。
export function stage(name,yaw,tilt,frame=[14,29,418,261],width=435) {
  const nodes=[],labels=[],tags=[]
  function put(id,kind,p,size,color,extra) {
    nodes.push({id,kind,p,size,color,...extra})
  }
  const tile=(id,p,size,c,opacity)=>put(id,'tile',p,size,c,{opacity})
  const ball=(id,p,r,c,opacity)=>put(id,'bead',p,[r*2,r*2,r*2],c,{opacity})
  const rod=(id,p,end,c,r=1,arrow=false,opacity)=>put(id,arrow?'arrow':'line',p,[r],c,{end,opacity})
  const face=(id,p,end,third,c,opacity=.13)=>put(id,'face',p,[1],c,{end,third,opacity})
  function cable(id,p,end,c,r=1.6,lift=0,opacity=1) {
    const mid=(p[0]+end[0])/2
    const via=[[mid,p[1]+lift,p[2]],[mid,end[1]+lift,end[2]]]
    put(id,'curve',p,[r],c,{end,via,opacity})
  }
  let floor=290
  function tag(id,s,c=ink,dx=0,dy=-25,w=49,highlight=false) {
    tags.push('<g data-follow="'+id+'" data-dx="'+dx+'" data-dy="'+dy+'" data-w="'+w+'">'+
      '<line x1="0" y1="0" stroke="'+c+'" stroke-width="1.4"/>'+
      box(-w/2,-14,w,28,highlight?c:white,9,c,1.3)+label(0,-1,s,highlight?white:c,w-6,18)+'</g>')
  }
  const text=(x,y,s,c=ink,w=188,n=20)=>labels.push(label(x,y,s,c,w,n))
  // 图内只放一条因果链，最后一项对应当前高亮的输出。
  function flow(parts,color=blue) {
    floor=239
    labels.push('<g data-description="">',box(16,244,628,43,'#ffffffef',12,'#cbddf0',1))
    parts.forEach((part,i)=>text(115+i*215,265,part,i===2?color:ink,188,19))
    for(const x of [222,437]) text(x,264,'→',color,32,25)
    labels.push('</g>')
  }
  // 镜头上方留给可旋转的物体。读图提示和当前算式留在图内，回看截图也能独立读懂。
  function describe(sentence,example,color=blue) {
    floor=216
    frame=[frame[0],frame[1]*.8,frame[2],frame[3]*.756]
    labels.push('<g data-description="">',box(9,220,420,64,'#f2f7fe',11,'#d7e4f7',1))
    text(219,238,sentence,ink,402,19)
    text(219,265,example,color,400,20)
    labels.push('</g>')
  }
  // 读数作为刻度留在画面边缘，拖动时不与空间中的物体相互遮挡。
  function panel(title,rows,result,color=blue) {
    labels.push(ln(443,23,443,267,'#c8d9ef',1.4))
    text(554,29,title,ink,193,21)
    const step=163/rows.length
    rows.forEach(([key,value,c=gray],i)=>{
      const y=53+(i+.5)*step
      text(501,y,key,c,90,18)
      text(600,y,value,c,102,21)
    })
    labels.push(box(461,225,187,49,color,12))
    text(554,249,result,white,177,20)
  }
  // 两条等长的色带固定代表 100%，用相同的位置和颜色比较两次分配。
  function compare(title,rows,focus,colors,ctx,result) {
    labels.push(ln(443,23,443,267,'#c8d9ef',1.4))
    text(554,24,title,ink,193,21)
    rows.forEach(([name,shares],i)=>{
      const y=58+i*73
      text(499,y,name,gray,85,18)
      text(600,y,(shares[focus]*100).toFixed(1)+'%',colors[focus],94,20)
      let x=461
      shares.forEach((p,j)=>{
        if(p)labels.push(box(x,y+17,187*p-1,22,colors[j],3))
        x+=187*p
      })
    })
    text(554,201,ctx,ink,190,19)
    labels.push(box(461,225,187,49,colors[focus],12))
    text(554,249,result,white,177,20)
  }
  function deck(id,x,y,z,w,d,n=4) {
    tile(id+'base',[x,y-5,z],[w,9,d],'#c7d9ef',.6)
    tile(id+'top',[x,y,z],[w-2,1.6,d-2],'#e6effb',.72)
    for(let i=1;i<n;i++) {
      const a=z+d*(i/n-.5)
      rod(id+'rule'+i,[x-w/2,y+1,a],[x+w/2,y+1,a],'#9eb9dd',.59)
    }
  }
  // 给刚添加的物体指定实际起点或前一步的物体名，按计算顺序展开。
  function grow(origin,start=0,end=1) {
    Object.assign(nodes.at(-1),{origin,timing:[start,end]})
  }
  const view=()=>({name,orbit:[yaw,tilt],width,frame,floor,nodes,words:tags.join('')+labels.join('')})
  return {view,nodes,grow,flow,describe,tile,ball,rod,face,cable,tag,text,panel,compare,deck}
}
