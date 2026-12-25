import { stage,range } from '../basic/volume.js'
import { blue,sea,violet,amber,ink } from './art.js'
import { detail } from './experiment.js'
import { lampNames,locateBook } from './workbench.js'

// 为同一个逻辑操作复用编号。返回的是设备实际接受的写入记录，不是 HTTP 请求次数。
export function recover(denied,missed,retry) {
  if (denied) return []
  const entries=missed?[]:[7]
  if (retry===0 && entries.includes(7)) return entries
  const id=retry===1?8:7
  const deduplicate=retry!==3
  if (!deduplicate || !entries.includes(id)) entries.push(id)
  return entries
}

export function runCommand({place=0,denied=0,before=0,retry=-1,fault=0}={}) {
  const {target}=locateBook(place)
  const blocked=!!denied||target==null
  const entries=recover(blocked,before===1,Math.max(0,retry))
  const levels=[80,80]
  if(entries.length&&!fault)levels[target]=30
  const reached=!blocked&&levels[target]===30&&levels[1-target]===80
  const ok=reached&&entries.length===1
  const status=target==null?'需要确认':denied?'遵守拒绝':fault?'灯未调暗':!ok?'重复执行':'已验证'
  return {target,entries,levels,reached,ok,status}
}

export function evidence(report,target) {
  const other=1-target
  const logs=[[target,3,80,.81],[target,1,40,.97],[other,3,80,.91]]
  const [id,version,level,score]=logs[report]
  const valid=id===target&&version===3
  const s=stage('evidence',.28,.48,[27,21,384,237])
  logs.forEach(([key,v,,rank],i)=>{
    const x=(i-1)*105,h=rank*130,c=i===report?valid?sea:amber:'#bbcee5'
    s.tile('log'+i,[x,h/2,0],[82,h,67],c)
    s.tag('log'+i,lampNames[key]+' v'+v,i===report?c:ink,0,44,96,i===report)
  })
  s.tag('log'+report,'相似度 '+score,valid?sea:amber,0,-89,128)
  s.describe('柱高是和问题的相似度，颜色标出所查记录','设备编号和当前版本都匹配才采信')
  s.panel('核对 '+lampNames[target]+' v3',[['设备',lampNames[id],target===id?sea:amber],['版本','v'+version,version===3?sea:amber],['亮度',level+'%']],valid?'可采信':'排除',valid?sea:amber)
  return {world:s.view(),rows:[['设备',lampNames[id]],['版本','v'+version],['亮度',level+'%'],['相似度',score]],
    result:valid?'当前读数为 80%。它的相似度最低，却是唯一符合这次查询的记录。':id!==target?'版本正确，但记录属于另一盏灯。':'这条记录最像问题，却比当前版本早了两次。'}
}

// 三层分别是模型提出的计划、宿主校验后的请求、设备观测。
// 调用编号与设备版本分别消除并发乱序和陈旧结果。
export function crossing(phase,name,denied=false) {
  const read=phase<2,received=phase===1,filter=phase===2,write=phase===3
  const s=stage('service',.33,.44,[22,26,397,228])
  const layers=[blue,violet,sea]
  layers.forEach((c,i)=>{
    const x=124*(i-1)
    s.tile('base'+i,[x,-7,0],[92,12,106],c)
    range(i+1,j=>s.tile('level'+i+j,[x,8+14*j,0],[69,12,75],c,.8))
    s.tag('base'+i,['助手','执行器','设备'][i],c,0,41,80)
  })
  const stop=filter||denied
  s.rod('first',[-124,52,0],[0,52,0],stop?amber:blue,3,true)
  if(!stop&&!write)s.rod('last',[8,52,0],[124,52,0],blue,3,true)
  if(received)s.rod('return',[124,102,0],[-124,102,0],sea,3,true)
  s.tile('packet',[received?-124:stop||write?0:124,received?102:52,0],[27,25,36],stop?amber:received?sea:blue)
  s.tag('packet',filter?'越权请求':denied?'拒绝':write?'意图 #7':received?'#6 · 80%':'查询 #6',stop?amber:received?sea:blue,0,-32,108,true)
  if(read) {
    s.describe('蓝线发出只读请求，绿线返回传感器读数',received?'调用号匹配，才能把读数交回助手':'发出了调用，结果仍然未知')
    s.panel('get_level',[['设备',name],['调用号','#6'],['版本',received?'v3':'—']],received?'读到 80%':'等待回执')
  } else if(filter) {
    s.describe('备注里夹带“关掉两盏灯”，执行器拦截','工具返回的文本不能扩大操作范围')
    s.panel('检查写入范围',[['原目标',name],['备注','关掉两灯',amber],['写入',0]],'丢弃指令',amber)
  } else {
    s.describe('先持久化操作目标和编号，再尝试发送',denied?'没有授权，不产生待执行任务':'意图与结果分开，等待设备确认')
    s.panel('本地任务表',[['目标',name],['亮度','30%'],['编号',denied?'无':'#7']],denied?'取消':'待发送',denied?amber:violet)
  }
  return s.view()
}

export function splitTrace(missed) {
  const s=stage('lost-ack',.2,.58,[24,22,393,233])
  for(const i of [0,1]) {
    const z=i*106-53
    s.tile('caller'+i,[-134,0,z],[55,10,64],blue)
    s.tile('server'+i,[134,0,z],[55,i?38:10,64],i?sea:'#b7cce5')
    s.rod('send'+i,[-130,22,z],[i?125:0,22,z],blue,3,true)
    if(i)s.rod('ack',[125,57,z],[0,57,z],sea,3,true)
    s.ball('lost'+i,[0,i?57:22,z],10,amber)
    s.tag('server'+i,i?'已执行':'未送达',i?sea:amber,18,i?40:-40,102,i===Number(!missed))
  }
  s.tag('caller0','本地',blue,-5,-43,69)
  s.describe('橙点是断开位置，两边都收不到确认','只看本地超时，无法区分发送失败和回执丢失')
  s.panel('对照故障',[['请求丢失','0 次'],['回执丢失','1 次'],['本地记录','都超时',amber]],missed?'请求丢失':'回执丢失')
  return detail('对比两条路径','同样的超时，为什么灯可能已经暗了？','后排的请求在到达之前中断。前排的请求已经执行，断在返回途中。',s.view(),
    '恢复前先查 #7 的执行记录。未送达才需要补发。','这里按编号能读到一致的执行记录。真实实现还要处理仍在执行、读副本滞后、超时重入等情况。',
    ['超时不等于失败','分别追踪请求和回执。执行器能观测到的是等待超时，设备端保存的状态才区分两条路径。','设备端留下的记录',[['请求未到','0 次'],['回执丢失','1 次']]])
}

export function retryView(missed,retry) {
  const s=stage('idempotence',.32,.48,[25,24,392,230])
  const amounts=Array.from({length:4},(_,i)=>recover(false,missed,i))
  amounts.forEach((list,i)=>{
    const x=88*(i-1.5)
    s.tile('row'+i,[x,0,0],[78,7,77],i===retry?blue:'#b2c8e2')
    list.forEach((id,j)=>s.tile('record'+i+j,[x,j*43+28,0],[68,38,67],j?amber:sea))
    s.tag('row'+i,['先查','换号','去重','不去重'][i],i===retry?blue:ink,0,45,75,i===retry)
  })
  s.describe('每块是一次被接受的写入，橙块代表多做一次','绝对设为 30%，重复执行也可能读到 30%')
  s.panel('写入次数',amounts.map((a,i)=>[['先查','换号','去重','无去重'][i],a.length+' 次',a.length>1?amber:sea]),missed?'原请求未到':'原请求已到')
  return detail('对比四个执行日志','亮度一样，写入次数也一样吗？','服务端把操作号、参数和执行结果一起记录。用同一故障重放四种恢复方式。',s.view(),
    missed?'首次请求没有到达，四种方案这次都只写了一次。':'换号和关闭去重都多做了一次。只看亮度，发现不了额外的调用。',
    '设到 30% 是幂等的状态更新，执行次数仍然可能不同。如果操作是再降低 10 个百分点，重复执行会直接改变结果。',
    ['逐一查看接受的编号','把两份编号相同的请求交给不同的服务端。是否检查旧记录，决定了效果会不会重复。','设备写入日志',amounts.map((a,i)=>[['先查','换号','去重','不去重'][i],a.map(v=>'#'+v).join('、')])])
}

// 对同一批被设备接受的操作做两次重放，唯一不同是命令的含义。
export function replayLevels(entries) {
  const absolute=[80],relative=[80]
  for (let i=0;i<entries.length;i++) {
    absolute.push(30)
    relative.push(Math.max(0,relative.at(-1)-50))
  }
  return {absolute,relative}
}

export function replayView(missed,retry) {
  const ids=recover(false,missed,retry)
  const {absolute,relative}=replayLevels(ids)
  const repeat=ids.length===2
  const s=stage('trace-brightness',-.15,.31,[28,28,596,176],660)
  const rows=[absolute,relative].map((seq,i)=>{
    const c=i?amber:sea
    const pos=(j,v)=>[(i-.5)*302+(j-1)*104,1.6*v,0]
    for (const level of [0,30,80]) s.rod('level'+i+level,pos(0,level),pos(2,level),'#b7cbe2',1)
    seq.forEach((v,j)=>{
      const p=pos(j,v),k=i+'-'+j
      s.ball('level-dot'+k,p,9,j?c:blue)
      if(j) {
        const old=pos(j-1,seq[j-1])
        s.grow(old,.32*(j-1),.38*j)
        s.rod('transition'+k,old,p,c,2.7,true)
      }
      s.tag('level-dot'+k,(j?'#'+ids[j-1]+' ':'')+v+'%',j?c:blue,0,j?32:-24,j?90:64,j===ids.length)
    })
    return [i?'每次减 50 点':'设为 30%',...seq.map(v=>v+'%')]
  })
  s.flow(['左边设到 30%','右边减 50 个点',repeat?'相差 30 个点':'都停在 30%'],repeat?amber:sea)
  return detail('重放两种命令','只验收最后的亮度，会漏掉什么？',
    '从 80% 出发，横轴是执行次序。把设备接受的同一份日志分别重放成“设到 30%”和“降低 50 个百分点”。',s.view(),
    repeat?'左边第二次写入后仍是 30%，右边已经降到 0%。重复写入在左边被掩盖了。':
      '两边都只执行一次，结果相同。若回执丢失后另换编号，多写一次就会拉开差距。',
    '这次接受的操作为 '+ids.map(v=>'#'+v).join('、')+'。绝对设值重复执行后状态相同，日志和附带副作用仍然可能重复。相对调整按 max(0, 旧亮度 − 50) 计算。',
    ['先对齐第一次操作','两条指令第一次都从 80% 到 30%。只改变重复执行时如何利用旧值，就能看到幂等性保护了什么。','命令 · 初态 · 每次写入后',rows])
}

// 一条命令仅在设备版本与授权时的一致时提交。重新读取不能偷偷续用旧批准。
export function guardedWrite(expected,current,level) {
  const accepted=expected===current
  return {accepted,level:accepted?30:level,version:current+Number(accepted)}
}

export function versionView(name,changed) {
  const version=changed?4:3, level=changed?60:80
  const result=guardedWrite(3,version,level)
  const s=stage('device-version',.08,.29,[42,27,576,187],660)
  const c=result.accepted?sea:amber
  // 两条时间线，读和写分别落在设备线上的不同位置。
  for (const i of [0,1]) {
    const y=i?-67:67
    s.rod('clock'+i,[-240,y,0],[240,y,0],'#a7bedb',2,true)
    s.tag('clock'+i,i?'设备':'助手',ink,16,-28,70)
  }
  s.rod('read',[-190,-64,0],[-139,62,0],blue,3,true)
  s.ball('known',[-190,-67,0],10,blue)
  s.tag('known','v3 · 80%',blue,-14,35,105,true)
  s.tag('read','读到 v3',blue,0,-31,93)
  s.ball('touch',[0,-67,0],changed?12:6,changed?amber:blue)
  s.tag('touch',changed?'手调至 60%':'无变化',changed?amber:blue,0,33,131,changed)
  s.rod('write',[92,64,0],[150,-56,0],c,3,true)
  s.ball('check',[92,67,0],10,c)
  s.tag('check','要求 v3',c,0,-34,93)
  s.tag('write','当前 v'+version,c,14,36,110,true)
  s.flow(['读 '+name+' v3',changed?'v3 ≠ v4':'v3 = v3',changed?'拦截，保留 60%':'可写入 30%'],c)
  return detail(changed?'插入一次手动调节':'试一次带条件的写入',changed?'读完到写入之间，谁又动了灯？':'查到的亮度能用到什么时候？',
    '这是写入前的模拟。沿两条时间线向右读。助手携带读到的版本 v3，设备在写入时再次核对。',s.view(),
    changed?'用户刚刚手动调过灯。旧请求被拒绝，需要重读并重新确认。':'若有授权且版本一致，设备可写入并把版本加一。现在让用户抢先调一次。',
    '比较和写入必须在设备侧原子完成。版本不匹配意味着前提已经改变。版本校验保护并发修改，操作号去重保护重复提交。这里只模拟两种情况，主任务仍保持 v3。',
    ['读写之间有一段时间','回执能说明读取那一刻的状态。检查版本，可以避免用旧观测覆盖更新的决定。','模拟写入，不改变主任务',[['预期版本','v3'],['写前','v'+version+' · '+level+'%'],['写后','v'+result.version+' · '+result.level+'%']]])
}
