import { stage,range } from '../basic/volume.js'
import { blue,sea,amber,violet,ink } from './art.js'
import { note } from './frames.js'
import { closeup } from './teaching.js'

const pale='#b9cee9'

// 查询编号只标明来源。两列依次比目的地和日期，只有相同的字段才能合上。
export function reportView(report) {
  const s=stage('check-ticket',-.32,.55,[48,28,342,231])
  const ticket=['杭州','19 日'], forecast=['杭州',report?'20 日':'19 日']
  const tests=ticket.map((value,i)=>value===forecast[i]), hits=tests.filter(Boolean).length
  const ok=hits===tests.length, color=ok?sea:amber
  range(2,i=>{
    const x=i*139-70, dx=tests[i]?0:49, c=tests[i]?sea:amber
    s.tile('ticket'+i,[x,-43,14],[109,19,66],blue)
    s.tile('evidence'+i,[x+dx,48,14],[109,19,66],c)
    s.grow([x+dx,98,-28],0,.64)
    s.rod('key'+i,[x,-34,14],[x,tests[i]?39:-2,14],c,7)
    if(!tests[i]) s.rod('off',[x+dx,37,14],[x+dx,5,14],c,7)
    s.tag('ticket'+i,ticket[i],blue,0,32,76)
    s.tag('evidence'+i,forecast[i],c,0,-32,76,true)
  })
  s.describe('上排读预报，下排读车票，逐项核对',
    ok?'杭州且同日 → 可以用「有雨」':'日期错开一天 → 排除「晴」',color)
  s.panel('这份能用吗',[['来源','#6',blue],['城市','相同',sea],['日期',ok?'相同':'不同',color]],hits+' / 2 项吻合',color)
  return closeup('把预报和车票对齐','都是 #6 返回的，哪条能回答这次提问？',
    '车票给了两个条件。把同一列的两条记录放到一起，只有城市和日期都能对上，才能继续判断天气。',s.view(),
    ok?'出发当天预报有雨，接下来还要检查助手能做什么。':'20 日是晴天，这条记录无法证明 19 日的天气。',
    note('从返回结果里筛出证据','调用编号把工具的返回值送回正确的提问。对其中每条记录，还要核对任务要求的字段。','同一次查询的第 '+(report+1)+' 条记录',
      ticket.map((field,i)=>[i?'日期':'城市',field+' ↔ '+forecast[i],tests[i]?'相同':'不同']),
      '这里要求两个条件同时满足。即使其中一个对上了，也不能用隔天的天气替代。'),
    '教学数据来自一次模拟调用。先匹配调用编号，再用目的地和出发日期过滤返回值。用筛出的记录判断是否下雨，写入日历需要另行授权。')
}

// 同一段客户端日志，按发送、远端提交、回执的顺序展开。未知时不提前展示日历。
export function splitTrace(mode) {
  const s=stage('delivery',.22,.62,[28,29,380,230])
  const known=mode!==0, saved=mode===2, color=saved?sea:amber
  const state=!known?'未知':saved?'1 条':'0 条'
  const a=[-135,7,62], b=[-20,7,-58], c=[53,7,-58], d=[147,7,62]
  for(const [id,z] of [['assistant',62],['calendar',-58]]) {
    s.tile(id,[0,-9,z],[362,11,47],pale)
    s.rod('time'+id,[-170,-2,z],[173,-2,z],ink,1,true)
  }
  s.ball('sent',a,14,blue)
  s.tag('sent','发出 #7',blue,-15,34,87,true)
  s.ball('wait',d,14,amber)
  s.tag('wait','超时',amber,8,32,67,true)
  if(known) {
    const stop=saved?[96,8,2]:[-82,8,4]
    s.rod('request',a,saved?b:stop,blue,3,true)
    if(saved) {
      s.tile('write',[15,10,-58],[75,26,42],sea)
      s.tag('write','已写 1 条',sea,-42,-33,109,true)
      s.rod('ack',c,stop,sea,3,true)
    }
    s.ball('lost',stop,10,amber)
    s.tag('lost',saved?'回执丢了':'请求丢了',amber,saved?39:-28,-33,106)
  } else {
    s.tile('hidden',[5,8,-58],[134,22,43],violet,.45)
    s.tag('hidden','日历未知',violet,0,-34,106)
  }
  s.describe('前排是助手，后排是日历，时间向右走',
    ['没等到回执 → 不能断定没写入','请求没到日历 → 还没有提醒','写入后才断线 → 已有一条提醒'][mode],known?color:violet)
  s.panel('同一条超时日志',[['已发送','#7',blue],['收到回执','否',amber],['日历',state,known?color:violet]],
    known?saved?'盲目补写有风险':'需要补写':'需要查证',known?color:violet)
  return closeup('分开看两端日志','断线发生在日历写入之前，还是之后？',
    '从左边的蓝点出发。前排的两个点始终相同。'+(known?'跟随连线，找到请求或回执消失的位置。':'后排是助手仅凭这条日志看不到的部分。'),s.view(),
    ['两种历史都能产生这条日志。先找到丢失的是哪一条消息。','日历根本没收到 #7。什么都不做就会漏掉提醒。','日历已经保存 #7。此时换个编号重试，可能多响一次。'][mode],
    note('把事实和推测分开','本地只保存了发送意图和超时记录。这里用模拟器打开另一端的日志，对照一次断线的后果。','把两边能看到的结果合在一起',
      [['请求送达',known?saved?'是':'否':'未知'],['日历已存',state],['助手收到回执','否']],
      '超时之后，助手可以用原编号查询外部结果。目标服务支持按编号去重时，也可以带着原编号重试。'),
    '本例只有一条写请求。日历保存事务发生在成功回执之前。未知代表没有足够证据，不能根据超时把已写入条数直接记成零。')
}

const methods=['先查再补','换成 #8','沿用 #7','同号不去重']
export function compareRetries(missed,retry,recover) {
  // 所有策略都从同一断线现场独立重放，不把上次试验产生的条目带到下一次。
  const s=stage('retry-counts',.29,.55,[32,22,380,238])
  const results=methods.map((_,i)=>recover(false,missed,i))
  const ids=results[retry], prev=Number(!missed), delta=ids.length-prev
  const color=ids.length===1?sea:amber
  results.forEach((list,i)=>{
    const x=(i-1.5)*92, active=i===retry
    s.tile('base'+i,[x,-37,0],[89,8,92],active?blue:pale)
    list.forEach((id,j)=>{
      const y=-12+48*j, key='row'+i+'-'+j
      s.tile(key,[x,y,0],[76,38,78],active?(j?amber:sea):pale,active?1:.65)
      if(j>=prev)s.grow([x,92,0],j*.25,.69+j*.25)
      if(active)s.tag(key,'#'+id,j?amber:sea,0,j?-37:32,51,true)
    })
    if(!active)s.tag('row'+i+'-'+(list.length-1),['先查','换号','去重','不去重'][i],ink,0,-45,70)
  })
  s.describe('每块是一条，彩色列标出提醒的编号',
    methods[retry]+'　原有 '+prev+' + 新增 '+delta+' = '+ids.length+' 条',color)
  s.panel('只重放这一次',[['重启前',prev+' 条'],['新增',delta+' 条',color],['回读',ids.length+' 条',color]],ids.length===1?'符合委托':'多写了 1 条',color)
  return closeup('比较四种结果',missed?'这次只有一条，下次也能保证吗？':'同一条 #7，为什么还会多响一次？',
    '四列都从'+(missed?'请求丢失':'回执丢失')+'开始。看亮起的这一列，数数重启前后日历里多了几条。',s.view(),
    ['先用 #7 查询，找到原记录就停止，查不到才补写。','换成 #8 后，日历会把它当成新的委托。','日历按 #7 去重，相同请求只保留一次写入。','日历没查重，同一个编号每到一次就新增一次。'][retry],
    note('编号要和服务端的规则配合','每种办法各试一次，初始日历里有 '+prev+' 条。比较日历最终返回的编号，两个相同编号也可能对应两条记录。','四次独立的重放',
      results.map((list,i)=>[methods[i],list.map(id=>'#'+id).join('、'),list.length+' 条']),
      missed?'请求根本没到时，四种策略碰巧都写了一次。再看回执丢失，就能发现区别。':'只授权一次，应该只读回一条。用同一把幂等键重试，还需要日历把查重和写入一起完成。'),
    '这里用委托号充当幂等键，假定参数相同、记录未过期。先查再补的例子假设串行且查询能看到最新写入。并发时仍需服务端原子去重。')
}
