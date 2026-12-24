import { frame as f, choose, note } from './frames.js'
import { ming, xia, admission, replay, reusable, schedule } from './server.js'
import { M,S,P,A,F,U,B,L,C,V, colors,tints, box,dot,ln,arrow,tag,label,times,many,
  title,foot,strip,rows,avatar,mail,ice,pale,sky,gold,mint } from './art.js'

const names=['小明','小红','小李','小夏']
function opening() {
  return avatar(64,68,U)+mail(120,68,405,ming.join('')+'？',pale,ice)+
    arrow(402,114,402,151,sky)+tag(402,195,350,'正在读入问题…',mint,'#184655',58)+
    times(9,i=>box(122+i*45,255,38,11,i<5?mint:ice,5))+
    label(604,71,'9 格',gold,98)
}
function reply(cache,decode) {
  const tokens=decode?[...ming,'有']:ming
  return title(decode?'把「有」接回去，才能预测「雨」':'第一次把整句送进模型')+
    strip(90,tokens,j=>j===9?1:cache?0:3)+
    times(tokens.length,i=>{
      const x=24+612*(i+.5)/tokens.length
      const old=cache&&i<9
      return ln(x,117,x,148,old?C:S,3)+tag(x,169,48,old?'读':'算',old?U:S,old?B:P,37,20)
    })+arrow(292,192,292,249,S)+tag(386,247,136,decode?'有 雨':'有',S,P,51,28)
}
function rack(pool,note) {
  const {size,slots,tables,left}=pool
  const active=[...tables.keys()]
  return many(active,(id,i)=>{
    const x=75+170*i
    return dot(x-49,25,9,colors[id])+label(x+14,25,names[id]+' '+tables.get(id).length*size,colors[id],127,22)
  })+label(592,25,'空 '+left,M,107,22)+
    many(slots,({owners,filled},j)=>{
      const x=13+40*(j%16),y=57+75*Math.floor(j/16)
      const id=owners[0],k=j%size
      const edge=k===0 ? box(x-2,y-4,size*40-3,63,'none',9,id==null?C:colors[id],2) : ''
      return edge+box(x+2,y,31,55,filled?colors[id]:id==null?L:tints[id],5)+
        (owners.length===2 ? box(x+2,y+31,31,24,colors[3],4) : '')+
        (filled?'':id==null?'':ln(x+10,y+36,x+24,y+20,colors[id],2))
    })+label(330,217,'实色已写入　／ 已分配未写入　灰色可用',M,626,20)+foot(note)
}
function pageTable({tables,size}) {
  return [['请求','物理页号（按读取顺序）','映射容量'],
    ...[...tables].map(([id,pages])=>[names[id],pages.map(n=>'P'+n).join(' → '),pages.length*size+' 格'])]
}
function paintTime(chunk) {
  const {timeline,gap}=schedule(chunk)
  return title('一列是一轮　·　每轮最多处理 4 格')+
    many(timeline,({n,write},i)=>{
      const x=148+i*72
      return label(x,70,'第 '+(i+1)+' 轮',M,68,18)+
        times(4,j=>box(x-29+j*15,101,12,43,j<n?A:L,4))+
        tag(x,192,58,write?'写':'等',write?S:M,write?P:L)
    })+label(58,121,'攻略',A,94)+label(58,191,'短回答',S,94)+foot('短回答最长隔 '+gap+' 轮才出一个字')
}
function report(size,match,chunk) {
  const current=replay(size,match),old=replay(16)
  return title('等了几轮才收到首字？')+
    many(names,(name,i)=>{
      const x=190+i*126
      return label(x,76,name,colors[i],101)+tag(x,131,104,old[i]+' 轮',old[i]>1?A:M,old[i]>1?F:L)+
        tag(x,193,104,current[i]+' 轮',current[i]>1?A:S,current[i]>1?F:P)
    })+label(62,131,'最初',M,100)+label(62,193,'现在',S,100)+
    foot('短回答最长间隔　'+schedule(4).gap+' 轮 → '+schedule(chunk).gap+' 轮')
}

export default function infer({page=0,prefix=0,policy=0}={}) {
  const size=page?8:4,match=reusable(size,prefix), chunk=policy?4:3
  const fixed=admission(16), triple=admission(size)
  const release=admission(size,true),solo=admission(size,true,true),joint=admission(size,true,true,match)
  const route=p=>p.ok?'小夏用 '+p.tables.get(3).map(n=>'P'+n).join(' → '):'小夏还在等空页'
  const diff=prefix===1 ? ['请',...xia.slice(1)] : xia
  const first=replay(size,match), ok=first.filter(n=>n===1).length
  const cost='小明、小红、小李各占 '+[0,1,2].map(i=>triple.tables.get(i).length*size).join('、')+' 格。'
  const why='一页 '+size+' 格。先把长度除以页长，向上取整，再乘回页长。'+cost+
    '共用掉 '+(32-triple.left)+' 格，尾页浪费 '+(32-triple.left-21)+' 格。小页节省尾部空间，但页表更长。'
  return [
    [f('接收消息','上线第一天，小李还在等第一个字','先看排在第一位的小明。服务刚收到他的问题，屏幕上还没有回答。',
      opening(),'教学服务器有 32 格空间。每格能记住一个词算过的内容。','这里把输入切成九个教学单位，最后的「天气」算一格。32 格只计这次用于存 K、V 的空间，不计模型权重。问题和天气均为虚构。',{night:true,
      note:note('从空白的回答开始', '小明的问题先到。服务器要读完问题，才能给出第一个字。小李还在队列里，这段等待也要计时。', '先记下两种尺度',
        [['小明的输入','9 格'],['缓存总量','32 格'],['已输出','0 个字']], '这里一格代表一个教学单位。「天气」占一格，实际模型怎样切词取决于词表。')}),
     f('读完这 9 格','第一个字从哪里来？','最后一格读完，就能预测回答的开头。',reply(false,false),
      '小明看到「有」。模型刚才只读了问题，下一个字要把「有」也读进去。','读入整段提示叫预填充（prefill）。在最后一个位置得到下一个词的概率，按策略取出第一个词。之后逐词生成叫解码（decode）。',{
      note:note('第一个字来自哪里', '让九格输入一起经过模型。最后一格看过整个问题，它给出的概率分布就能用来选第一个字。', '预填充结束时',
        [['已算过','9 格'],['选出的字','有'],['接下来读','有']], '一次读完整段提示叫预填充。接下来把刚选出的字送回模型，逐个往后写，叫解码。')})],
    [f('接着写一个字','只多写了一个字，怎么又从头算了一遍？','先让模型每次都读完整句。数一数，哪几格刚才已经算过了？',reply(false,true),
      '为了写出「雨」，这次算了 10 格。其中 9 格的历史和刚才完全一样。','因果注意力让旧位置看不见新词。固定参数和位置时，前九格在每层得到的键和值不会因为后面追加一个词而变化。',{
      note:note('旧的九格会变吗', '要接着写「雨」，模型多读了一个「有」。因果遮罩只允许读前文，旧位置看不到这个新字。', '从头算一次',
        [['重复位置','9 格'],['新增位置','1 格'],['共需投影','10 格']], '模型参数和位置都相同时，前九格每一层的键和值保持不变。这给了我们复用它们的机会。')}),
     f('留下前九格','把算过的内容存下来','蓝格只读旧记录，绿格才做新的计算。',reply(true,true),
      '这次只为「有」新算一格。省了重算，却要给每个人留空间。','留下各层的 K 和 V 就是 KV Cache。这里只比较要新做投影的位置数，从 10 降到 1。新查询仍要读历史，不能据此推断提速十倍。',{
      note:note('把上一步的结果留下', '把每一层算出的键 K 和值 V 留下来。下一步只给新字算新的键和值，再把它们接到末尾。', 'KV 缓存里的位置',
        [['沿用','9 格'],['新增投影','1 格'],['可读取','10 格']], '投影省了九格，新查询仍要读取历史内容。缓存要占空间，速度也未必提高十倍。')})],
    [f('再接两个人','明明有 18 格没用，小李却进不来','回到首字刚出来的时刻。小明写了 9 格，小红写了 5 格，每人提前领了 16 格。',
      rack(fixed,'小李需要 7 格　·　排队中'),'18 格都已经分给了别人。小李连问题都送不进去。',
      '两条请求实际用了 9 + 5 = 14 格，预留了 16 × 2 = 32 格。斜线部分有 7 + 11 = 18 格，不能直接借给第三个人。',{
      note:note('空着的格子归谁', '按人预留整块空间时，小明和小红各占十六格。斜线画出的地方虽没写满，已经分配给这两人。', '两份预留占完 32 格',
        [['小明','16 − 9','余 7'],['小红','16 − 5','余 11'],['能给小李','0 格','等待']], '把分配单位缩小，长起来时再领下一页，就能少占一些用不上的空间。')})],
    [f('改成按页领取','给小李分空间，4 格还是 8 格一页？','写满一页才领下一页。切换页长，看看灰色空位和斜线怎样变化。',
      rack(triple,'小李进来了　·　还可分 '+triple.left+' 格'),cost+'这次选择会带到下一位客人。',why,
      {trace:pageTable(triple),choice:choose('page','每页容量','4 格一页','8 格一页'),
      note:note('最后一页装满了吗', 'PagedAttention 把缓存切成等大的页。每人要几页，就把实际长度除以页长，向上取整。', '每页 '+size+' 格，三人共用 21 格内容',
        [['分配给三人',...Array.from(triple.tables.values(),v=>v.length*size)],['尾页空格',...Array.from(triple.tables.values(),(v,i)=>v.length*size-[9,5,7][i])]], '总共占 '+(32-triple.left)+' 格，还能分配 '+triple.left+' 格。切换页长，比较尾页空格和页数。')})],
    [f('让小红先离开','小红的回答写完了','她的页立刻归还。小明和小李的位置保持不动。',rack(release,'释放 8 格　·　可用 '+release.left+' 格'),
      '小夏带着 9 格新问题来了。先试着给她单独分配。',why+'\n小红释放 8 格，原有空位加上它等于 '+release.left+' 格。连续组批允许下一轮直接补人。',{trace:pageTable(release),
      note:note('写完就把页交回来', '小红先写完了。调度器收回她的页，在下一轮检查是否能把排队的人补进来。', '小夏进来前的空间',
        [['原本可分',triple.left+' 格'],['收回',(release.left-triple.left)+' 格'],['现在可分',release.left+' 格']], '这叫连续批处理。能提前补人，还得看回收的页够不够装下新问题。')}),
     f('接入小夏',solo.ok?'空页不挨着，小夏也进来了':'空着一整页，怎么还不够？','你选了每页 '+size+' 格。小夏需要 '+solo.need+' 格，可用 '+solo.before+' 格。',rack(solo,route(solo)),
      solo.ok?'按页号顺序就能读完 9 格，不用挪动小李。现在一格也分不出去了。':'小夏需要两页，只剩一页。如果她和小明问的几乎一样呢？',
      '页号从 0 开始。'+(solo.ok?'小夏的第 1、2、3 个逻辑页分别映射到物理页 3、4、7。':'9 格要 2 个 8 格页，只有小红归还的 1 页空着。连续组批不能消除容量限制。'),{trace:pageTable(solo),step:2,
      note:note('把分开的页按序读', '小夏有九格输入。先算需要几页，再把逻辑页号映射到实际空闲的物理页。', '每页 '+size+' 格时',
        [['需要',solo.need/size+' 页'],['可用',solo.before/size+' 页'],['分配',solo.ok?solo.tables.get(3).join(' → '):'暂时等待']], solo.ok?'这些页在内存里分散存放。按照页表的顺序读，就能还原完整输入。':'空闲页不足以容纳九格。试试复用已经算过的共同开头。')})],
    [f('对齐两个问题','小夏只改了最后一个词，前八格能借用吗？','回到小夏刚来的瞬间。先核对能否共享，再给她分配空间。',
      rows(prefix===2?'内容相似，但授权范围不同':'从左往右，遇到不同就停',[['小明',ming,()=>0],['小夏',diff,j=>j<match?1:3]],'可以借用 '+match+' 格　·　'+match/size+' 个完整页'),
      match?'八格开头完全一致。小夏可以直接读小明的页，只补算「风力」。':prefix===1?'第一格已经变了。后面即使字形相同，读到的历史也不同。':'同一段内容也要隔离。小夏需要重新计算自己的九格。',
      '这里固定模型、适配器和位置。先核对共享范围，再取最长相同前缀，向下对齐整页。命中 '+match+' 格，新算 '+(9-match)+' 格。页键还必须包含父页信息。所在范围不同就禁止共享。',
      {choice:choose('prefix','共享条件','改句尾','改开头','换授权范围'),
      note:note('只复用连续相同的开头', '从第一个词开始比，到第一个不同的词停下。教学服务器只共享完整页，还要先核对授权范围。', '当前请求能省几格',
        [['页长',size+' 格'],['前缀命中',match+' 格'],['仍需计算',(xia.length-match)+' 格']], prefix===2?'授权范围不同，即使文字相同，也要单独计算。':prefix?'开头变了，后续词看到的历史也变了，不能直接复用。':'最后一个词单独计算。前面的整页可以引用同一份缓存。')}),
     f('按匹配结果分配',joint.ok?'小夏拿到第一个字了':'小夏还得等小李答完','仍然是 '+size+' 格一页。'+(match?'蓝橙两色的格子有两个人在读。':'这一次没有可借的页。'),
      rack(joint,route(joint)),'新增需要 '+joint.need+' 格，入场前有 '+joint.before+' 格。'+(joint.ok?'还剩 '+joint.left+' 格。':'还差 '+(joint.need-joint.before)+' 格。'),
      '新增页数为 ceil(('+xia.length+' − '+match+') ÷ '+size+')。'+(joint.ok?route(joint)+'。每页最后一位读者退出后才能回收。':'入场失败时不占用部分页。下一轮再检查空闲页。'),{trace:pageTable(joint),step:prefix+2,
      note:note('共享后还要几页', '命中的页继续由两个人共同读取。只给余下的词申请新页，分配失败时保留原来空闲的页。', '小夏的入场条件',
        [['分配前',joint.before+' 格'],['新增需求',joint.need+' 格'],['分配后',joint.left+' 格']], joint.ok?'小夏已经入场。等最后一位使用者退出，共享页才可以回收。':'本轮没有足够的空页。换成较小的页，或回去核对哪些前缀可以共享。')})],
    [f('接收整本攻略','有人上传了整本攻略，短回答停了','下一批，空间够了。每轮只能算 4 格，攻略一次占满了连续三轮。',paintTime(4),
      '短回答刚写了一个字，要到第 4 轮才能再出一个字。','独立测试第二批流量。12 格长输入与一个还需写 4 个字的短回答竞争每轮 4 格的预算。长输入独占时，前三轮没有解码机会。',{step:3,
      note:note('显存有空，计算也有空吗', '换一批请求。每轮最多算四格，长攻略有十二格，短回答还要生成四个字。', '长输入先占满每一轮',
        [['第 1 至 3 轮','各读 4 格'],['第 4 轮','短回答续写'],['字间隔','4 轮']], '缓存解决能否放得下。每轮怎样分配计算预算，决定了老用户要等多久。')}),
     f('给短回答留位置','每轮读多少攻略？','试着把一轮中的最后一格留给正在等待的人。',paintTime(chunk),
      chunk===3?'攻略第 4 轮才读完，比原来晚一轮。短回答每轮都有新字。':'攻略第 3 轮就读完了。代价是旧请求连等三轮。','分块预填充把 12 格分成若干批。每轮先读 '+chunk+' 格，剩余位置供旧请求解码。最长字间隔为 '+schedule(chunk).gap+' 轮。这里按轮计时，不等同于真实 GPU 耗时。',
      {choice:choose('policy','每轮读入','读 3 格，写 1 格','优先读 4 格'),step:4,
      note:note('给正在回答的人留一格', '改变每轮新读入的格数。余下的预算可以给正在生成的短回答，观察两条时间线怎么一起变。', '每轮共 4 格预算',
        [['读入',chunk+' 格'],['攻略读完','第 '+Math.ceil(12/chunk)+' 轮'],['最长字间隔',schedule(chunk).gap+' 轮']], policy?'攻略先读完了，短回答要等到第四轮才能接着写。':'这叫分块预填充。长输入多读一轮，短回答能每轮接着写。')})],
    [f('重放两批请求','让同一批人再来一次，谁还在排队？','沿用你的设置，每页 '+size+' 格、共享 '+match+' 格，每轮读攻略 '+chunk+' 格。',report(size,match,chunk),
      '小李从等 5 轮变成等 1 轮。首轮就收到字的有 '+ok+' 人，原来只有 2 人。'+(ok<4?'小夏还要多等一轮。':'下一条是个提醒委托。'),
      '第一批按到达顺序服务。小明、小红、小李第 1 轮到，小夏第 2 轮到。各需 4、1、2、4 轮，首轮末返回首字。假设读入算力足够，生成时尾页够用。\n最初按 16 格整批入场，等最慢的小明结束才换批。调整后每一轮都检查余量。四人的首字等待为 '+first.join('、')+' 轮。第二批只测短回答最长字间隔，结果是 '+schedule(chunk).gap+' 轮。',{
      note:note('把首字和后续字分开量', '重放两批请求。第一批记录从到达到收到首字要多久，第二批记录两个字之间最长等多久。', '沿用刚才选择的设置',
        [['小李首字',first[2]+' 轮'],['首轮收到字',ok+' 人'],['最长字间隔',schedule(chunk).gap+' 轮']], '缩短排队和减少生成停顿需要不同的调整。这里按轮比较，实际部署还要测每轮耗时。')})]
  ]
}
