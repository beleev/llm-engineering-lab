import { choose, note } from './frames.js'
import { lesson as f,diagram } from './teaching.js'
import { cacheWork, kvView, pageMap, scheduleView } from './paging.js'
import { kvBytes, kvHeads } from '../calculations.js'
import { ming, xia, admission, replay, reusable, schedule } from './server.js'
import { ink,gray,blue,sea,violet,amber,white,ceramic,glass,palette,part,tap,local,
  key,deck,robot,chip,cable,shadow,slab,box,dot,path,ln,label,times,many,caption } from './art.js'

const names=['小明','小红','小李','小夏']
function person(id,x,y,s=1) {
  const c=palette[id]
  return part('person'+id,local(x,y,s,shadow(0,31,43,9)+
    path('M-28 25 Q-29 -1 0 -1 Q29 -1 28 25 Q0 36 -28 25Z','none',0,'',c)+
    dot(0,-12,19,'#ffcb97','#fff9',2)+
    path('M-19 -13 Q-24 -38 2 -34 Q24 -31 19 -11 Q8 -14 4 -24 Q-10 -13 -19 -13Z','none',0,'',ink)+
    dot(-7,-11,2.4,ink)+dot(7,-11,2.4,ink)+path('M-4 -4q4 3 8 0',ink,1.6)+ln(-8,13,8,13,white,3)))
}
function opening() {
  return deck(violet)+person(0,73,54,.91)+key(286,53,ming.join('')+'？',346,54,blue,white,23)+
    person(1,90,165,.87)+person(2,182,165,.87)+
    label(90,219,'小红',sea,91,19)+label(182,219,'小李',violet,91,19)+
    cable(291,89,330,137,blue)+chip(396,153,.83,violet)+robot(561,159,.79)+
    label(555,52,'等首字',ink,128,21)+times(9,i=>part('token'+i,slab(255+i*31,218,25,10,i<5?violet:'#bfd0e3',4,2)))
}
// 每个紫色方块代表一个查询头，同一组的连线汇到同一对 K、V。
function stored(heads) {
  const perGroup=32/heads, x=j=>104+j*11, center=j=>x((j+.5)*perGroup-.5)
  const pairWidth=heads===32?9:18
  return label(73,146,'Q',violet,32,19)+
    times(32,j=>box(x(j)-4.5,138,9,16,violet,3)+
      ln(x(j),155,center(Math.floor(j/perGroup)),181,'#93a6c1',1.6))+
    many(['K','V'],(s,i)=>{
      const c=i?sea:blue,y=193+i*26
      return label(73,y,s,c,32,19)+times(heads,j=>box(center(j)-pairWidth/2,y-10,pairWidth,20,c,3))
    })+part('answer',key(540,147,'有 雨',122,36,sea,white,23))+
    label(540,190,heads+' 组键和值',ink,158,18)+label(540,218,kvBytes(1,heads)/1024+' KiB / 格',ink,161,19)
}
function reply(decode,heads) {
  const tokens=decode?[...ming,'有']:ming
  return deck(violet)+many(tokens,(word,i)=>{
    const x=51+i*62,old=heads && i<9,c=old?blue:i===9?sea:amber
    return part('token'+i,key(x,35,word,54,48,c,white,22))+
      ln(x,66,x,85,c,3)+key(x,106,old?'读':'算',46,35,ceramic,c,20)
  })+(heads?stored(heads):chip(137,184,.57,violet)+
    label(325,186,'计算 '+tokens.length+' 格',ink,225,22)+
    cable(434,184,477,184,sea)+part('answer',key(546,184,decode?'有 雨':'有',122,52,sea,white,26)))
}
// 同一页框和物理地址保持原位。双人读取时才出现橙色下沿。
function rack(pool,note,inspect=false) {
  const {size,slots,tables,left}=pool
  const fixed=size===16
  const positions=[79,219,359,499]
  return many(names,(name,id)=>{
    const allocated=tables.get(id),x=positions[id]
    if(!allocated && !(fixed&&id===2)) return ''
    const guest=person(id,x-43,31,.63)+label(x+20,32,name+' '+(allocated?allocated.length*size:'等'),palette[id],89,19)
    return fixed&&id===2?tap(1,guest):guest
  })+label(601,31,'空 '+left,gray,95,19)+
    part('bank',slab(7,66,646,154,glass,18,6))+
    many(slots,({owners,filled},j)=>{
      const x=20+39*(j%16),y=78+73*Math.floor(j/16),id=owners[0],k=j%size
      const c=id==null?'#c9d6e7':palette[id]
      const page=j/size
      const edge=k===0?box(x,y,size*39-4,59,'#edf5ff',7,c,2)+
        label(x+size*19.5-2,y+47,'P'+page,ink,size*39-9,16):''
      const empty=id!=null&&!filled
      const cell=slab(x+3,y+4,29,28,filled?c:empty&&inspect?'#ffe5b2':'#c9d6e7',5,3)+
        (empty?ln(x+11,y+26,x+24,y+10,inspect?amber:c,3):'')+
        (owners.length===2?box(x+3,y+22,29,10,palette[3],3):'')
      return edge+part('cell'+j+'-'+owners.join('')+(filled?'f':''),cell)
    })+part('status',caption(inspect?'斜线的 18 格已有主人　·　小李拿不到 7 格':note,inspect||note.includes('等')||fixed?amber:sea))
}
function prefixRows(diff,prefix,match,size) {
  return label(330,24,prefix===2?'授权范围不同，不能共用':'从左向右核对，遇到不同就停',ink,565,23)+
    many([ming,diff],(tokens,i)=>{
      const y=82+i*114
      return person(i?3:0,43,y,.78)+many(tokens,(v,j)=>{
        const x=114+j*61,c=!i?blue:j<match?sea:amber
        return (i?ln(x,118,x,161,j<match?sea:'#cad4df',j<match?4:2,'5 4'):'')+
          part('word'+i+'-'+j,key(x,y,v,56,55,c,white,23))
      })
    })+caption('可以借用 '+match+' 格　·　'+match/size+' 个完整页',match?sea:amber)
}
function pageTable({tables,size}) {
  return [['请求','物理页号（按读取顺序）','映射容量'],
    ...[...tables].map(([id,pages])=>[names[id],pages.map(n=>'P'+n).join(' → '),pages.length*size+' 格'])]
}
function paintTime(chunk) {
  const {timeline,gap}=schedule(chunk)
  let written=0, read=0
  return label(331,27,'一列是一轮　·　每轮最多算 4 格',ink,578,21)+
    slab(106,53,540,169,glass,16,6)+
    many(timeline,({n,write},i)=>{
      const x=106+(i+.5)*540/timeline.length
      return label(x,79,'第 '+(i+1)+' 轮',white,70,17)+
        times(4,j=>j<n?part('book'+read++,slab(x-30+j*16,109,13,36,amber,3,2)):
          box(x-30+j*16,109,13,36,'#60779c',3))+
        (write?part('reply'+written,key(x,182,'记得带伞'[written++],56,41,sea,white,22)):key(x,182,'等',56,41,gray,white,19))
    })+label(56,126,'攻略',amber,87,21)+label(56,185,'短回答',sea,90,21)+
    caption('短回答最长隔 '+gap+' 轮才出一个字',gap===1?sea:amber)
}
function report(size,match,chunk) {
  const current=replay(size,match),old=replay(16)
  return label(325,21,'等了几轮才收到首字？',ink,577,21)+
    many(names,(name,i)=>{
      const x=183+i*126
      return person(i,x-26,70,.65)+label(x+26,70,name,palette[i],58,19)+
        key(x,129,old[i]+' 轮',104,43,ceramic,old[i]>1?amber:gray)+
        key(x,196,current[i]+' 轮',104,49,current[i]>1?amber:sea,white)
    })+label(65,129,'最初',gray,104,21)+label(65,196,'现在',sea,104,21)+
    caption('短回答最长间隔　'+schedule(4).gap+' 轮 → '+schedule(chunk).gap+' 轮')
}

export default function infer({sharing=0,inspect=0,page=0,prefix=0,policy=0}={}) {
  const heads=kvHeads[sharing], kib=kvBytes(1,heads)/1024, mib=kvBytes(4096,heads)/2**20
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
      diagram(opening(),'小明的问题先进队','从到达到首字都算等待'),'教学服务器有 32 格空间。每格能记住一个词算过的内容。','这里把输入切成九个教学单位，最后的「天气」算一格。32 格只计这次用于存 K、V 的空间，不计模型权重。问题和天气均为虚构。',{
      note:note('从空白的回答开始', '小明的问题先到。服务器要读完问题，才能给出第一个字。小李还在队列里，这段等待也要计时。', '先记下两种尺度',
        [['小明的输入','9 格'],['缓存总量','32 格'],['已输出','0 个字']], '这里一格代表一个教学单位。「天气」占一格，实际模型怎样切词取决于词表。')}),
     f('读完这 9 格','第一个字从哪里来？','最后一格读完，就能预测回答的开头。',diagram(reply(false),'最后一格已经读过整个提问','用第 9 格预测出「有」',sea),
      '小明看到「有」。模型刚才只读了问题，下一个字要把「有」也读进去。','读入整段提示叫预填充（prefill）。在最后一个位置得到下一个词的概率，按策略取出第一个词。之后逐词生成叫解码（decode）。',{
      note:note('第一个字来自哪里', '让九格输入一起经过模型。最后一格看过整个问题，它给出的概率分布就能用来选第一个字。', '预填充结束时',
        [['已算过','9 格'],['选出的字','有'],['接下来读','有']], '一次读完整段提示叫预填充。接下来把刚选出的字送回模型，逐个往后写，叫解码。')})],
    [f('接着写一个字','只多写了一个字，怎么又从头算了一遍？','先让模型每次都读完整句。数一数，哪几格刚才已经算过了？',diagram(reply(true),'想写出「雨」，先读回「有」','重算 9 格，新增 1 格',amber),
      '为了写出「雨」，这次算了 10 格。其中 9 格的历史和刚才完全一样。','因果注意力让旧位置看不见新词。固定参数和位置时，前九格在每层得到的键和值不会因为后面追加一个词而变化。',{
      closeups:[cacheWork()],note:note('旧的九格会变吗', '要接着写「雨」，模型多读了一个「有」。因果遮罩只允许读前文，旧位置看不到这个新字。', '从头算一次',
        [['重复位置','9 格'],['新增位置','1 格'],['共需投影','10 格']], '模型参数和位置都相同时，前九格每一层的键和值保持不变。这给了我们复用它们的机会。')}),
     f('留下前九格','只新算一格，要为历史留多少空间？','读九格旧记录，只给「有」新算一格。看紫色的查询头怎样共用下面的键和值。',diagram(reply(true,heads),'紫色的 32 个查询头都还在',heads+' 组键值，每格 '+kib+' KiB',violet),
      '固定 32 个查询头。'+(heads===32?'每个头各存一组':heads===1?'全部共享一组':'每 4 个头共享一组')+'，缓存 4096 格需要 '+mib+' MiB。',
      '每层为每个位置保存 K 和 V。每格共 2 × '+heads+' 个 KV 头 × 128 维 × 32 层 × 2 字节 = '+kib+' KiB。只计单条序列的 KV 数据。这里比较三种模型结构，固定示例文字，实际切换结构需要相应权重。',{
      closeups:[kvView(heads)],choice:choose('sharing','每层的键值组数','MHA · 32','GQA · 8','MQA · 1'),labSteps:{'infer-kv-footprint':sharing+1},
      trace:[['缓存位置','组数 / 层','缓存量'],...[1,10,4096].map(n=>[n,heads,n===4096?mib+' MiB':n*kib+' KiB'])],
      note:note('共享键和值，节省多少显存','紫色的查询头 Q 始终有 32 个。线汇在一起的头共用一个键 K 和一个值 V，各有 128 个数。','32 层，每个数 2 字节',
        [['每组每层','512 字节'],['一个位置',kib+' KiB'],['4096 个位置',mib+' MiB']],
        '每层只给新字算新的键和值，查询仍要读取历史。'+(heads===32?'切到 GQA，看看四个头如何共用一组。':'缓存缩小到原来的 1/'+(32/heads)+'。真实速度还受其他计算影响。'))})],
    [f('再接两个人','明明有 18 格没用，小李却进不来','回到首字刚出来的时刻。小明写了 9 格，小红写了 5 格，每人提前领了 16 格。',
      diagram(rack(fixed,'小李需要 7 格　·　排队中',inspect),'空着的 18 格已划给前两人',inspect?'小李缺 7 格，只能等':'32 − 2 × 16 = 0 格',violet),inspect?'格子还没写满，但使用权已经给了小明和小红。':'小李需要 7 格。试着从空白格里拨给他。',
      '两条请求实际用了 9 + 5 = 14 格，预留了 16 × 2 = 32 格。斜线部分有 7 + 11 = 18 格，不能直接借给第三个人。',{
      choice:choose('inspect','小李的请求','看分配','试着接入小李'),
      note:note('空着的格子归谁', '按人预留整块空间时，小明和小红各占十六格。斜线画出的地方虽没写满，已经分配给这两人。', '两份预留占完 32 格',
        [['小明','16 − 9','余 7'],['小红','16 − 5','余 11'],['能给小李','0 格','等待']], '把分配单位缩小，长起来时再领下一页，就能少占一些用不上的空间。')})],
    [f('改成按页领取','给小李分空间，4 格还是 8 格一页？','写满一页才领下一页。斜线是已分配的空位，灰格可以另分给别人。',
      diagram(rack(triple,'小李进来了　·　还可分 '+triple.left+' 格'),'三个人实际写入 21 格','尾页还占 '+(11-triple.left)+' 格，空闲 '+triple.left+' 格',sea),cost+'这次选择会带到下一位客人。',why,
      {trace:pageTable(triple),resume:'按 '+size+' 格一页继续',choice:choose('page','每页容量','4 格一页','8 格一页'),
      note:note('最后一页装满了吗', 'PagedAttention 把缓存切成等大的页。每人要几页，就把实际长度除以页长，向上取整。', '每页 '+size+' 格，三人共用 21 格内容',
        [['分配给三人',...Array.from(triple.tables.values(),v=>v.length*size)],['尾页空格',...Array.from(triple.tables.values(),(v,i)=>v.length*size-[9,5,7][i])]], '总共占 '+(32-triple.left)+' 格，还能分配 '+triple.left+' 格。切换页长，比较尾页空格和页数。')})],
    [f('让小红先离开','小红的回答写完了','她的页立刻归还。小明和小李的位置保持不动。',diagram(rack(release,'释放 8 格　·　可用 '+release.left+' 格'),'小红离开，归还 '+8/size+' 页',triple.left+' + 8 = '+release.left+' 格可分',sea),
      '小夏带着 9 格新问题来了。先试着给她单独分配。',why+'\n小红释放 8 格，原有空位加上它等于 '+release.left+' 格。连续组批允许下一轮直接补人。',{trace:pageTable(release),
      note:note('写完就把页交回来', '小红先写完了。调度器收回她的页，在下一轮检查是否能把排队的人补进来。', '小夏进来前的空间',
        [['原本可分',triple.left+' 格'],['收回',(release.left-triple.left)+' 格'],['现在可分',release.left+' 格']], '这叫连续批处理。能提前补人，还得看回收的页够不够装下新问题。')}),
     f('接入小夏',solo.ok?'空页不挨着，小夏也进来了':'空着一整页，怎么还不够？','你选了每页 '+size+' 格。小夏需要 '+solo.need+' 格，可用 '+solo.before+' 格。',diagram(rack(solo,route(solo)),'小夏的 9 格要向上取整','要 '+solo.need/size+' 页，空着 '+solo.before/size+' 页',solo.ok?sea:violet),
      solo.ok?'按页号顺序就能读完 9 格，不用挪动小李。现在一格也分不出去了。':'小夏需要两页，只剩一页。如果她和小明问的几乎一样呢？',
      '页号从 0 开始。'+(solo.ok?'小夏的第 1、2、3 个逻辑页分别映射到物理页 3、4、7。':'9 格要 2 个 8 格页，只有小红归还的 1 页空着。连续组批不能消除容量限制。'),{closeups:[pageMap(solo,0)],trace:pageTable(solo),step:2,
      note:note('把分开的页按序读', '小夏有九格输入。先算需要几页，再把逻辑页号映射到实际空闲的物理页。', '每页 '+size+' 格时',
        [['需要',solo.need/size+' 页'],['可用',solo.before/size+' 页'],['分配',solo.ok?solo.tables.get(3).join(' → '):'暂时等待']], solo.ok?'这些页在内存里分散存放。按照页表的顺序读，就能还原完整输入。':'空闲页不足以容纳九格。试试复用已经算过的共同开头。')})],
    [f('对齐两个问题','小夏只改了最后一个词，前八格能借用吗？','回到小夏刚来的瞬间。先核对能否共享，再给她分配空间。',
      diagram(prefixRows(diff,prefix,match,size),['前八格相同，且允许共读','第一个字就不同','共享范围不一样'][prefix],'复用 '+match+' 格，新算 '+(9-match)+' 格',match?sea:amber),
      match?'八格开头完全一致。小夏可以直接读小明的页，只补算「风力」。':prefix===1?'第一格已经变了。后面即使字形相同，读到的历史也不同。':'同一段内容也要隔离。小夏需要重新计算自己的九格。',
      '这里固定模型、适配器和位置。先核对共享范围，再取最长相同前缀，向下对齐整页。命中 '+match+' 格，新算 '+(9-match)+' 格。页键还必须包含父页信息。所在范围不同就禁止共享。',
      {resume:match?'复用 '+match+' 格':'从头分配',choice:choose('prefix','共享条件','改句尾','改开头','换授权范围'),
      note:note('只复用连续相同的开头', '从第一个词开始比，到第一个不同的词停下。教学服务器只共享完整页，还要先核对授权范围。', '当前请求能省几格',
        [['页长',size+' 格'],['前缀命中',match+' 格'],['仍需计算',(xia.length-match)+' 格']], prefix===2?'授权范围不同，即使文字相同，也要单独计算。':prefix?'开头变了，后续词看到的历史也变了，不能直接复用。':'最后一个词单独计算。前面的整页可以引用同一份缓存。')}),
     f('按匹配结果分配',joint.ok?'小夏拿到第一个字了':'小夏还得等小李答完','仍然是 '+size+' 格一页。'+(match?'蓝橙两色的格子有两个人在读。':'这一次没有可借的页。'),
      diagram(rack(joint,route(joint)),'再给剩下的 '+(9-match)+' 格找位置',joint.ok?'领 '+joint.need/size+' 页，还剩 '+joint.left/size+' 页':'还差 '+(joint.need-joint.before)/size+' 页，继续等',joint.ok?sea:amber),'新增需要 '+joint.need+' 格，入场前有 '+joint.before+' 格。'+(joint.ok?'还剩 '+joint.left+' 格。':'还差 '+(joint.need-joint.before)+' 格。'),
      '新增页数为 ceil(('+xia.length+' − '+match+') ÷ '+size+')。'+(joint.ok?route(joint)+'。每页最后一位读者退出后才能回收。':'入场失败时不占用部分页。下一轮再检查空闲页。'),{closeups:[pageMap(joint,match)],trace:pageTable(joint),step:prefix+2,
      note:note('共享后还要几页', '命中的页继续由两个人共同读取。只给余下的词申请新页，分配失败时保留原来空闲的页。', '小夏的入场条件',
        [['分配前',joint.before+' 格'],['新增需求',joint.need+' 格'],['分配后',joint.left+' 格']], joint.ok?'小夏已经入场。等最后一位使用者退出，共享页才可以回收。':'本轮没有足够的空页。换成较小的页，或回去核对哪些前缀可以共享。')})],
    [f('接收整本攻略','有人上传了整本攻略，短回答停了','下一批，空间够了。每轮只能算 4 格，攻略一次占满了连续三轮。',diagram(paintTime(4),'前三轮，攻略每轮都占满 4 格','短回答等到第 4 轮',amber),
      '短回答刚写了一个字，要到第 4 轮才能再出一个字。','独立测试第二批流量。12 格长输入与一个还需写 4 个字的短回答竞争每轮 4 格的预算。长输入独占时，前三轮没有解码机会。',{step:3,
      note:note('显存有空，计算也有空吗', '换一批请求。每轮最多算四格，长攻略有十二格，短回答还要生成四个字。', '长输入先占满每一轮',
        [['第 1 至 3 轮','各读 4 格'],['第 4 轮','短回答续写'],['字间隔','4 轮']], '缓存解决能否放得下。每轮怎样分配计算预算，决定了老用户要等多久。')}),
     f('给短回答留位置','每轮读多少攻略？','试着把一轮中的最后一格留给正在等待的人。',diagram(paintTime(chunk),'每轮给攻略 '+chunk+' 格','两字间最长等 '+schedule(chunk).gap+' 轮',chunk===3?sea:amber),
      chunk===3?'攻略第 4 轮才读完，比原来晚一轮。短回答每轮都有新字。':'攻略第 3 轮就读完了。代价是旧请求连等三轮。','分块预填充把 12 格分成若干批。每轮先读 '+chunk+' 格，剩余位置供旧请求解码。最长字间隔为 '+schedule(chunk).gap+' 轮。这里按轮计时，不等同于真实 GPU 耗时。',
      {resume:'按每轮 '+chunk+' 格重放',closeups:[scheduleView(chunk)],choice:choose('policy','每轮读入','读 3 格，写 1 格','优先读 4 格'),step:4,
      note:note('给正在回答的人留一格', '改变每轮新读入的格数。余下的预算可以给正在生成的短回答，观察两条时间线怎么一起变。', '每轮共 4 格预算',
        [['读入',chunk+' 格'],['攻略读完','第 '+Math.ceil(12/chunk)+' 轮'],['最长字间隔',schedule(chunk).gap+' 轮']], policy?'攻略先读完了，短回答要等到第四轮才能接着写。':'这叫分块预填充。长输入多读一轮，短回答能每轮接着写。')})],
    [f('重放两批请求','让同一批人再来一次，谁还在排队？','沿用你的设置，每页 '+size+' 格、共享 '+match+' 格，每轮读攻略 '+chunk+' 格。',diagram(report(size,match,chunk),'首轮出字 '+ok+' 人，共 4 人','续写最长间隔 '+schedule(chunk).gap+' 轮',sea),
      '小李从等 5 轮变成等 1 轮。首轮就收到字的有 '+ok+' 人，原来只有 2 人。'+(ok<4?'小夏还要多等一轮。':'下一条是个提醒委托。'),
      '第一批按到达顺序服务。小明、小红、小李第 1 轮到，小夏第 2 轮到。各需 4、1、2、4 轮，首轮末返回首字。假设读入算力足够，生成时尾页够用。\n最初按 16 格整批入场，等最慢的小明结束才换批。调整后每一轮都检查余量。四人的首字等待为 '+first.join('、')+' 轮。第二批只测短回答最长字间隔，结果是 '+schedule(chunk).gap+' 轮。',{
      note:note('把首字和后续字分开量', '重放两批请求。第一批记录从到达到收到首字要多久，第二批记录两个字之间最长等多久。', '沿用刚才选择的设置',
        [['小李首字',first[2]+' 轮'],['首轮收到字',ok+' 人'],['最长字间隔',schedule(chunk).gap+' 轮']], '缩短排队和减少生成停顿需要不同的调整。这里按轮比较，实际部署还要测每轮耗时。')})]
  ]
}
