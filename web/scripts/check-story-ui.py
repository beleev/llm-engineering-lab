"""检查故事分支、技术实验返回、离线布局和内嵌/展开切换。"""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


STAGES = ['basic', 'models', 'train', 'finetune', 'infer', 'agent']
# 从默认设置开始，不点图中的按钮。逐页确认所有可选项都能从底部走到。
NEXT_ONLY = """() => {
  const $ = selector => document.querySelector(selector)
  let shots=0, steps=0
  do {
    const hash=location.hash, seen=new Set()
    const buttons=document.querySelectorAll('#control [data-choice]').length
    if (++steps>30) throw Error(hash+' 主线导航循环')
    for (;;) {
      if (++shots>100 || location.hash!==hash) throw Error(hash+' 导航跳页或循环')
      if (!$('#sketch [data-description]')) throw Error(hash+' 缺少图内说明')
      const chosen=$('#control button[aria-pressed=true]')
      if (chosen) seen.add(chosen.textContent)
      if (!$('#next').hasAttribute('data-within')) break
      $('#next').click()
    }
    if (buttons!==seen.size) throw Error(hash+' 下一步漏掉条件 '+[...seen])
    if ($('.track').getAttribute('aria-valuenow')===$('.track').getAttribute('aria-valuemax')) break
    $('#next').click()
  } while (true)
  return [steps,shots]
}"""

WALK = """() => {
  const $ = s=>document.querySelector(s)
  const all = s=>Array.from(document.querySelectorAll(s))
  function check(cond,why) {
    if (!cond) throw Error(location.hash+' '+why)
  }
  function geometry(svg) {
    // 取屏幕坐标再转回主画布，兼容嵌套 SVG、缩放和组变换。
    const inverse=svg.getScreenCTM().inverse()
    const bounds = el => {
      const r=el.getBoundingClientRect()
      const a=new DOMPoint(r.left,r.top).matrixTransform(inverse)
      const b=new DOMPoint(r.right,r.bottom).matrixTransform(inverse)
      return {x:a.x,y:a.y,width:b.x-a.x,height:b.y-a.y}
    }
    const labels = [...svg.querySelectorAll('text')].map(el=>[el.textContent,bounds(el)])
    const shown = (el,x,y,why) => {
      const pt = new DOMPoint(x,y).matrixTransform(el.getScreenCTM())
      const top = document.elementsFromPoint(pt.x,pt.y).find(node =>
        svg.contains(node) && node.getAttribute('fill')!=='transparent' && !node.hasAttribute('data-travel'))
      check(top===el,why+' 被遮挡 '+top?.tagName+' '+top?.getAttribute('fill'))
    }
    for (const text of svg.querySelectorAll('text')) {
      const r=text.getBBox()
      for (const t of [.2,.5,.8]) {
        shown(text,r.x+r.width*t,r.y+r.height/2,'文字 '+text.textContent)
      }
    }
    const lines=[...svg.querySelectorAll('[data-link]')]
    for(const line of lines){
      const [,curve,tip]=line.querySelectorAll('path')
      const end=curve.getPointAtLength(curve.getTotalLength())
      const peak=tip.getPointAtLength(0)
      const dx=peak.x-end.x, dy=peak.y-end.y
      const where='箭头 '+Math.round(peak.x)+','+Math.round(peak.y)
      const near=curve.getPointAtLength(curve.getTotalLength()-1)
      check(dx*(end.x-near.x)+dy*(end.y-near.y)>0,where+' 反向')
      // 尖端与左右翼均须可见，不能埋在下一张卡片或另一支箭下。
      for (const side of [-.29,0,.29]) {
        const t=side===0 ? .76 : .24
        shown(tip,end.x+dx*t+dy*side,end.y+dy*t-dx*side,where)
      }
      // 图内讲解为道具留出下沿，路径采样点也要换算到与文字相同的主画布坐标。
      const transform=inverse.multiply(curve.getScreenCTM())
      const width=curve.getAttribute('stroke-width')/2*Math.hypot(transform.a,transform.b)
      for(let j=0;j<=16;j++){
        const pt=curve.getPointAtLength(curve.getTotalLength()*j/16).matrixTransform(transform)
        for(const [s,r] of labels){
          const x=Math.max(0,r.x-pt.x,pt.x-r.x-r.width)
          const y=Math.max(0,r.y-pt.y,pt.y-r.y-r.height)
          check(Math.hypot(x,y)>width,where+' 压字 '+s)
        }
      }
    }
    return labels
  }
  function layout() {
    const root = document.documentElement
    check(root.scrollWidth<=innerWidth+1 && root.scrollHeight<=innerHeight+1,'页面溢出 '+root.scrollWidth+'×'+root.scrollHeight)
    const labels = $('#guide').dataset.mode==='story' ? geometry($('#sketch')) :
      all('#sketch text').map(el=>[el.textContent,el.getBBox()])
    check(labels.length && $('#takeaway').textContent.trim(),'空画面')
    if ($('#guide').dataset.mode==='story') check($('#sketch [data-description]'),'缺少图内说明')
    for (const [j,[s,a]] of labels.entries()) {
      check(a.x>=-2 && a.y>=-2 && a.x+a.width<=662 && a.y+a.height<=292,'文字超界 '+s)
      for (const [t,b] of labels.slice(0,j)) {
        check(Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x)<=2 ||
              Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y)<=3,'文字重叠 '+s+' '+t)
      }
    }
  }
  const home = '#overview/1', acts = new Set(), explored=new Set()
  let steps=0
  do {
    const hash=location.hash
    check(++steps<=30 && $('#guide').dataset.mode==='story','主线意外进入实验')
    acts.add($('#guide').dataset.act)
    layout()
    check(!$('#sketch').getAnimations({subtree:true}).length, '减少动态效果时应直接显示静态结果')
    const calc = $('#calc')
    const right = $('.finding').getBoundingClientRect().right-calc.getBoundingClientRect().right
    check(right+parseFloat(getComputedStyle(calc).paddingRight)>=16,'深入原理贴近外框')
    check(parseFloat(getComputedStyle(calc).paddingLeft)>=10,'深入原理贴近分隔线')
    const options = all('#control button')
    for (const button of options) {
      const r=button.getBoundingClientRect()
      check(r.left>=0 && r.right<=innerWidth && button.scrollWidth<=button.clientWidth+1,'选项超出画面 '+button.textContent)
    }
    if (options.length) {
      for (const i of options.keys()) {
        all('#control button')[i].click()
        layout()
        check(location.hash===hash,'选条件不应翻页')
        if (options[i].dataset.choice==='sharing') {
          $('#calc').click()
          $('#insight [data-lab="infer-kv-footprint"]').click()
          check(location.hash==='#infer-kv-footprint/'+(i+1),'深入实验未沿用当前 KV 头数')
          $('#resumeStory').click()
        }
      }
      $('#control button').click()
    }
    for (const target of all('#sketch [data-tap]')) {
      check(options[target.dataset.tap], '画面没有对应的操作')
    }
    const snapshot = $('#sketch').innerHTML
    $('#calc').click()
    const targets = all('#insight [data-lab]').map(b=>b.dataset.lab)
    check(targets.length && $('#insight p').textContent && $('#insight').scrollWidth<=$('#insight').clientWidth+1,'缺少计算或实验')
    for (const id of targets) {
      if (!$('#insight').open) $('#calc').click()
      $('#insight [data-lab="'+id+'"]').click()
      check($('#guide').dataset.scene===id,'打开错误实验 '+id)
      $('#resumeStory').click()
      check(hash===location.hash && snapshot===$('#sketch').innerHTML,'实验返回错误')
    }
    $('#calc').click()
    const routes=all('#insight [data-explore]').map(b=>b.dataset.explore)
    $('#insight').close()
    for(const id of routes) {
      if (explored.has(id)) continue
      $('#calc').click()
      $('#insight [data-explore="'+id+'"]').click()
      check($('#guide').dataset.mode==='lab' && $('#crumb').textContent.startsWith('支线'),'关联实验加载失败')
      explored.add(id)
      $('#resumeStory').click()
      check(location.hash===hash && $('#sketch').innerHTML===snapshot,'深入支线后没有回到原图')
    }
    let within=0
    while ($('#next').hasAttribute('data-within')) {
      check(++within<13, '图内导航循环')
      const before=$('#sketch').innerHTML, cursor=$('.case-count').textContent
      $('#next').click()
      check(location.hash===hash && $('.case-count').textContent!==cursor, '图内导航应停留在当前页')
      layout()
      $('#prev').click()
      check(location.hash===hash && $('#sketch').innerHTML===before && $('.case-count').textContent===cursor, '上一步未恢复图内条件')
      $('#next').click()
    }
    const last=$('#sketch').innerHTML
    $('#next').click()
    if (location.hash!==home) {
      $('#prev').click()
      check(location.hash===hash && $('#sketch').innerHTML===last,'后退没有复原')
      $('#next').click()
    }
  } while(location.hash!==home)
  $('#directory').click()
  const branches=all('#routes button[data-branch]').length
  check(explored.size===branches,'有支线没有出现在相关主线的深入原理中')
  check(all('#routes button[data-act]').length===acts.size,'目录与主线不一致')
  $('#directoryPanel').close()
  $('#next').click()
  const start=location.hash
  for(let i=0;i<branches;i++) {
    $('#directory').click()
    $('#routes [data-branch="'+i+'"]').click()
    const seen=new Set()
    while ($('#guide').dataset.mode==='lab') {
      const state=location.hash+'-'+$('#control input')?.value
      check($('#crumb').textContent.startsWith('支线') && !seen.has(state),'支线循环或断开')
      seen.add(state)
      layout()
      $('#next').click()
    }
    check(seen.size && location.hash===start,'支线没有返回故事')
  }
  return [acts.size,branches,steps]
}"""


def next_slide(player):
    """从当前条件走完所有对照，再翻一页。"""
    button = player.locator('#next')
    for _ in range(13):
        within = button.get_attribute('data-within') is not None
        button.click()
        if not within:
            return
    raise AssertionError('图内导航循环')


def check_basic_layout(page, base):
    """1.0 分步讲解只占一屏，换读法不会重新开始。"""
    page.goto('about:blank')
    page.goto(base + 'basic')
    frame = page.locator('iframe[data-inline]')
    inline = page.frame_locator('iframe[data-inline]')
    reader = page.locator('.training-tour .tour-reader')
    note = reader.locator('.reader-body section')
    expect(page.get_by_role('radio', name='本步讲解')).to_be_checked()
    expect(note).to_have_count(1)
    expect(note.locator('table')).to_contain_text('提供的字母')
    sidebar = page.locator('#sidebar')
    toggle = page.locator('button[aria-controls="sidebar"]')

    def check_alignment():
        # 从导读、演示到页尾翻章，不能有第二套缩进或窄屏溢出。
        issues = page.locator('.stage-overview').evaluate("""root => {
            const {left,right} = root.getBoundingClientRect()
            const blocks = root.querySelectorAll(':scope > *, .lesson-intro, .lesson.joined')
            return [...blocks].filter(el => {
                const r = el.getBoundingClientRect()
                return Math.abs(r.left-left)>1 || Math.abs(r.right-right)>1 || el.scrollWidth>el.clientWidth+1
            }).map(el => el.className)
        }""")
        assert not issues, issues

    expect(toggle).to_have_attribute('aria-expanded', 'true')
    current = sidebar.locator('a[aria-current="page"]')
    expect(current).to_be_in_viewport()
    expect(page.locator('.backdrop')).to_be_hidden()
    assert frame.bounding_box()['x'] >= sidebar.bounding_box()['width']
    check_alignment()
    current.focus()
    page.keyboard.press('Escape')
    expect(toggle).to_be_focused()
    expect(sidebar.locator('.compact-nav')).to_be_visible()
    expect(page.locator('.side-resize')).to_be_hidden()
    page.reload()
    expect(toggle).to_have_attribute('aria-expanded', 'false')
    expect(note).to_have_count(1)
    for w, h in [(1280, 800), (1440, 900), (1920, 1080), (1024, 768), (390, 844)]:
        page.set_viewport_size({'width':w, 'height':h})
        page.locator('.app.drawer' if w <= 900 else '.app.collapsed').wait_for()
        page.evaluate('new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')
        check_alignment()
        left, right = frame.bounding_box(), reader.bounding_box()
        available = w - (sidebar.bounding_box()['width'] if w > 900 else 0)
        if w >= 1280:
            assert left['width'] >= .64*available and right['x'] >= left['x'] + left['width'], (w, left, right)
            assert abs(left['height'] - right['height']) < 2 and left['y']+left['height'] <= h, (w, left, right)
        else:
            assert left['width'] >= .9*available and right['y'] >= left['y'] + left['height'], (w, left, right)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    next_slide(inline)
    expect(note).to_have_attribute('data-step', '2')
    expect(frame).to_be_in_viewport(ratio=.95)
    page.set_viewport_size({'width':1280,'height':800})
    for step in range(2, 27):
        if step > 2:
            next_slide(inline)
        expect(note).to_have_attribute('data-step', str(step))
        expect(note.locator('figure')).to_be_visible()
        assert reader.locator('.reader-body').evaluate(
            'e => e.scrollHeight <= e.clientHeight+1 && e.scrollWidth <= e.clientWidth+1'), step
        if step == 6:
            toggle.click()
            expect(current).to_be_in_viewport()
            expect(note).to_have_attribute('data-step', '6')
            check_alignment()
            toggle.click()
            expect(inline.locator('#counter')).to_have_text('第 6 / 26 步')
            expect(note).to_contain_text('查询 Q')
        if step == 7:
            for label, value in [('查询 Q','−1.161'), ('键 K','1.04'), ('值 V','0.78')]:
                inline.get_by_role('button', name=label, exact=True).click()
                expect(note.locator('figure')).to_contain_text(value)
            inline.get_by_role('button', name='查询 Q', exact=True).click()
        if step == 8:
            expect(inline.locator('#sketch')).to_contain_text('92.2°')
            inline.get_by_role('button', name='l₄', exact=True).click()
            expect(inline.locator('#sketch')).to_contain_text('143.2°')
        if step == 11:
            expect(note).to_contain_text('35.4%')
            inline.get_by_role('button', name='最近 3 格', exact=True).click()
            expect(note).to_contain_text('50.2%')
            inline.get_by_role('button', name='全部 4 格', exact=True).click()
        if step == 12:
            inline.get_by_role('button', name='第 2 列', exact=True).click()
            expect(note).to_contain_text('−0.088')
        if step == 14:
            inline.get_by_role('button', name='只换 K', exact=True).click()
            expect(note.locator('figure')).to_contain_text('18.8%')
            inline.get_by_role('button', name='只清空 V', exact=True).click()
            expect(note.locator('figure')).to_contain_text('35.4%')
            expect(note.locator('figure')).to_contain_text('0.317')
        if step == 15:
            expect(note).to_contain_text('−0.239')
        if step == 18:
            expect(note).to_contain_text('−0.214')
        if step == 22:
            inline.get_by_role('button', name='5 次', exact=True).click()
            expect(note).to_contain_text('第 5 次练习')
    expect(note).to_contain_text('hlllo')
    page.get_by_role('radio', name='连续阅读').check()
    expect(note).to_have_count(26)
    expect(note.last).to_be_in_viewport()
    note.nth(3).evaluate('el => el.parentElement.scrollTop = el.offsetTop')
    expect(inline.locator('#counter')).to_have_text('第 4 / 26 步')
    page.get_by_role('radio', name='本步讲解').check()
    expect(note).to_have_attribute('data-step', '4')
    page.locator('.training-bar a').click()
    expect(page.locator('.expanded .tour-reader section')).to_have_attribute('data-step', '4')
    page.locator('.tour-bar button').click()
    expect(note).to_have_attribute('data-step', '4')
    page.set_viewport_size({'width':1380,'height':860})
    print('PASS 1.0 上下对齐、侧栏收放与记忆、分栏比例、26 步讲解、算例联动与三种阅读方式', flush=True)


def check_stage_notes(page, base):
    """每个阶段使用同一套阅读方式。默认每步只展示当前算例。"""
    for stage, count in zip(STAGES[1:], (9, 14, 9, 13, 11)):
        page.goto('about:blank')
        page.goto(base + stage)
        page.set_viewport_size({'width':1366, 'height':768})
        frame = page.frame_locator('iframe[data-inline]')
        note = page.locator('.training-tour .reader-body section')
        expect(page.get_by_role('radio', name='本步讲解')).to_be_checked()
        expect(note).to_have_count(1)
        expect(page.locator('.stage-overview .page-title span')).to_have_text(str(STAGES.index(stage)+1)+'.0')
        for i in range(1, count+1):
            expect(note).to_have_attribute('data-step', str(i))
            expect(note.locator('figure')).to_be_visible()
            assert note.evaluate("""el => {
                const body=el.parentElement, frame=document.querySelector('iframe[data-inline]')
                return body.scrollHeight <= body.clientHeight+1 && body.scrollWidth <= body.clientWidth+1
                    && frame.getBoundingClientRect().bottom <= innerHeight+1
            }"""), (stage, i)
            variants = {
                ('models',9): ('漏掉左灯', '缺少依据'),
                ('train',9): ('反向再取', '600 MB'),
                ('finetune',6): ('同时减半', '20%'),
                ('infer',4): ('GQA · 8', '512 MiB'),
            }
            if (stage,i) in variants:
                label, result = variants[stage,i]
                frame.get_by_role('button', name=label, exact=True).click()
                expect(note.locator('figure')).to_contain_text(result)
            if stage == 'infer' and i == 4:
                frame.locator('#next').click()
                expect(note).to_have_attribute('data-step', '4')
                expect(note).to_contain_text('只数需要保留的量')
                expect(note.locator('figure')).to_contain_text('512 MiB')
                frame.locator('#prev').click()
                expect(note).to_contain_text('共享键和值')
            if stage == 'finetune' and i == 4:
                frame.get_by_role('button', name='宽 4', exact=True).click()
                expect(note.locator('figure')).to_contain_text('64 / 64')
            if i < count:
                next_slide(frame)
        page.get_by_role('radio', name='只看演示').check()
        expect(note).to_have_count(0)
        page.get_by_role('radio', name='本步讲解').check()
        expect(note).to_have_attribute('data-step', str(count))
    page.set_viewport_size({'width':1380,'height':860})
    print('PASS 2.0 至 6.0 逐步讲解、算例与阅读方式', flush=True)


def check_reading(page, base):
    """主线用同一篇正文，翻页与滚动都能定位，目录只在演示里出现。"""
    reader = page.locator('.training-tour .tour-reader')
    active = reader.locator('section[aria-current]')
    inline = page.frame_locator('iframe[data-inline]')
    for stage, count, acts in zip(STAGES, (26, 9, 14, 9, 13, 11), (6, 7, 8, 7, 8, 8)):
        page.goto('about:blank')
        page.goto(base + stage)
        expect(page.locator('.page-title + .chapter-intro')).to_have_count(1)
        expect(page.locator('.chapter-intro .thesis-label').first).to_have_text('本章一句话')
        expect(page.locator('.story-index, .tour-reader .bridge')).to_have_count(0)
        sections = reader.locator('section')
        page.get_by_role('radio', name='连续阅读').check()
        expect(sections).to_have_count(count)
        page.locator('.page-enter-active').wait_for(state='detached')
        page.evaluate('document.fonts.ready')
        page.evaluate('new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')
        seen = set()
        for i in range(count):
            section = sections.nth(i)
            section.evaluate("el => el.scrollIntoView({block:'start',behavior:'instant'})")
            expect(section).to_have_attribute('aria-current', 'step')
            act = section.get_attribute('data-act')
            seen.add(act)
            expect(inline.locator('#guide')).to_have_attribute('data-act', act)
            expect(inline.locator('#counter')).to_have_text(f'第 {i+1} / {count} 步')
            expect(active.locator('.prose')).not_to_be_empty()
            layout = reader.evaluate("""el => {
                const body=el.querySelector('.reader-body'), point=el.querySelector('[aria-current]')
                const delta=point.getBoundingClientRect().top - el.querySelector('header').getBoundingClientRect().bottom
                return [delta, body.scrollWidth, body.clientWidth]
            }""")
            assert abs(layout[0]) < 3 and layout[1] <= layout[2]+1, (stage, i+1, layout)
        assert len(seen) == acts, stage
        if stage == 'models':
            for source in reader.locator('details.source').all():
                source.locator('summary').click()
                expect(source.locator('pre')).not_to_be_empty()
                source.locator('summary').click()
    page.goto('about:blank')
    page.goto(base + 'basic')
    expect(active).to_have_attribute('data-point', '1')
    next_slide(inline)
    expect(active).to_have_attribute('data-point', '3')
    expect(active).to_contain_text('监督标签')
    with page.expect_popup() as popup:
        reader.locator('header a').click()
    article = popup.value
    expect(article).to_have_url(base + 'basic/data#point-3')
    expect(article.locator('#point-3')).to_be_in_viewport()
    article.close()
    page.get_by_role('radio', name='只看演示').check()
    expect(reader).to_have_count(0)
    expect(inline.locator('#question')).to_contain_text('四道题')
    expect(page.locator('.training-bar')).to_be_in_viewport()
    page.get_by_role('radio', name='本步讲解').check()
    expect(active).to_have_attribute('data-point', '3')
    page.goto(base + 'infer')
    expect(page.locator('.stage-overview .page-title span')).to_have_text('5.0')
    page.get_by_role('radio', name='连续阅读').check()
    inline.locator('#directory').click()
    inline.locator('#routes [data-act="4"]').click()
    inline.get_by_role('button', name='8 格一页', exact=True).click()
    expect(active).to_contain_text('PagedAttention')
    page.locator('.training-bar a').click()
    expanded = page.locator('.expanded .tour-reader')
    current = expanded.locator('section[aria-current]')
    expect(current).to_contain_text('PagedAttention')
    screen = page.locator('iframe[data-loop]')
    full = page.frame_locator('iframe[data-loop]')
    expect(full.locator('[aria-pressed=true]')).to_have_text('8 格一页')
    box = screen.bounding_box()
    assert box['height'] > 530 and expanded.bounding_box()['x'] >= box['width'] - 1
    expanded.locator('[data-step="7"]').evaluate("el => el.parentElement.scrollTop=el.offsetTop")
    expect(full.locator('#guide')).to_have_attribute('data-act', '5')
    full.locator('#prev').click()
    expect(current).to_have_attribute('data-step', '6')
    page.set_viewport_size({'width':390,'height':844})
    expect(current).to_be_in_viewport()
    assert expanded.bounding_box()['y'] >= screen.bounding_box()['height']
    full.locator('#next').click()
    expect(current).to_have_attribute('data-step', '7')
    expect(current).to_be_in_viewport()
    page.locator('.tour-bar button').click()
    expect(active).to_have_attribute('data-act', '5')
    page.set_viewport_size({'width':1380,'height':860})
    print('PASS 44 幕、82 步正文双向定位、代码、原文链接、同步开关、展开与手机布局', flush=True)


def check_actions(page, base):
    """普通动效下直接点道具，选择无需依赖过渡完成或自动翻页。"""
    page.emulate_media(reduced_motion='no-preference')
    page.goto(base+'models')
    expect(page.locator('.stage-overview .page-title span')).to_have_text('2.0')
    page.locator('.page-enter-active').wait_for(state='detached')
    player = page.frame_locator('iframe[data-inline]')
    player.locator('#directory').click()
    player.locator('#routes [data-act="2"]').click()
    player.locator('#next').click()
    expect(player.locator('.case-count')).to_have_text('图内 2/2')
    player.locator('#directory').click()
    player.locator('#routes [data-act="2"]').click()
    expect(player.locator('.case-count')).to_have_text('图内 1/2')
    player.locator('#next').click()
    expect(player.locator('.case-count')).to_have_text('图内 2/2')
    player.locator('#directory').click()
    player.locator('#routes [data-act="3"]').click()
    expect(player.locator('#guide')).to_have_attribute('data-act','3')
    # 拖动真正在场景中的书。它和读数、下方选项必须同步。
    grip = player.locator('[data-grip]')
    expect(grip).to_be_visible()
    r = grip.bounding_box()
    x, y = r['x'] + r['width']/2, r['y'] + r['height']/2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + player.locator('#sketch').bounding_box()['width']*.26, y, steps=5)
    page.mouse.up()
    expect(player.locator('#sketch')).to_contain_text('最近 · 右灯')
    player.locator('[data-tap="0"]').click()
    player.locator('[data-tap="1"]').click()
    expect(player.get_by_role('button', name='书在右边', exact=True)).to_have_attribute('aria-pressed', 'true')
    next_slide(player)
    next_slide(player)
    expect(player.locator('#takeaway')).to_contain_text('从右灯读回')
    # 直接点末项，再只用底部键走完。原始计算的特写和中间的 V 条件不能丢。
    player.locator('#control button').last.click()
    sequence = []
    while True:
        sequence.append(player.locator('[data-choice][aria-pressed=true]').inner_text())
        if not player.locator('#next[data-within]').count():
            break
        player.locator('#next').click()
        assert len(sequence) <= 9
    assert sequence.count('只清空 K') == 3 and sequence.count('只清空 V') == 3
    assert sequence.count('原始计算') == 2, sequence
    player.locator('#next').click()
    expect(player.locator('#why')).to_contain_text('先确认')

    page.goto(base+'agent')
    expect(page.locator('.stage-overview .page-title span')).to_have_text('6.0')
    page.locator('.page-enter-active').wait_for(state='detached')
    player.locator('#directory').click()
    player.locator('#routes [data-act="5"]').click()
    # 上一个用例拒绝过模拟写入，重进阶段会保留选择。
    player.get_by_role('button', name='仅同意这一次', exact=True).click()
    next_slide(player)
    next_slide(player)
    expect(player.locator('#sketch')).to_contain_text('?')
    player.locator('[data-tap="2"]').click()
    expect(player.locator('#sketch')).to_contain_text('#7 已执行')
    next_slide(player)
    expect(player.locator('[data-choice][aria-pressed=true]')).to_have_count(0)
    player.get_by_role('button', name='换成 #8', exact=True).click()
    expect(player.locator('#sketch')).to_contain_text('共 2 次')
    player.get_by_role('button', name='同号不去重', exact=True).click()
    expect(player.locator('#sketch')).to_contain_text('共 2 次')
    next_slide(player)
    player.get_by_role('button', name='正常执行', exact=True).click()
    expect(player.locator('#sketch')).to_contain_text('重复执行')
    player.locator('#prev').click()
    expect(player.locator('#sketch')).to_contain_text('灯未调暗')
    player.locator('#prev').click()
    player.get_by_role('button', name='沿用 #7', exact=True).click()
    expect(player.locator('#sketch')).to_contain_text('共 1 次')
    next_slide(player)
    player.get_by_role('button', name='正常执行', exact=True).click()
    expect(player.locator('#sketch')).to_contain_text('已验证')
    player.get_by_role('button', name='驱动卡住', exact=True).click()
    expect(player.locator('#sketch')).to_contain_text('灯未调暗')
    expect(player.locator('#takeaway')).to_contain_text('仍是 80%')
    page.emulate_media(reduced_motion='reduce')
    print('PASS 图中点选、跨幕保留条件、断线后换号和同号重试', flush=True)


def check_loading(page, base):
    """首次请求失败后可重试。旧版只上报当前步时，不等待不存在的分镜列表。"""
    page.add_init_script("""document.addEventListener('loop-scene', event => {
        delete event.detail.pages
        delete event.detail.total
        delete event.detail.heading
        delete event.detail.note
    }, true)""")
    for route, frame in [('basic', 'iframe[data-inline]'), ('demo?episode=basic&scene=overview', 'iframe[data-loop]')]:
        page.goto('about:blank')
        page.route('**/tours/basic.html*', lambda req: req.fulfill(status=503, content_type='text/html', body='Unavailable'), times=1)
        page.goto(base + route)
        retry = page.get_by_role('button', name='重新加载演示')
        expect(retry).to_be_visible()
        expect(page.locator('.loading')).to_have_count(0)
        retry.click()
        active = page.locator('.tour-reader section[aria-current]')
        expect(active).to_have_attribute('data-point', '1')
        expect(active.locator('.prose')).not_to_be_empty()
        expect(page.locator('.reader-status')).to_have_count(0)
        assert 'basic.html?v=' in page.locator(frame).get_attribute('src')
        assert 'undefined' not in page.locator('#main').inner_text()
        next_slide(page.frame_locator(frame))
        expect(active).to_have_attribute('data-point', '3')
        expect(active).to_contain_text('监督标签')
    print('PASS 1.0 内嵌与展开的失败重试、旧版兼容和正文切换', flush=True)


def run(args):
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        page = browser.new_page()
        page.set_default_timeout(6000)
        page.emulate_media(reduced_motion='reduce')
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        page.context.set_offline(True)
        for width, height in [(810, 580), (375, 645), (330, 645)]:
            page.set_viewport_size({'width': width, 'height': height})
            results = []
            for stage in STAGES:
                page.goto((args.dist / 'tours' / (stage+'.html')).resolve().as_uri())
                if width == 810:
                    steps, shots = page.evaluate(NEXT_ONLY)
                    assert shots > steps, stage
                    if stage == 'agent':
                        expect(page.locator('#sketch')).to_contain_text('已验证')
                    print(stage, '只用下一步', steps, '步', shots, '个画面', flush=True)
                    page.goto('about:blank')
                    page.goto((args.dist / 'tours' / (stage+'.html')).resolve().as_uri())
                results.append(page.evaluate(WALK))
            acts, branches, steps = map(sum, zip(*results))
            assert (acts, branches, steps) == (44, 20, 82), results
            print(width, 'px', acts, '幕', steps, '步', branches, '支线', flush=True)
        assert not errors, errors
        page.context.set_offline(False)
        page.set_viewport_size({'width': 1380, 'height': 860})
        base = args.base.rstrip('/') + '/#/'
        check_basic_layout(page, base)
        check_stage_notes(page, base)
        check_reading(page, base)
        page.goto(base + 'basic')
        inline = page.frame_locator('iframe[data-inline]')
        full = page.frame_locator('iframe[data-loop]')
        inline.locator('#directory').click()
        inline.locator('#routes [data-act="6"]').click()
        inline.get_by_role('button', name='5 次', exact=True).click()
        inline.locator('#calc').click()
        inline.locator('#insight [data-lab]').first.click()
        expect(inline.locator('#control input')).to_have_value('5')
        inline.locator('#resumeStory').click()
        expect(inline.locator('[aria-pressed=true]')).to_have_text('5 次')
        page.goto(base + 'infer')
        expect(page.locator('.stage-overview .page-title span')).to_have_text('5.0')
        inline.locator('#directory').click()
        inline.locator('#routes [data-act="4"]').click()
        inline.get_by_role('button', name='8 格一页', exact=True).click()
        next_slide(inline)
        page.locator('.training-bar a').click()
        expect(full.locator('#takeaway')).to_contain_text('D 带着 9 格')
        full.locator('#next').click()
        expect(full.locator('#sketch')).to_contain_text('D 还在等')
        full.locator('#calc').click()
        expect(full.locator('#insight table')).to_contain_text('P0 → P1')
        full.locator('#insight [data-lab]').first.click()
        page.locator('.tour-bar button').click()
        expect(page).to_have_url(base+'infer')
        inline.locator('#resumeStory').click()
        expect(inline.locator('#sketch')).to_contain_text('D 还在等')
        inline.locator('#prev').click()
        inline.locator('#prev').click()
        expect(inline.locator('[aria-pressed=true]')).to_have_text('8 格一页')
        page.goto(base+'basic/data')
        page.locator('.chapter-heading a[href*="episode=basic"]').click()
        for _ in range(4):
            full.locator('#next').click()
        expect(page).to_have_url(base+'basic/data')
        page.goto(base+'basic')
        for i, stage in enumerate(STAGES[1:], 1):
            expect(page.locator('.stage-overview .page-title span')).to_have_text(f'{i}.0')
            expect(inline.locator('#chapter')).to_contain_text('第 1 幕')
            inline.locator('#directory').click()
            inline.locator('#routes button[data-act]').last.click()
            if stage == 'agent':
                page.locator('.training-bar a').click()
            player = full if stage == 'agent' else inline
            for _ in range(14):
                last = player.locator('#coming').text_content() == '下一阶段'
                player.locator('#next').click()
                if last:
                    break
            expect(page).to_have_url(base+stage)
            expect(inline.locator('#guide')).to_have_attribute('data-act','1')
        inline.locator('#directory').click()
        inline.locator('#routes [data-act="5"]').click()
        inline.get_by_role('button', name='拒绝写入', exact=True).click()
        inline.locator('#directory').click()
        expect(inline.locator('#routes [data-act="8"]')).to_contain_text('零次写入')
        page.keyboard.press('Escape')
        for _ in range(4):
            next_slide(inline)
        expect(inline.locator('#sketch')).to_contain_text('遵守拒绝')
        expect(inline.locator('#takeaway')).to_contain_text('设备没有接到写入')
        check_actions(page, base)
        check_loading(page, base)
        browser.close()
        assert not errors, errors
        print('PASS 选择、实验往返、支线、展开与收起、阶段衔接、拒绝后恢复')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    parser.add_argument('--channel')
    parser.add_argument('--dist', type=Path, default=Path(__file__).resolve().parents[1] / 'dist')
    run(parser.parse_args())
