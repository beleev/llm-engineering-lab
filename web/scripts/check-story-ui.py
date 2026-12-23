"""检查故事分支、技术实验返回、离线布局和内嵌/展开切换。"""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


STAGES = ['basic', 'models', 'train', 'finetune', 'infer', 'agent']
WALK = """() => {
  const $ = s=>document.querySelector(s)
  const all = s=>Array.from(document.querySelectorAll(s))
  function check(cond,why) {
    if (!cond) throw Error(location.hash+' '+why)
  }
  function layout() {
    const root = document.documentElement
    check(root.scrollWidth<=innerWidth+1 && root.scrollHeight<=innerHeight+1,'页面溢出')
    const labels = all('#sketch text').map(el=>[el.textContent,el.getBBox()])
    check(labels.length && $('#takeaway').textContent.trim(),'空画面')
    for (const [j,[s,a]] of labels.entries()) {
      check(a.x>=-2 && a.y>=-2 && a.x+a.width<=662 && a.y+a.height<=292,'文字超界 '+s)
      for (const [t,b] of labels.slice(0,j)) {
        check(Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x)<=2 ||
              Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y)<=3,'文字重叠 '+s+' '+t)
      }
    }
  }
  const home = '#overview/1', acts = new Set()
  let steps=0
  do {
    const hash=location.hash
    check(++steps<=30 && $('#guide').dataset.mode==='story','主线意外进入实验')
    acts.add($('#guide').dataset.act)
    layout()
    const options = all('#control button')
    if (options.length) {
      for (const i of options.keys()) {
        all('#control button')[i].click()
        layout()
        check(location.hash===hash,'选条件不应翻页')
      }
      $('#control button').click()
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
    $('#next').click()
    if (location.hash!==home) {
      $('#prev').click()
      check(location.hash===hash && $('#sketch').innerHTML===snapshot,'后退没有复原')
      $('#next').click()
    }
  } while(location.hash!==home)
  $('#directory').click()
  const branches=all('#routes button[data-branch]').length
  check(all('#routes button[data-act]').length===acts.size,'目录与主线不一致')
  $('#directoryPanel').close()
  $('#next').click()
  const start=location.hash
  for(let i=0;i<branches;i++) {
    $('#directory').click()
    $('#routes [data-branch="'+i+'"]').click()
    const seen=new Set()
    while ($('#guide').dataset.mode==='lab') {
      check($('#crumb').textContent.startsWith('支线') && !seen.has(location.hash),'支线循环或断开')
      seen.add(location.hash)
      layout()
      $('#next').click()
    }
    check(seen.size && location.hash===start,'支线没有返回故事')
  }
  return [acts.size,branches,steps]
}"""


def check_reading(page, base):
    """核验页内目录、正文锚点、展开返回、手机排列和手写章节。"""
    reader = page.locator('.tour-reader')
    active = reader.locator('section[aria-current]')
    inline = page.frame_locator('iframe[data-inline]')
    acts = page.locator('.story-index button')
    for stage, count in zip(STAGES, (6, 7, 8, 7, 8, 8)):
        page.goto(base + stage)
        expect(acts).to_have_count(count)
        for i in range(count):
            button = acts.nth(i)
            button.click()
            expect(button).to_have_attribute('aria-current', 'step')
            expect(inline.locator('#guide')).to_have_attribute('data-act', str(i+1))
            expect(reader.locator('header')).to_contain_text(button.locator('small').inner_text())
            expect(active.locator('.bridge')).not_to_be_empty()
            expect(active.locator('.prose')).not_to_be_empty()
            assert reader.evaluate("""el => {
                const body=el.querySelector('.reader-body'), point=el.querySelector('[aria-current]')
                return Math.abs(body.scrollTop-point.offsetTop)<3 && body.scrollWidth<=body.clientWidth+1
            }"""), (stage, i+1)
    page.goto(base + 'basic')
    expect(active).to_have_attribute('data-point', '1')
    inline.locator('#next').click()
    expect(active).to_have_attribute('data-point', '3')
    expect(active).to_contain_text('监督标签')
    with page.expect_popup() as popup:
        reader.locator('header a').click()
    article = popup.value
    expect(article).to_have_url(base + 'basic/data#point-3')
    expect(article.locator('#point-3')).to_be_in_viewport()
    article.close()
    page.locator('.reading-toggle input').uncheck()
    expect(reader).to_have_count(0)
    expect(inline.locator('#question')).to_contain_text('四道题')
    page.locator('.reading-toggle input').check()
    expect(active).to_have_attribute('data-point', '3')
    page.goto(base + 'infer')
    acts.nth(3).click()
    inline.get_by_role('button', name='8 格一页', exact=True).click()
    expect(active.locator('.bridge')).to_contain_text('一页 8 格')
    page.locator('.training-bar a').click()
    reader = page.locator('.expanded .tour-reader')
    active = reader.locator('section[aria-current]')
    expect(active.locator('.bridge')).to_contain_text('一页 8 格')
    screen = page.locator('iframe[data-loop]')
    box = screen.bounding_box()
    assert box['height'] > 530 and reader.bounding_box()['x'] >= box['width'] - 1
    page.set_viewport_size({'width':390,'height':844})
    expect(active.locator('.bridge')).to_be_in_viewport()
    assert reader.bounding_box()['y'] >= screen.bounding_box()['height']
    page.frame_locator('iframe[data-loop]').locator('#next').click()
    expect(active).to_contain_text('调度')
    page.locator('.tour-bar button').click()
    expect(acts.nth(4)).to_have_attribute('aria-current', 'step')
    page.set_viewport_size({'width':1380,'height':860})
    print('PASS 44 幕目录与正文对应、原文定位、同步开关、展开与手机布局', flush=True)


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
                results.append(page.evaluate(WALK))
            acts, branches, steps = map(sum, zip(*results))
            assert (acts, branches) == (44, 20), results
            print(width, 'px', acts, '幕', steps, '步', branches, '支线', flush=True)
        assert not errors, errors
        page.context.set_offline(False)
        page.set_viewport_size({'width': 1380, 'height': 860})
        base = args.base.rstrip('/') + '/#/'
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
        expect(inline.locator('#chapter')).to_contain_text('5.0')
        inline.locator('#directory').click()
        inline.locator('#routes [data-act="4"]').click()
        inline.get_by_role('button', name='8 格一页', exact=True).click()
        inline.locator('#next').click()
        page.locator('.training-bar a').click()
        expect(full.locator('#takeaway')).to_contain_text('小夏')
        full.locator('#next').click()
        expect(full.locator('#sketch')).to_contain_text('还在等')
        full.locator('#calc').click()
        expect(full.locator('#insight table')).to_contain_text('P0 → P1')
        full.locator('#insight [data-lab]').first.click()
        page.locator('.tour-bar button').click()
        expect(page).to_have_url(base+'infer')
        inline.locator('#resumeStory').click()
        expect(inline.locator('#sketch')).to_contain_text('还在等')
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
            expect(inline.locator('#chapter')).to_contain_text(f'{i}.0')
            inline.locator('#directory').click()
            inline.locator('#routes button[data-act]').last.click()
            if stage == 'agent':
                page.locator('.training-bar a').click()
            player = full if stage == 'agent' else inline
            for _ in range(8):
                last = player.locator('#coming').text_content() == '下一阶段'
                player.locator('#next').click()
                if last:
                    break
            expect(page).to_have_url(base+stage)
            expect(inline.locator('#guide')).to_have_attribute('data-act','1')
        inline.locator('#directory').click()
        inline.locator('#routes [data-act="5"]').click()
        inline.get_by_role('button', name='拒绝写入', exact=True).click()
        expect(page.locator('.story-index button').last).to_contain_text('没有响')
        for _ in range(3):
            inline.locator('#next').click()
        expect(inline.locator('#takeaway')).to_contain_text('没有设置提醒')
        browser.close()
        assert not errors, errors
        print('PASS 选择、实验往返、支线、展开与收起、阶段衔接、拒绝后恢复')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    parser.add_argument('--channel')
    parser.add_argument('--dist', type=Path, default=Path(__file__).resolve().parents[1] / 'dist')
    run(parser.parse_args())
