"""用本地的生产站点核验五阶段离线放映、目录、自测和章节往返。"""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


STAGES = ('models', 'train', 'finetune', 'infer', 'agent')
# 从目录逐章进入，检查实际渲染的文字边界和每章的第一道练习。
WALK = """() => {
  const $ = s => document.querySelector(s), seen = new Set(), chapters = [], labs = [], trials = new Set()
  $('#directory').click()
  const indexes = [...document.querySelectorAll('#chapters details button')].map(b=>b.dataset.at)
  $('#directoryPanel').close()
  for (const index of indexes) {
    $('#directory').click()
    $('#chapters details [data-at="'+index+'"]').click()
    if ($('#guide').dataset.mode!=='lab') throw Error('章节无效 '+index)
    while ($('#guide').dataset.mode==='lab') {
      const key = location.hash
      if (seen.has(key)) throw Error('重复章节 '+key)
      seen.add(key)
      if (seen.size > 500) throw Error('无法回到起点')
      const {scene} = $('#guide').dataset
      const texts = [...document.querySelectorAll('#sketch text')].map(el => [el.textContent, el.getBBox()])
      if (!texts.length || !$('#takeaway').textContent.trim()) throw Error(key+' 空画面')
      for (const [j, [s, a]] of texts.entries()) {
        if (a.x < -2 || a.y < -2 || a.x+a.width > 662 || a.y+a.height > 292) throw Error(key+' 超界 '+s)
        for (const [other, c] of texts.slice(0,j)) {
          if (Math.min(a.x+a.width,c.x+c.width)-Math.max(a.x,c.x)>2 &&
              Math.min(a.y+a.height,c.y+c.height)-Math.max(a.y,c.y)>3)
            throw Error(key+' 重叠 '+s+' / '+other)
        }
      }
      if (document.documentElement.scrollWidth>innerWidth+1 ||
          document.documentElement.scrollHeight>innerHeight+1) throw Error(key+' 页面溢出')
      if (!$('#calc').hidden && !chapters.includes(scene)) {
        chapters.push(scene)
        $('#calc').click()
        if (!$('#working').textContent.trim()) throw Error(key+' 缺少原理说明')
        const dialog = $('#arithmetic')
        $('#quiz button').click()
        if (!$('#quiz [role=status]').textContent || dialog.scrollWidth>dialog.clientWidth+2)
          throw Error(key+' 自测显示异常')
        dialog.close()
      }
      const dial=$('#control input')
      if (dial && !dial.ariaLabel.startsWith('对照') && !labs.includes(dial.ariaLabel)) {
        const set = n => {
          dial.value=n
          dial.dispatchEvent(new Event('input'))
          return $('#sketch').innerHTML
        }
        const original=dial.value
        if (set(dial.min)===set(dial.max) || key!==location.hash) throw Error(key+' 实验参数失效')
        set(original)
        labs.push(dial.ariaLabel)
      }
      if ($('#next').hasAttribute('data-within')) {
        const old=dial.value, first=$('#sketch').innerHTML
        $('#next').click()
        if (key!==location.hash || old===dial.value || first===$('#sketch').innerHTML)
          throw Error(key+' 对照没有改变图或提前翻页')
        if ($('#next').hasAttribute('data-within')) throw Error(key+' 对照重复')
        $('#prev').click()
        if (key!==location.hash || old!==dial.value || first!==$('#sketch').innerHTML)
          throw Error(key+' 对照后退没有恢复')
        $('#next').click()
        trials.add(dial.ariaLabel)
      }
      $('#next').click()
    }
  }
  if (location.hash!=='#overview/1') throw Error('未回到开场')
  if (chapters.length!==indexes.length-1) throw Error('技术章节漏测')
  if (trials.size!==labs.length) throw Error('参数实验有跳过 '+[...trials])
  return [chapters,seen.size,labs.length]
}"""


def run(args):
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        page = browser.new_page()
        page.set_default_timeout(7500)
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        chapters = {}
        totals = [0, 0]
        for stage in STAGES:
            for width, height in [(810, 580), (375, 645)]:
                page.set_viewport_size({'width': width, 'height': height})
                page.goto((args.dist / 'tours' / (stage+'.html')).resolve().as_uri())
                items, count, labs = page.evaluate(WALK)
                if width == 810:
                    chapters[stage] = items
                    totals[0] += count
                    totals[1] += labs
                else:
                    assert chapters[stage] == items
                page.locator('#directory').click()
                expect(page.locator('#chapters aside button')).to_have_count(labs)
                page.locator('#chapters aside button').first.click()
                expect(page.locator('#control input')).to_be_visible()
        assert not errors, errors
        page.goto(args.base+'#/')
        page.wait_for_selector('#app iframe[data-loop]', state='attached')
        routes = page.evaluate("""() => Object.fromEntries(document.querySelector('#app')
            .__vue_app__.config.globalProperties.$router.getRoutes().map(r=>[r.name, r.path]))""")
        for stage, items in chapters.items():
            page.set_viewport_size({'width': 1380, 'height': 860})
            base = args.base+'#'+routes[stage]
            page.goto(base)
            inline = page.frame_locator('iframe[data-inline]')
            full = page.frame_locator('iframe[data-loop]')
            expect(inline.locator('#guide')).to_have_attribute('data-scene', 'overview')
            inline.locator('#directory').click()
            inline.locator('#chapters aside button').first.click()
            expect(page.locator('.training-tour .reader-body figure')).to_be_visible()
            inline.locator('#control input').press('ArrowRight')
            value = inline.locator('#control input').input_value()
            if inline.locator('#next[data-within]').count():
                inline.locator('#next').click()
                assert inline.locator('#control input').input_value() != value
            inline.locator('#next').click()
            link = page.locator('.training-bar a')
            url = link.get_attribute('href')
            assert 'episode='+stage in url and 'step=' in url, url
            page.locator('.training-bar a').click()
            expect(page).to_have_url(args.base+url)
            expect(full.locator('#control input')).to_have_value(value)
            full.locator('#calc').click()
            page.keyboard.press('Escape')
            expect(full.locator('#arithmetic')).to_be_hidden()
            expect(page).to_have_url(args.base+url)
            page.locator('.tour-bar button').click()
            expect(page).to_have_url(base)
            expect(inline.locator('#control input')).to_have_value(value)
            page.set_viewport_size({'width': 390, 'height': 844})
            for chapter in items:
                url = args.base+'#'+routes[chapter]
                page.goto(url)
                target = '#/demo?episode='+stage+'&scene='+chapter
                link = page.locator('.stage-link')
                expect(link).to_have_attribute('href', target)
                if args.all or chapter in (items[0], items[-1]):
                    link.click()
                    expect(page).to_have_url(args.base+target)
                    expect(full.locator('#guide')).to_have_attribute('data-scene', chapter)
                    if full.locator('#next[data-within]').count():
                        full.locator('#next').click()
                        expect(page).to_have_url(args.base+target)
                    full.locator('#next').click()
                    expect(page).to_have_url(args.base+target+'&step=2')
                    page.locator('.tour-bar button').click()
                    expect(page).to_have_url(url)
            print(stage, len(items), '章站内入口正常', flush=True)
        assert not errors, errors
        browser.close()
        print('PASS', sum(map(len, chapters.values())), '章', totals[0], '步', totals[1], '个参数实验')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    parser.add_argument('--channel')
    parser.add_argument('--dist', type=Path, default=Path(__file__).resolve().parents[1] / 'dist')
    parser.add_argument('--all', action='store_true', help='逐章进入演示并回到正文')
    run(parser.parse_args())
