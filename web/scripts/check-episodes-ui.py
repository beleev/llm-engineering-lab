"""检查专题的分步操作、静止状态、手机布局与教程双向导航。"""
import argparse
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

SLUGS = ['kv', 'attention', 'ddp']
CHAPTERS = {
    'models-generation': ('kv', 'words'),
    'infer-kv-memory': ('kv', 'reuse'),
    'infer-kv-footprint': ('kv', 'size'),
    'infer-prefix-radix': ('kv', 'prefix'),
    'attention': ('attention', 'match'),
    'position': ('attention', 'position'),
    'train-batch-ddp': ('ddp', 'batch'),
    'train-collectives-loop': ('ddp', 'reduce'),
}


def run(base, channel):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel)
        page = browser.new_page(viewport={'width': 1366, 'height': 860})
        errors = []
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        page.set_default_timeout(6000)
        page.emulate_media(reduced_motion='reduce')
        page.context.set_offline(True)
        dist = Path(__file__).resolve().parents[1] / 'dist' / 'tours'
        seen = 0
        for width, height in [(1366, 860), (390, 844)]:
            page.set_viewport_size({'width': width, 'height': height})
            for slug in SLUGS:
                page.goto((dist / (slug + '.html')).as_uri())
                expect(page.locator('#playing, #timeline')).to_have_count(0)
                expect(page.locator('#world')).to_be_hidden()
                expect(page.locator('button:visible')).to_have_count(2)
                before = page.locator('#explain').inner_text()
                page.locator('#change').click()
                after = page.locator('#explain').inner_text()
                assert before != after
                assert page.url.endswith('#simple/2')
                page.reload()
                expect(page.locator('#explain')).to_have_text(after)
                page.locator('#change').click()
                expect(page.locator('#explain')).to_have_text(before)
                page.locator('#dive').click()
                expect(page.locator('#world')).to_be_visible()
                count = page.locator('#segments button').count()
                for n in range(count):
                    expect(page.locator('#number')).to_have_text(f'第 {n+1}/{count} 幕')
                    options = page.locator('#choices button').count()
                    if not options:
                        options = int(page.locator('#choices input').get_attribute('max'))+1
                    for i in range(options):
                        expect(page.locator('#step')).to_have_text(f'第 {i+1}/{options} 步')
                        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), page.url
                        assert page.evaluate('document.documentElement.scrollHeight <= innerHeight+1'), page.url
                        seen += 1
                        if i+1 < options or n+1 < count:
                            page.keyboard.press('ArrowRight')
                expect(page.locator('#next')).to_have_text('回到开头')
                if width == 390:
                    page.locator('#zoom').click()
                    page.wait_for_function('document.getElementById("world").scrollWidth > innerWidth')
                    page.locator('#zoom').click()
                page.keyboard.press('m')
                page.locator('#body button').first.click()
                page.keyboard.press('n')
                expect(page.locator('dialog')).to_be_visible()
                page.keyboard.press('Escape')
                expect(page.locator('dialog')).to_be_hidden()
                expect(page.locator('canvas')).to_be_focused()
                page.keyboard.press('Space')
                expect(page.locator('#step')).to_contain_text('第 2/')
                url = page.url
                page.reload()
                expect(page.locator('#step')).to_contain_text('第 2/')
                expect(page).to_have_url(url)
                page.keyboard.press('ArrowLeft')
                expect(page.locator('#step')).to_contain_text('第 1/')
        assert seen == 184
        # 加速浏览器时钟。打开后、操作后和重看后都不会自动前进。
        page.emulate_media(reduced_motion='no-preference')
        page.clock.install()
        for slug in SLUGS:
            page.goto((dist / (slug + '.html')).as_uri())
            before = page.locator('#explain').inner_text()
            page.clock.fast_forward(120000)
            expect(page.locator('#explain')).to_have_text(before)
            page.locator('#dive').click()
            step = page.locator('#step')
            page.clock.fast_forward(120000)
            expect(step).to_contain_text('第 1/')
            page.locator('#next').click()
            page.clock.run_for(2400)
            before = page.locator('#explain').inner_text()
            image = page.locator('canvas').evaluate('c => c.toDataURL()')
            page.locator('#again').click()
            page.clock.run_for(2400)
            page.clock.fast_forward(120000)
            expect(step).to_contain_text('第 2/')
            expect(page.locator('#explain')).to_have_text(before)
            assert image == page.locator('canvas').evaluate('c => c.toDataURL()')
        page.goto((dist / 'ddp.html').as_uri() + '#reduce/2')
        page.locator('#allBlocks').click()
        expect(page.locator('#allBlocks')).to_have_text('只看一组')
        expect(page.locator('#step')).to_have_text('第 2/4 步')
        page.locator('#allBlocks').click()
        page.clock.resume()
        page.emulate_media(reduced_motion='reduce')
        page.context.set_offline(False)
        page.set_viewport_size({'width': 1366, 'height': 860})
        page.goto(base + '#/')
        expect(page.locator('.shelf .episode')).to_have_count(3)

        def frame():
            expect(page.locator('.tour.showing .ready')).to_be_visible()
            return page.frame_locator('iframe[data-loop]')

        for i, slug in enumerate(SLUGS):
            page.locator('.shelf .episode').nth(i).click()
            expect(frame().locator('#change')).to_be_visible()
            page.keyboard.press('ArrowRight')
            page.wait_for_url('**/demo?episode=' + slug + '&scene=simple&step=2')
            frame().locator('#dive').click()
            expect(frame().locator('#number')).to_contain_text('第 1/')
            page.keyboard.press('ArrowRight')
            expect(frame().locator('#step')).to_contain_text('第 2/')
            page.wait_for_url('**/demo?episode=' + slug + '&scene=' + ['notes','ask','recipe'][i] + '&step=2')
            link = page.url
            frame().locator('#overview').click()
            expect(frame().locator('main.changed')).to_be_visible()
            frame().locator('#dive').click()
            expect(page).to_have_url(link)
            expect(frame().locator('#step')).to_contain_text('第 2/')
            page.locator('.tour-bar a').click()
            expect(page.locator('.episode-link')).to_be_visible()
            page.go_back()
            expect(page).to_have_url(link)
            expect(frame().locator('#step')).to_contain_text('第 2/')
            page.keyboard.press('Escape')
            expect(page.locator('.cover')).to_be_visible()
        routes = page.evaluate("""() => Object.fromEntries(document.querySelector('#app')
            .__vue_app__.config.globalProperties.$router.getRoutes().map(r=>[r.name, r.path]))""")
        page.set_viewport_size({'width': 390, 'height': 844})
        for name, (slug, scene) in CHAPTERS.items():
            chapter = base + '#' + routes[name]
            page.goto(chapter)
            link = page.locator('.episode-link')
            target = '#/demo?episode=' + slug + '&scene=' + scene
            expect(link).to_have_attribute('href', target)
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            link.click()
            expect(page).to_have_url(base + target)
            expect(frame().locator('h1')).to_be_visible()
            expect(frame().locator('#step')).to_contain_text('第 1/')
            assert page.evaluate("JSON.parse(localStorage.getItem('llm-progress')).last") == name
            page.locator('.tour-bar button').click()
            expect(page).to_have_url(chapter)
        assert not errors, errors
        browser.close()
        print('PASS 3 张简图切换与恢复、28 幕 92 步离线双尺寸、静止和重看、进度、讲稿、3 集首页入口和 8 个章节往返')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    parser.add_argument('--channel', default=None)
    args = parser.parse_args()
    run(args.base.rstrip('/') + '/', args.channel)
