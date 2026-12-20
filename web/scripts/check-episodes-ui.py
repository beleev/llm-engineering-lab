"""检查专题的离线播放、操作、手机布局与教程双向导航。"""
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
                expect(page.locator('#playing')).to_have_text('播放')
                count = page.locator('#segments span').count()
                for n in range(count):
                    if n:
                        page.keyboard.press('ArrowRight')
                    expect(page.locator('#number')).to_have_text(f'{n+1:02} / {count:02}')
                    # RoPE 同时平移两个位置时点积不变，核对选项本身。
                    choice = page.locator('#choices [aria-pressed=true], #choices output')
                    before = choice.inner_text()
                    page.keyboard.press('x')
                    assert choice.inner_text() != before, page.url
                    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                    assert page.evaluate('document.documentElement.scrollHeight <= innerHeight+1')
                    seen += 1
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
                expect(page.locator('#playing')).to_have_text('暂停')
                page.keyboard.press('Space')
                page.locator('#timeline').fill(page.locator('#timeline').get_attribute('max'))
                expect(page.locator('#playing')).to_have_text('从头播放')
        assert seen == 50
        page.context.set_offline(False)
        page.set_viewport_size({'width': 1366, 'height': 860})
        page.goto(base + '#/')
        expect(page.locator('.shelf .episode')).to_have_count(3)

        def frame():
            expect(page.locator('.tour.showing .ready')).to_be_visible()
            return page.frame_locator('iframe[data-loop]')

        for i, slug in enumerate(SLUGS):
            page.locator('.shelf .episode').nth(i).click()
            expect(frame().locator('#number')).to_contain_text('01 /')
            page.keyboard.press('ArrowRight')
            expect(frame().locator('#number')).to_contain_text('02 /')
            assert 'episode=' + slug + '&scene=' in page.url
            link = page.url
            page.locator('.tour-bar a').click()
            expect(page.locator('.episode-link')).to_be_visible()
            page.go_back()
            expect(page).to_have_url(link)
            expect(frame().locator('#number')).to_contain_text('02 /')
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
            expect(frame().locator('#playing')).to_have_text('播放')
            assert page.evaluate("JSON.parse(localStorage.getItem('llm-progress')).last") == name
            page.locator('.tour-bar button').click()
            expect(page).to_have_url(chapter)
        assert not errors, errors
        browser.close()
        print('PASS 25 幕离线双尺寸、切换条件、进度、讲稿、3 集首页入口和 8 个章节往返')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    parser.add_argument('--channel', default=None)
    args = parser.parse_args()
    run(args.base.rstrip('/') + '/', args.channel)
