"""在 Vite 或构建预览服务上检查序章、放映和章节之间的双向导航。"""
import argparse

from playwright.sync_api import expect, sync_playwright


def run(base, channel=None):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel, args=['--disable-dev-shm-usage'])
        page = browser.new_page(viewport={'width': 1366, 'height': 860})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))

        def tour():
            expect(page.locator('.tour .ready')).to_be_visible()
            return page.locator('iframe[data-loop]').element_handle().content_frame()

        def progress():
            return page.evaluate("JSON.parse(localStorage.getItem('llm-progress'))")

        page.goto(base + '#/')
        preview = tour()
        expect(page.locator('.level-btn')).to_have_text(['冲刺 12', '主干 42', '全部 127'])
        expect(page.locator('#sidebar a[href="#/demo"]')).to_have_count(0)
        expect(page.locator('.tour-heading .tour-caption')).to_have_text('交互演示· AI是怎么回答问题的')
        expect(page.locator('.cover .start')).to_have_text('开始交互演示')
        expect(page.locator('.onboarding:first-child')).to_be_visible()
        expect(page.locator('section[aria-label="交互专题"]')).to_have_count(0)
        expect(page.locator('a[href^="#/demo?episode="], a[download][href*="/tours/"]')).to_have_count(0)
        expect(preview.locator('#ctl')).to_be_hidden()
        assert not preview.evaluate('auto')
        assert preview.evaluate('starts.at(-1)') == 151
        before = progress()
        page.locator('.cover .start').click()
        expect(page.locator('.showing .stage')).to_be_visible()
        assert tour() == preview
        expect(preview.locator('#play')).to_have_text('暂停')
        page.keyboard.press('ArrowRight')
        expect(page).to_have_url(base + '#/demo?scene=2')
        page.keyboard.press('n')
        expect(preview.locator('#pane')).to_be_visible()
        page.keyboard.press('Escape')
        expect(preview.locator('#pane')).to_be_hidden()
        assert progress() == before
        page.keyboard.press('Escape')
        expect(page.locator('.cover')).to_be_visible()
        assert tour() == preview

        page.emulate_media(reduced_motion='reduce')
        # 等封面收起后再滚动，避免点击仍在移动的按钮时浏览器自动把它滚回视口。
        page.wait_for_function("!document.querySelector('.tour .stage').getAnimations().length")
        page.evaluate('window.scrollTo(0, 160)')
        page.locator('.cover .start').click()
        frame = tour()
        expect(frame.locator('#clock')).to_have_text('01 / 13')
        frame.locator('#locations button').nth(2).click()
        expect(frame.locator('#clock')).to_have_text('06 / 13')
        page.go_back()
        page.wait_for_function('Math.abs(scrollY - 160) < 2')

        # 从分享链接打开演示，仍可阅读对应章节并后退到原场景。
        scenes = preview.evaluate("S.flatMap((s, i) => s[7] ? [[s[7], i + 1]] : [])")
        routes = page.evaluate("""() => Object.fromEntries(document.querySelector('#app')
            .__vue_app__.config.globalProperties.$router.getRoutes().map(r=>[r.name,r.path]))""")

        def check_chapter(name):
            expect(page).to_have_url(base + '#' + routes[name])
            expect(page.locator('.chapter-heading .page-title')).to_be_visible()
            expect(page.locator('.chapter-heading a[href^="#/demo?scene="]')).to_have_count(0)
            assert progress()['last'] == name and 'demo' not in progress()['visited']

        for name, scene in scenes:
            url = base + f'#/demo?scene={scene}'
            page.goto(url)
            frame = tour()
            expect(frame.locator('#clock')).to_have_text(f'{scene:02} / 13')
            assert not frame.evaluate('auto')
            page.locator('.tour-bar a').click()
            check_chapter(name)
            page.go_back()
            expect(page).to_have_url(url)
            expect(tour().locator('#clock')).to_have_text(f'{scene:02} / 13')

        page.set_viewport_size({'width': 390, 'height': 844})
        page.goto(base + '#/demo?scene=13')
        targets = ['basic-forward', 'basic-backward', 'finetune-sft', 'finetune-grpo-variants',
                   'models-generation', 'agent-loop']
        for i, name in enumerate(targets):
            frame = tour()
            expect(frame.locator('#guideText')).to_contain_text('阅读对应章节')
            frame.locator('#locations button').nth(i).click()
            check_chapter(name)
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.go_back()
            expect(page).to_have_url(base + '#/demo?scene=13')

        assert not errors, errors
        browser.close()
        print(f'PASS 首页展开、{len(scenes)} 个场景直达与章节往返、6 个片尾入口、阅读进度、键盘与返回位置')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    parser.add_argument('--channel', default=None)
    args = parser.parse_args()
    run(args.base.rstrip('/') + '/', args.channel)
