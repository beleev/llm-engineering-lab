"""在 Vite 或构建预览服务上检查序章、放映和章节之间的双向导航。"""
import argparse

from playwright.sync_api import expect, sync_playwright


def run(base):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=['--disable-dev-shm-usage'])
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
        expect(preview.locator('#ctl')).to_be_hidden()
        assert not preview.evaluate('auto')
        assert preview.evaluate('starts.at(-1)') == 151
        before = progress()
        page.locator('.cover').click()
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

        # 场次、时长从独立演示读取，避免网页和动画改动后悄悄错位。
        clips = preview.evaluate("""() => Object.fromEntries(S.flatMap((s,i) =>
            s[7] ? [[s[7], [i+1, cuts[i]]]] : []))""")
        routes = page.evaluate("""() => Object.fromEntries(document.querySelector('#app')
            .__vue_app__.config.globalProperties.$router.getRoutes().map(r=>[r.name,r.path]))""")
        page.emulate_media(reduced_motion='reduce')
        for name, (scene, seconds) in clips.items():
            url = base + '#' + routes[name]
            page.goto(url)
            link = page.locator('.clip')
            expect(link).to_have_attribute('href', '#/demo?scene=' + str(scene))
            expect(link).to_contain_text(str(seconds) + ' 秒')
            link.click()
            frame = tour()
            expect(frame.locator('#clock')).to_have_text(f'{scene:02} / 13')
            assert not frame.evaluate('auto')
            assert progress()['last'] == name and 'demo' not in progress()['visited']
            page.locator('.tour-bar button').click()
            expect(page).to_have_url(url)
            expect(link).to_be_visible()

        page.evaluate('window.scrollTo(0, 880)')
        page.locator('.tour-link').click()
        frame = tour()
        expect(frame.locator('#clock')).to_have_text('01 / 13')
        frame.locator('#locations button').nth(2).click()
        expect(frame.locator('#clock')).to_have_text('06 / 13')
        page.go_back()
        page.wait_for_function('Math.abs(scrollY - 880) < 2')

        page.set_viewport_size({'width': 390, 'height': 844})
        page.goto(base + '#/demo?scene=13')
        targets = ['basic-forward', 'basic-backward', 'finetune-sft', 'finetune-grpo-variants',
                   'models-generation', 'agent-loop']
        for i, name in enumerate(targets):
            frame = tour()
            expect(frame.locator('#guideText')).to_contain_text('阅读对应章节')
            frame.locator('#locations button').nth(i).click()
            expect(page).to_have_url(base + '#' + routes[name])
            expect(page.locator('.clip')).to_be_visible()
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.go_back()
            expect(page).to_have_url(base + '#/demo?scene=13')

        assert not errors, errors
        browser.close()
        print(f'PASS 首页展开、{len(clips)} 个章节片段、6 个片尾入口、阅读进度、键盘与返回位置')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    run(parser.parse_args().base.rstrip('/') + '/')
