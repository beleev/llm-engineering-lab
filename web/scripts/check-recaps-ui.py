"""在实际课程页逐张检查回看图与播放地址，并走通放大、章节往返和手机布局。"""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs

from playwright.sync_api import expect, sync_playwright

INDEX = json.loads((Path(__file__).resolve().parents[1] / 'src/data/recaps.json').read_text())


def run(base, channel):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel)
        page = browser.new_page(viewport={'width': 1440, 'height': 900}, reduced_motion='reduce')
        page.set_default_timeout(5000)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(base + '#/')
        page.locator('.sidebar .leaf').first.wait_for(state='attached')
        routes = page.evaluate("""() => Object.fromEntries(document.querySelector('#app')
            .__vue_app__.config.globalProperties.$router.getRoutes().map(r => [r.name, [r.path,r.meta.stage]]))""")
        panel = page.locator('.recap')
        preview = panel.locator('.preview img')
        link = panel.locator('figcaption a')
        total = 0
        for name, frames in INDEX.items():
            path, stage = routes[name]
            page.goto(base + '#' + path)
            expect(panel.locator('figcaption')).to_contain_text(frames[0]['title'])
            panel.scroll_into_view_if_needed()
            # 回看图可能会随滚动定位，核对实际页码，手动翻完一圈。
            page.locator('.page-enter-active').wait_for(state='detached')
            page.evaluate('new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')
            visited = set()
            for i in range(len(frames)):
                if i:
                    panel.get_by_role('button', name='下一张回看图').click()
                current = parse_qs(link.get_attribute('href').split('?')[1])
                assert current['episode'] == [stage]
                scene, step = current['scene'][0], float(current.get('step', ['1'])[0])
                frame = next(f for f in frames if f['scene']==scene and f['step']==step)
                expect(preview).to_have_attribute('alt', frame['title'])
                assert preview.evaluate('async e => { await e.decode(); return e.naturalWidth > 600 }')
                assert f'{stage}-{scene}-{frame["step"]}-' in preview.get_attribute('src')
                visited.add((scene, step))
            assert len(visited)==len(frames), (name, visited)
            total += len(frames)
        print(f'PASS {len(INDEX)} 章，{total} 张截图和播放地址', flush=True)

        page.goto(base + '#/basic/forward#point-4')
        expect(panel.locator('figcaption')).to_contain_text('堆层与感受野')
        panel.locator('.preview').click()
        dialog = panel.locator('dialog')
        expect(dialog).to_be_visible()
        page.keyboard.press('ArrowRight')
        expect(dialog.locator('img')).to_have_attribute('alt','保存中间结果')
        page.keyboard.press('Escape')
        expect(dialog).to_be_hidden()
        link.click()
        player = page.frame_locator('iframe[data-loop]')
        expect(player.locator('#guide')).to_have_attribute('data-scene', 'forward')
        expect(player.locator('#crumb')).to_have_text('保存中间结果')
        page.locator('.tour-bar button').click()
        expect(page.locator('#point-4')).to_be_in_viewport()
        page.set_viewport_size({'width': 390, 'height': 844})
        page.goto(base + '#/basic/data#sec-points')
        expect(panel).to_be_in_viewport()
        panel.locator('.preview').click()
        expect(dialog.locator('img')).to_be_in_viewport()
        assert dialog.evaluate('d => d.scrollWidth <= d.clientWidth + 1')
        dialog.locator('a').click()
        expect(player.locator('#guide')).to_have_attribute('data-mode','story')
        assert not errors, errors
        browser.close()
        print('PASS 截图与正文定位、放大翻图、回到实验、手机播放')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://localhost:5173/llm-engineering-lab/')
    parser.add_argument('--channel')
    args = parser.parse_args()
    run(args.base, args.channel)
