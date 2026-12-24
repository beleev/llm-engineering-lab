"""先 npm run build，再用 python scripts/capture-recaps.py [--channel chrome] 更新要点截图。"""
import argparse
import base64
import json
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / 'src/assets/recaps'
INDEX = ROOT / 'src/data/recaps.json'


def capture(channel):
    frames = json.loads(subprocess.check_output(['node', 'scripts/recap-frames.mjs'], cwd=ROOT))
    index = {}
    IMAGES.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel)
        page = browser.new_page(viewport={'width': 920, 'height': 736}, reduced_motion='reduce')
        page.context.set_offline(True)
        session = page.context.new_cdp_session(page)
        page.set_default_timeout(4000)
        stage = None
        for frame in frames:
            if stage != frame['stage']:
                stage = frame['stage']
                print('截取', stage, flush=True)
                page.goto((ROOT / 'dist/tours' / (stage+'.html')).as_uri())
                # 静态回看图无法拖动，保留画布高度，避免在截取下沿露出半行操作提示。
                page.add_style_tag(content='.orbit-hint { visibility:hidden }')
                page.evaluate('document.fonts.ready')
            chapter, scene, step = frame['chapter'], frame['scene'], frame['step']
            fragment = f'#{scene}/{step}'
            page.evaluate('hash => location.hash = hash', fragment)
            # 等待播放器处理 hashchange。旧画面和新画面可能属于同一个实验。
            page.evaluate('new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')
            assert page.url.endswith(fragment), frame
            assert page.locator('#guide').get_attribute('data-scene') == scene, frame
            assert int(page.locator('.track').get_attribute('aria-valuenow')) == frame['order'], frame
            # 保留问题、提示和完整图解，排除上下导航与操作区，避免截图里出现假按钮。
            clip = page.evaluate("""() => {
                const top = Math.floor(document.querySelector('#question').getBoundingClientRect().top)-14
                const bottom = Math.ceil(document.querySelector('#sketch').getBoundingClientRect().bottom)+8
                return { x:0, y:top, width:innerWidth, height:bottom-top, scale:1 }
            }""")
            assert 0 <= clip['y'] and 300 <= clip['height'] <= 720, (frame,clip)
            shot = session.send('Page.captureScreenshot', {'format':'webp','quality':91,'clip':clip})
            filename = f'{stage}-{scene}-{step}'
            (IMAGES / (filename+'.webp')).write_bytes(base64.b64decode(shot['data']))
            index.setdefault(chapter, []).append({
                'scene': scene, 'step': step, 'order': frame['order'],
                'point': frame['point'], 'title': frame['title'],
            })
        browser.close()
    INDEX.write_text(json.dumps(index, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(len(index), '章', len(frames), '张回看图')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channel')
    capture(parser.parse_args().channel)
