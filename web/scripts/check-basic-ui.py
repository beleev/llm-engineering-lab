"""检查第一阶段交互 HTML 的离线计算、移动布局和站内章节跳转。"""
import argparse
import base64
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

CHAPTERS = {'data': 'data', 'forward': 'forward', 'backward': 'backward', 'optim-sample': 'optim'}
STEPS = {
    'overview': [1], 'data': [1, 1.1, 2, 3],
    'forward': [1, 1.1, 1.2, 1.3, 2, 2.1, 3, 3.1, 3.2, 3.3, 3.4, 4, 4.1, 5, 5.1, 6, 7, 7.1, 7.2,
                8, 8.1, 9, 9.1, 9.2, 9.3, 10, 10.1, 10.2, 11, 12],
    'backward': [1, 1.1, 2, 2.1, 2.2, 3, 3.1, 4, 5, 6],
    'optim': [1, 1.1, 1.2, 1.3, 1.4, 2, 2.1, 2.2, 3, 4, 5, 5.1, 5.2, 5.3, 5.4],
}
RESULTS = {
    'forward/3': ['Q · 查询', 'K · 标记', 'V · 内容'],
    'forward/3.1': ['−1.161'], 'forward/3.2': ['0.248'], 'forward/3.3': ['−0.189'],
    'forward/6': ['35.4%'], 'forward/7': ['0.250'],
    'forward/10.2': ['14.3%', '22.9%'], 'backward/6': ['1.443', '1.541'],
    'optim/5.4': ['85.0%'],
}


def open_lab(context):
    context.locator('#directory').click()
    context.locator('#browse').click()


def check_matrix(page):
    cells = page.locator('#sketch [data-cell]')
    expect(cells).to_have_count(12)
    cells.first.click()
    expect(cells.first).to_have_attribute('aria-pressed', 'true')
    cells.first.focus()
    page.keyboard.press('ArrowRight')
    expect(cells.nth(1)).to_have_attribute('aria-pressed', 'true')
    assert page.url.endswith('#forward/3.1')
    page.locator('#calc').click()
    expect(page.locator('#numHint')).to_contain_text('第 1 行、第 2 列')
    expect(page.locator('#working')).to_contain_text(page.locator('#cellReadout').inner_text().split('→')[-1].strip())
    page.keyboard.press('Escape')
    page.locator('#next').click()
    page.locator('#prev').click()
    expect(cells.nth(1)).to_have_attribute('aria-pressed', 'true')


def check_slider(page, name):
    dial = page.locator('#control input')
    dial.focus()
    page.keyboard.press('Home')
    if name == 'backward/1.1':
        expect(page.locator('#takeaway')).to_contain_text('少了')
    if name == 'optim/5.4':
        expect(page.locator('#sketch')).to_contain_text('14.3%')
    page.keyboard.press('End')
    if name == 'backward/1.1':
        expect(page.locator('#takeaway')).to_contain_text('多了')
    if name == 'optim/5.4':
        expect(page.locator('#sketch')).to_contain_text('85.0%')
    assert page.url.endswith('#' + name)


def check_guided(page, file):
    """不碰图内控件，仅靠底部按钮走完所有条件，并验证自动对照不覆盖手动选择。"""
    page.context.set_offline(True)
    page.set_viewport_size({'width': 810, 'height': 580})
    page.goto(file.as_uri())
    seen = page.evaluate("""() => {
        const $=s=>document.querySelector(s)
        const steps={}
        for(let i=0;i<85;i++) {
            const n=$('.track').getAttribute('aria-valuenow')
            const buttons=document.querySelectorAll('#control [data-choice]')
            const title=$('#control [aria-pressed=true]')?.textContent ?? $('#control output')?.textContent
            if(!$('#sketch [data-description]')) throw Error('缺图内说明 '+n)
            const states=steps[n]??=[]
            states.push(title)
            if(title && !$('.case-count').textContent.startsWith('图内 '+states.length+'/')) throw Error('图内进度错误 '+n)
            if(!$('#next').hasAttribute('data-within') && buttons.length) {
                for(const b of buttons) if(!states.includes(b.textContent)) throw Error('漏看 '+b.textContent)
            }
            if(n==='26') break
            $('#next').click()
        }
        return steps
    }""")
    assert list(seen) == [str(i) for i in range(1, 27)]
    assert len(seen['1']) == 6 and len(seen['13']) == 3
    assert seen['14'] == ['原样', '只换 K', '只清空 V', '遮住 e₂']
    assert seen['19'] == ['输出表', '归一化', '前馈层', '注意力', '两个 l']
    assert seen['20'] == ['更新前', '第 1 次', '第 4 次']
    assert seen['22'] == ['1 次', '5 次', '20 次']
    expect(page.locator('#takeaway')).to_contain_text('hello')
    page.locator('#next').click()
    expect(page.locator('#prev')).to_be_disabled()
    page.locator('#control input').fill('430')
    page.locator('#next').click()
    page.locator('#prev').click()
    expect(page.locator('#control input')).to_have_value('430')
    page.goto(file.as_uri() + '#overview/13')
    page.locator('#control input').fill('0')
    page.locator('#prev').click()
    expect(page.locator('#control output')).to_have_text('35.4%')
    page.goto(file.as_uri() + '#overview/11')
    page.get_by_role('button', name='最近 3 格', exact=True).click()
    page.goto(file.as_uri() + '#overview/13')
    expect(page.locator('#control output')).to_have_text('50.2%')
    expect(page.locator('.case-count')).to_have_text('图内 1/3')
    page.goto(file.as_uri() + '#overview/22')
    page.get_by_role('button', name='5 次', exact=True).click()
    page.keyboard.press('ArrowRight')
    expect(page.locator('#control [aria-pressed=true]')).to_have_text('20 次')
    expect(page.locator('#next')).to_contain_text('用第 5 次续写')
    page.locator('#next').click()
    expect(page.locator('#why')).to_contain_text('第 5 次')
    page.goto('about:blank')
    print('PASS 1.0 底部单键遍历、图内说明、回退及手动选择保留', flush=True)


def same_view(canvas, original):
    """Chrome 对同一 WebGL 帧重复截图时，抗锯齿边缘偶尔有个位色阶的舍入差。"""
    current = canvas.screenshot()
    if current == original:
        return True
    return canvas.evaluate("""async (_, images) => {
        const [a,b]=await Promise.all(images.map(async data=>{
            const bytes=Uint8Array.from(atob(data), ch=>ch.charCodeAt(0))
            const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}))
            const ctx=new OffscreenCanvas(image.width,image.height).getContext('2d')
            ctx.drawImage(image,0,0)
            return ctx.getImageData(0,0,image.width,image.height)
        }))
        if (a.width!==b.width || a.height!==b.height) return false
        let changed=0
        return a.data.every((v,i)=>v===b.data[i] || (Math.abs(v-b.data[i])===1 && ++changed<=4))
    }""", [base64.b64encode(shot).decode() for shot in (original, current)])


def check_space(page, file):
    """相机可单独旋转，前后两步复用同一画布，禁用 WebGL 仍能做对照。"""
    page.context.set_offline(True)
    page.set_viewport_size({'width': 850, 'height': 716})
    page.goto(file.as_uri() + '#overview/8')
    screen = page.locator('#sketch')
    canvas = page.locator('canvas.spatial')
    expect(canvas).to_be_visible()
    tip = screen.locator('[data-follow="keyEnd"]')
    start = tip.get_attribute('transform')
    original_labels = screen.inner_html()
    origin = canvas.screenshot()
    rect = screen.bounding_box()
    x, y = rect['x'] + rect['width'] / 3, rect['y'] + rect['height'] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 94, y + 28, steps=6)
    page.mouse.up()
    assert tip.get_attribute('transform') != start
    assert not same_view(canvas, origin)
    expect(screen).to_contain_text('−0.020')
    screen.dblclick()
    expect(tip).to_have_attribute('transform', start)
    screen.blur()
    assert screen.inner_html() == original_labels
    assert same_view(canvas, origin)
    page.evaluate("window.originalCanvas = document.querySelector('canvas.spatial')")
    page.locator('#next').click()
    assert page.evaluate("window.originalCanvas === document.querySelector('canvas.spatial')")
    page.locator('#prev').click()
    expect(tip).to_have_attribute('transform', start)
    assert screen.inner_html() == original_labels
    assert same_view(canvas, origin)
    # 开场可以手动走完整层。转动整层不会修改分配或触发翻页。
    page.goto(file.as_uri() + '#overview/1')
    progress = page.get_by_role('slider', name='追踪 l₄')
    progress.fill('430')
    expect(page.locator('#takeaway')).to_contain_text('35.4%')
    progress.fill('1000')
    expect(page.locator('#control output')).to_have_text('猜字母')
    expect(page.locator('#counter')).to_contain_text('第 1 / 26 步')
    page.goto(file.as_uri() + '#overview/9')
    page.get_by_role('button', name='填 0', exact=True).click()
    expect(screen).to_contain_text('30.1%')
    page.get_by_role('button', name='填 −∞', exact=True).click()
    expect(screen).to_contain_text('未来份额  0%')
    page.goto(file.as_uri() + '#overview/13')
    weight = page.get_by_role('slider', name='e₂ 的份额')
    weight.fill('0')
    expect(screen).to_contain_text('0.491')
    weight.fill('1000')
    expect(screen).to_contain_text('−0.189')
    screen.focus()
    page.keyboard.press('ArrowUp')
    expect(weight).to_have_value('1000')
    page.locator('#next').click()
    page.get_by_role('button', name='只清空 V', exact=True).click()
    expect(screen).to_contain_text('首选 s')
    page.get_by_role('button', name='遮住 e₂', exact=True).click()
    expect(screen).to_contain_text('首选 p')
    page.goto(file.as_uri() + '#overview/20')
    page.get_by_role('button', name='第 4 次', exact=True).click()
    for loss in ('1.2705', '1.2758', '1.1667'):
        expect(screen).to_contain_text(loss)
    # 在独立的标签页模拟显卡不可用。
    fallback = page.context.new_page()
    fallback.add_init_script("""const get = HTMLCanvasElement.prototype.getContext
        HTMLCanvasElement.prototype.getContext = function (type, ...args) {
          return type === 'webgl2' ? null : get.call(this, type, ...args)
        }""")
    fallback.goto(file.as_uri() + '#overview/14')
    expect(fallback.locator('canvas.spatial')).to_be_hidden()
    fallback.get_by_role('button', name='只换 K', exact=True).click()
    expect(fallback.locator('#sketch')).to_contain_text('18.8%')
    fallback.get_by_role('button', name='只清空 V', exact=True).click()
    expect(fallback.locator('#sketch')).to_contain_text('0.317')
    fallback.goto(file.as_uri() + '#overview/19')
    expect(fallback.locator('#sketch')).to_contain_text('0.0637')
    for gradient in ['0.1216', '0.1243', '0.1218', '0.6678']:
        fallback.locator('#next').click()
        expect(fallback.locator('#sketch')).to_contain_text(gradient)
    expect(fallback.locator('#sketch polygon').first).to_be_visible()
    fallback.close()
    page.goto('about:blank')
    print('PASS WebGL 旋转、复位、画布复用、前后步与无 WebGL 降级', flush=True)


def check_offline(page, file):
    page.context.set_offline(True)
    for width, height in [(1366, 810), (330, 645), (670, 580), (1008, 580)]:
        page.set_viewport_size({'width': width, 'height': height})
        page.goto(file.as_uri())
        for scene, steps in STEPS.items():
            # 每个技术章节独立结束，离开时回到故事。
            if scene != 'overview':
                page.goto(file.as_uri() + '#' + scene + '/1')
            for step in steps:
                name = f'{scene}/{step}'
                assert page.url.endswith('#' + name), page.url
                expect(page.locator('#takeaway')).not_to_be_empty()
                expect(page.locator('dialog[open], #drawing button, #rail button')).to_have_count(0)
                expect(page.locator('#sketch')).not_to_be_empty()
                for number in RESULTS.get(name, []):
                    expect(page.locator('#drawing')).to_contain_text(number)
                if name == 'optim/5.3':
                    expect(page.locator('#sketch')).to_contain_text('hello')
                if name == 'forward/3.1':
                    check_matrix(page)
                if page.locator('#control input').count():
                    check_slider(page, name)
                if scene == 'overview':
                    page.locator('#calc').click()
                    expect(page.locator('#insight p')).not_to_be_empty()
                    page.keyboard.press('Escape')
                elif width == 330 and page.locator('#calc').is_visible():
                    page.locator('#calc').click()
                    expect(page.locator('#working')).not_to_be_empty()
                    assert page.locator('#arithmetic').evaluate('el => el.scrollWidth <= el.clientWidth + 1'), name
                    page.keyboard.press('Escape')
                bounds = page.evaluate("""() => {
                  const root=document.documentElement
                  return [root.scrollWidth-innerWidth,root.scrollHeight-innerHeight]
                }""")
                assert bounds == [0, 0], (page.url, width, bounds)
                if scene != 'overview':
                    page.locator('#next').click()
            assert page.url.endswith('#overview/1')
        page.locator('#directory').click()
        expect(page.locator('#chapters [data-index]')).to_have_count(sum(map(len, STEPS.values())))
        page.locator('#chapters details').nth(2).locator('summary').click()
        page.locator('#chapters button').filter(has_text='三张矩阵').click()
        assert page.url.endswith('#forward/3')
        open_lab(page)
        if width < 900:
            page.locator('#showMap').click()
            outline = page.locator('#structure')
        else:
            outline = page.locator('#map')
        expect(outline).to_contain_text('Transformer Block')
        outline.locator('[data-node="attn"]').click()
        page.locator('#viewTable').click()
        for name, cols in [('Q', 3), ('权重', 4), ('前馈', 6), ('词表', 6)]:
            page.locator('#tensors').get_by_role('button', name=name, exact=True).click()
            expect(page.locator('#tensors tbody tr')).to_have_count(4)
            expect(page.locator('#tensors tr.picked td')).to_have_count(cols)
            assert page.locator('#tensors').evaluate('el => el.scrollWidth <= el.clientWidth')
        page.keyboard.press('Escape')
        page.locator('#jump').click()
        assert page.url.endswith('#forward/3')
        page.locator('#prev').click()
        assert page.url.endswith('#forward/2.1')
        open_lab(page)
        if width == 330:
            for scene, count in [('overview', 1), ('data', 4), ('forward', 12), ('backward', 6), ('optim', 5)]:
                page.locator(f'nav [data-scene="{scene}"]').click()
                for n in range(1, count + 1):
                    if n > 1:
                        page.locator(f'#steps [data-step="{n}"]').click()
                    page.locator('#more').click()
                    expect(page.locator('#source code')).not_to_be_empty()
                    page.keyboard.press('Escape')
                    expect(page.locator('#source')).not_to_be_visible()
        page.locator('#resume').click()
        assert page.url.endswith('#forward/2.1')

    def open_step(name):
        if page.locator('#lab').is_visible():
            page.locator('#resume').click()
        page.goto(file.as_uri() + '#' + name)
        scene, step = name.split('/')
        if name != 'data/4':
            expect(page.locator('#guide')).to_have_attribute('data-scene', scene)
            open_lab(page)
        expect(page.locator('nav [aria-current]')).to_have_attribute('data-scene', scene)
        if scene != 'overview':
            expect(page.locator('#steps [aria-current]')).to_have_attribute('data-step', step)

    open_step('overview/1')
    for label in ['训练一次', '练到第 5 次', '练到第 20 次']:
        page.get_by_text(label, exact=True).click()
    expect(page.locator('.attempt b')).to_have_text('o')
    page.keyboard.press('r')
    expect(page.locator('.attempt b')).to_have_text('s')
    open_step('data/1')
    page.locator('[data-key="swap"][data-value="1"]').click()
    expect(page.locator('.readback b')).to_have_text('heool')
    open_step('data/2')
    page.get_by_text('后移一格', exact=True).click()
    expect(page.locator('.pair:last-child b')).to_have_text(list('ello'))
    page.locator('[data-key="start"][data-value="43"]').click()
    expect(page.locator('.slice .invalid')).to_have_count(3)
    open_step('data/4')
    page.locator('[data-key="mergesDone"][data-value="4"]').click()
    expect(page.locator('.squares .live')).to_have_count(4)
    open_step('forward/4')
    page.locator('[data-key="cell"][data-value="7"]').click()
    expect(page.locator('#result')).to_contain_text('遮住')
    page.locator('#steps [data-step="5"]').click()
    before = page.locator('.compare strong').all_text_contents()
    assert before[0] == before[1]
    page.get_by_text('取消遮挡', exact=True).click()
    after = page.locator('.compare strong').all_text_contents()
    assert after[0] != after[1]
    open_step('forward/11')
    a,b = page.locator('.reach strong').all_text_contents()
    assert a == b
    page.locator('[data-key="layers"][data-value="2"]').click()
    a,b = page.locator('.reach strong').all_text_contents()
    assert a != b
    page.locator('#steps [data-step="12"]').click()
    grad = page.locator('.vector.green').inner_text()
    page.locator('[data-key="cacheMode"][data-value="1"]').click()
    expect(page.locator('.vector.faded')).to_contain_text('—')
    page.locator('[data-key="cacheMode"][data-value="2"]').click()
    assert page.locator('.vector.green').inner_text() == grad
    open_step('backward/4')
    page.locator('[data-key="detail"][data-value="1"]').click()
    page.locator('[data-key="omit"][data-value="1"]').click()
    expect(page.locator('.audit .bad')).to_be_visible()
    open_step('backward/5')
    page.locator('[data-key="missing"][data-value="1"]').click()
    page.locator('#steps [data-step="6"]').click()
    expect(page.locator('.audit .bad')).to_be_visible()
    page.get_by_text('两处相加', exact=True).click()
    expect(page.locator('.audit .ok')).to_be_visible()
    open_step('optim/5')
    for _ in range(4):
        page.locator('[data-key="generate"]').click()
    expect(page.locator('.writing b')).to_have_text(list('hello'))
    page.locator('[data-key="parallel"][data-value="1"]').click()
    expect(page.locator('.packed > div')).to_have_count(4)
    page.locator('#resume').click()
    page.context.set_offline(False)


def check_chapters(page, base):
    for width, height in [(1366, 860), (390, 844)]:
        page.set_viewport_size({'width': width, 'height': height})
        page.goto('about:blank')
        page.goto(base + '#/basic')
        inline = page.frame_locator('iframe[data-inline]')
        expect(inline.locator('#guide')).to_have_attribute('data-scene', 'overview')
        inline.locator('#directory').click()
        inline.locator('#chapters details').nth(2).locator('summary').click()
        inline.locator('#chapters [data-index="10"]').click()
        expect(inline.locator('#takeaway')).to_contain_text('RMSNorm')
        open_lab(inline)
        scale = '#figure [data-key="scale"][data-value="3"]'
        inline.locator(scale).click()
        inline.locator('#resume').click()
        page.locator('.training-bar a').click()
        link = base + '#/demo?episode=basic&scene=forward&step=2.1'
        expect(page).to_have_url(link)
        frame = page.frame_locator('iframe[data-loop]')
        expect(frame.locator('#takeaway')).to_contain_text('RMSNorm')
        open_lab(frame)
        expect(frame.locator(scale)).to_have_attribute('aria-pressed', 'true')
        page.keyboard.press('Escape')
        expect(frame.locator('#lab')).not_to_be_visible()
        page.keyboard.press('Escape')
        expect(page).to_have_url(base + '#/basic')
        expect(inline.locator('#takeaway')).to_contain_text('RMSNorm')
        page.locator('.training-bar a').click()
        expect(page).to_have_url(link)
        page.reload()
        expect(frame.locator('#takeaway')).to_contain_text('RMSNorm')
        page.keyboard.press('ArrowLeft')
        expect(page).to_have_url(link[:-2])
        page.keyboard.press('Escape')
        expect(page).to_have_url(base + '#/basic')
        expect(inline.locator('#crumb')).to_have_text('计算尺度')
        for path, scene in CHAPTERS.items():
            url = base + '#/basic/' + path
            page.goto(url)
            button = page.locator('.chapter-heading a[href*="episode=basic"]')
            expect(button).to_have_count(1)
            expect(button).to_contain_text('交互演示')
            button.click()
            target = base + '#/demo?episode=basic&scene=' + scene
            expect(page).to_have_url(target)
            expect(frame.locator('#guide')).to_have_attribute('data-scene', scene)
            expect(frame.locator('#lab')).not_to_be_visible()
            frame.locator('#next').click()
            expect(page).to_have_url(target + '&step=1.1')
            page.locator('.tour-bar button').click()
            expect(page).to_have_url(url)


def run(args):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        context = browser.new_context()
        page = context.new_page()
        errors = []
        context.on('weberror', lambda exc: errors.append(str(exc.error)))
        page.set_default_timeout(5000)
        page.emulate_media(reduced_motion='reduce')
        check_guided(page, args.dist.resolve() / 'tours/basic.html')
        check_space(page, args.dist.resolve() / 'tours/basic.html')
        check_offline(page, args.dist.resolve() / 'tours/basic.html')
        check_chapters(page, args.base.rstrip('/') + '/')
        assert not errors, errors
        browser.close()
        print('PASS 第一阶段 60 步图解、矩阵选格、拖动、离线布局、源码、遮挡、梯度检查、生成、1.0 展开和四章往返')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173/llm-engineering-lab/')
    parser.add_argument('--channel')
    parser.add_argument('--dist', type=Path, default=Path(__file__).resolve().parents[1] / 'dist')
    run(parser.parse_args())
