"""Walk Orla's saved review on the shared loopback server without a rebuild."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright


HERE = Path(__file__).resolve().parent
SITE = 'http://127.0.0.1:5204/'
START = SITE + 'sculpt/'
DEFAULT = HERE.parents[1] / '.cache/body83/sequence/review'


def inspect(browser, output):
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    captures = {}

    def open_page(url):
        page = browser.new_page(viewport=dict(width=775, height=923),
                                permissions=['clipboard-write', 'clipboard-read'])
        page.set_default_timeout(12000)
        page.route('**/*', lambda r: r.continue_() if r.request.url.startswith(SITE) else r.abort())
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
        page.on('response', lambda r: errors.append(f'{r.status} {r.url}') if r.status >= 400 else None)
        page.goto(url)
        return page

    page = open_page(START)

    def state():
        return {k:v[0] for k,v in parse_qs(urlsplit(page.url).query).items()}

    def ready():
        page.wait_for_selector('#desk[aria-busy=false], #error:not([hidden])')
        assert not page.locator('#error').is_visible(), page.locator('#error').inner_text()
        assert not errors, errors
        assert page.locator('#film button[aria-pressed=true]').count() == 1
        assert page.evaluate('document.body.scrollWidth <= innerWidth')

    def hit(selector):
        page.locator(selector).click()
        ready()

    def snap(name):
        ready()
        page.wait_for_function("""()=>Array.from(document.querySelectorAll('#desk img')).every(
            el=>el.hidden||el.complete&&el.naturalWidth)""")
        page.mouse.move(1,1)
        page.screenshot(path=output/(name+'.png'),animations='disabled')
        captures[name] = page.url
        print(name, flush=True)

    def step(n):
        hit(f'#film button:nth-child({n})')
        assert state()['step'] == str(n)

    def move(to):
        hit(f'#destinations button[data-page="{to}"]')
        assert page.locator('body').get_attribute('data-page') == to

    def choose(selector, text):
        hit(selector)
        page.get_by_role('dialog').get_by_role('button', name=text, exact=True).click()
        ready()

    def point():
        return page.locator('#pair figure i').evaluate_all(
            '(items)=>items.map(p=>[p.style.left,p.style.top,p.style.display])')

    def resolution():
        page.wait_for_function("document.querySelector('#photo').naturalWidth===5632")

    ready()
    pin = json.loads((HERE.parent/'83-body/orbit-locks.json').read_text())['report']
    assert state()['walk'] == pin
    assert page.locator('#film button').count() == 10
    assert not page.locator('#subjects *').count()
    assert page.locator('#backStep').is_disabled()
    snap('workspace-start')
    quality = json.loads((HERE.parent/'83-body/orbit-quality.json').read_text())
    hit('#area')
    assert state()['panel'] == 'quality' and state()['qa'] == quality['quality']
    assert 'Stop at step 1' in page.locator('#inspectBody').inner_text()
    assert '96.61%' in page.locator('#inspectBody').inner_text()
    assert page.locator('.accuracy tbody tr').count() == 10
    front = '.accuracy tbody tr:first-child'
    assert '60.08%' in page.locator(front).inner_text()
    snap('workspace-quality')
    hit('#drawerCopy')
    page.wait_for_function("document.querySelector('#drawerCopy').textContent.includes('Copied')")
    assert page.evaluate('navigator.clipboard.readText()') == page.url
    page.reload()
    ready()
    assert page.locator('.accuracy').is_visible()
    page.set_viewport_size(dict(width=320,height=660))
    assert page.locator('#inspector').evaluate('(el)=>el.scrollWidth<=el.clientWidth')
    snap('workspace-quality-320')
    page.set_viewport_size(dict(width=775,height=923))
    hit('#inspectBody button:text-is("Compare outlines before and after")')
    assert state()['mode'] == 'errors' and state()['step'] == '2' and state()['before'] == '1'
    page.wait_for_function("document.querySelectorAll('#pair canvas.difference[data-ready]').length===2")
    snap('workspace-conflict')
    page.go_back()
    ready()
    assert state()['panel'] == 'quality' and page.locator('.accuracy').is_visible()
    hit('.bands button:nth-child(3)')
    assert '99.09%' in page.locator(front).inner_text()
    hit('.bands button:first-child')
    hit(front + ' td:last-child button')
    assert state()['err'] == 'normal' and state()['band'] == '0'
    assert page.locator('#resultPane canvas.difference[data-ready]').is_visible()
    assert page.locator('#threshold button[aria-pressed=true]').inner_text() == '5°'
    choose('#focusPicker','Head')
    assert 'Head · 42.29%' in page.locator('#resultInfo').inner_text()
    snap('workspace-head-error')
    hit('#markHere')
    page.locator('#resultPane figure').click(position={'x':155, 'y':248})
    ready()
    reason = page.locator('#guideLine').inner_text()
    assert reason.startswith('Mark · Depth') and 'Normal' in reason, reason
    page.locator('#observation').fill('Compare eyelid relief with the target')
    page.locator('#observation').blur()
    page.reload()
    ready()
    assert page.locator('#guideLine').inner_text() == reason
    page.wait_for_function("document.querySelector('#trace').textContent==='Added in step 1'")
    snap('workspace-probe')
    hit('#detailsOpen')
    assert 'Compare eyelid relief with the target' in page.locator('#inspectBody').inner_text()
    assert '10–25°' in page.locator('#inspectBody').inner_text()
    hit('#inspector button.icon')
    hit('#removeNote')
    assert state()['pin'] == '1'
    choose('#cameraPicker','Follow each step')
    hit('#detailsOpen')
    assert '84,136' in page.locator('#inspectBody').inner_text()
    assert state()['panel'] == 'details'
    snap('workspace-head-score')
    page.reload()
    ready()
    assert page.locator('#inspector').is_visible()
    hit('#inspectBody button:text-is("Depth errors")')
    assert state()['err'] == 'depth'
    assert 'Head · 43.39%' in page.locator('#resultInfo').inner_text()
    hit('#threshold button:last-child')
    assert 'band' not in state()
    page.reload()
    ready()
    assert state()['err'] == 'depth' and state()['qa'] == quality['quality']
    hit('#fit')
    assert 'Frame · 99.09%' in page.locator('#resultInfo').inner_text()
    step(2)
    hit('#leftModes [data-kind=before]')
    assert page.locator('#pair .difference[data-ready]:visible').count() == 2
    assert '76.56%' in page.locator('#imageInfo').inner_text()
    snap('workspace-depth-change')
    hit('#area')
    hit('#inspectBody button:text-is("Inspect low rear")')
    assert state()['step'] == '10' and state()['region'] == 'head'
    assert state()['page'] == 'inputs' and 'qa' not in state()
    resolution()
    snap('workspace-missing-chin')
    page.goto(START)
    ready()
    # Both earlier and incoming cameras must be inspectable on every step.
    for n in range(2,11):
        step(n)
        if n != 3:
            assert state()['v'] == str(n-1)
        assert page.locator('#stageName').is_visible()
        if n == 2:
            hit('#added')
            snap('workspace-new')
            choose('#focusPicker','Head')
            resolution()
            snap('workspace-original')
            hit('#leftModes [data-kind=before]')
            snap('workspace-before')
            hit('#leftModes [data-kind=source]')
            hit('#added')
            choose('#cameraPicker','Front Locked')
            assert state()['region'] == 'head'
            resolution()
            hit('#fit')
        elif n == 3:
            assert state()['pin'] == '1'
            assert state()['v'] == '0'
            assert page.locator('#desk').get_attribute('data-camera') == 'Front'
            snap('workspace-pinned')
            choose('#cameraPicker','Follow each step')
        assert page.locator('#desk').get_attribute('data-step') == str(n)
    assert page.locator('#nextStep').is_disabled()
    snap('workspace-low')
    step(2)
    hit('#leftModes [data-kind=depth]')
    hit('#rightModes [data-kind=normal]')
    assert state()['source'] == 'depth' and state()['mode'] == 'normal'
    snap('workspace-maps')
    hit('#leftModes [data-kind=normal]')
    snap('workspace-normals')
    page.go_back()
    ready()
    assert state()['source'] == 'depth'
    page.go_forward()
    ready()
    assert state()['source'] == 'normal'
    for key, mode in [('d','depth'),('n','normal'),('c','clay')]:
        page.keyboard.press(key)
        ready()
        assert state().get('mode','clay') == mode
        assert state().get('source','source') == ('source' if key == 'c' else mode)
    hit('#detailsOpen')
    assert '89,413' in page.locator('#inspectBody').inner_text()
    snap('workspace-details')
    hit('#inspectBody button:text-is("Outline errors")')
    page.locator('#pair .difference[data-ready]').wait_for()
    snap('workspace-errors')
    hit('#otherModes')
    hit('#picks button:has-text("Support")')
    snap('workspace-support')
    hit('#otherModes')
    hit('#picks button:has-text("Triangles")')
    hit('#lighting')
    page.get_by_role('slider').press('ArrowRight')
    page.keyboard.press('Escape')
    page.wait_for_function("new URLSearchParams(location.search).get('light')==='36'")
    hit('#rightModes [data-kind=clay]')
    move('inputs')
    hit('#film button:nth-child(1)')
    hit('#rightModes [data-kind=normal]')
    choose('#focusPicker','Head')
    resolution()
    hit('#prediction')
    assert state()['raw'] == '1'
    assert page.locator('#prediction').get_attribute('aria-pressed') == 'true'
    assert page.locator('#modelDisplay').is_visible()
    assert page.locator('#otherImage').evaluate('el=>el.naturalWidth') == 682
    snap('workspace-prediction')
    hit('#localMap')
    assert state()['crop'] == '1' and 'raw' not in state()
    assert page.locator('#otherImage').evaluate('el=>[el.naturalWidth,el.naturalHeight]') == [768,1024]
    snap('workspace-crop')
    hit('#conflict')
    assert state()['conflict'] == '1' and state()['qa'] == quality['quality']
    assert page.locator('#resultInfo').inner_text() == '44.85% conflict'
    assert page.locator('#modelDisplay').is_hidden()
    snap('workspace-conflict-head')
    hit('#detailsOpen')
    assert '351,830' in page.locator('#inspectBody').inner_text()
    assert '4.34%' in page.locator('#inspectBody').inner_text()
    snap('workspace-conflict-scores')
    page.reload()
    ready()
    assert page.locator('#inspector').is_visible()
    hit('#inspector button.icon')
    hit('#nextStep')
    assert state()['conflict'] == '1' and state()['region'] == 'head'
    hit('#backStep')
    hit('#localMap')
    assert 'conflict' not in state() and 'qa' not in state()
    move('sculpt')
    hit('#leftModes [data-kind=normal]')
    hit('#rightModes [data-kind=normal]')
    assert page.locator('#referencePane #modelDisplay').is_visible()
    assert '23.35%' in page.locator('#resultInfo').inner_text()
    assert 'Relative depth' not in page.locator('#fieldLegend').inner_text()
    snap('workspace-crop-sculpt')
    page.keyboard.press('c')
    ready()
    move('inputs')
    hit('#fitInput')
    assert page.locator('#modelDisplay').is_hidden()
    assert 'raw' not in state()
    assert page.locator('#otherImage').evaluate('el=>el.naturalWidth') == 1364
    snap('workspace-processed')
    hit('#nextStep')
    assert state()['region'] == 'head'
    resolution()
    snap('workspace-follow')
    hit('#fit')
    hit('#film button:nth-child(3)')
    hit('#rightModes [data-kind=normal]')
    snap('workspace-reference')
    hit('#rightModes [data-kind=mask]')
    move('sculpt')
    assert state()['step'] == '3' and state()['v'] == '2'
    step(10)
    move('checks')
    assert page.locator('#film button').count() == 4
    for i in [1,3,4,2]:
        hit(f'#film button:nth-child({i})')
        assert state()['v'] == str(9+i)
    snap('workspace-check')
    choose('#focusPicker','Hand on right')
    resolution()
    snap('workspace-check-hand')
    hit('#actual')
    page.wait_for_function("Math.abs(document.querySelector('#photo').getBoundingClientRect().width-5632)<1")
    hit('#fit')
    move('sculpt')
    step(2)
    choose('#focusPicker','Head')
    resolution()
    hit('#added')
    choose('#cameraPicker','Left 45° Locked')
    step(10)
    hit('#markHere')
    page.locator('#resultPane figure').click(position={'x':280, 'y':219})
    page.wait_for_function("document.querySelector('#trace').textContent.startsWith('Added in step')")
    print('Marked triangle',page.locator('#trace').inner_text(),flush=True)
    assert page.locator('#trace').inner_text().startswith('Added in step 2')
    page.locator('#observation').fill('Rough edge above the ear')
    page.locator('#hypothesis').fill('Check the join & lighting.')
    page.locator('#hypothesis').blur()
    snap('workspace-trace')
    hit('#trace')
    assert state()['step'] == '2' and state()['v'] == '1'
    assert state()['changes'] == state()['pin'] == '1'
    before = point()
    assert before[0][2] == before[1][2] == 'block'
    # Write only to the isolated headless test browser's clipboard.
    hit('#copy')
    page.wait_for_function("document.querySelector('#copy').textContent.includes('Copied')")
    saved = page.evaluate('navigator.clipboard.readText()')
    assert saved == page.url
    page.context.close()
    page = open_page(saved)
    ready()
    resolution()
    page.wait_for_function("document.querySelector('#trace').textContent==='Added in step 2'")
    assert page.url == saved
    assert page.locator('#observation').input_value() == 'Rough edge above the ear'
    assert page.locator('#hypothesis').input_value() == 'Check the join & lighting.'
    assert before == point(), (before, point(), saved)
    snap('workspace-issue')
    hit('#removeNote')
    assert 'mx' not in state()
    page.keyboard.press('b')
    ready()
    assert state()['before'] == '1'
    page.keyboard.press('b')
    ready()
    page.keyboard.press('f')
    ready()
    assert 'z' not in state()
    # Reflow without widening the page or changing the saved stage.
    for w,h in [(1380,945),(1060,670),(760,720),(660,810),(540,830),(390,844),(320,620)]:
        page.set_viewport_size(dict(width=w,height=h))
        ready()
        assert page.locator('header').evaluate('(h)=>h.scrollWidth<=h.clientWidth+1'), w
        assert page.locator('#rail').evaluate('(h)=>h.scrollWidth<=h.clientWidth+1'), w
        if w in {1380,390,320}:
            snap('workspace-'+str(w))
    page.set_viewport_size(dict(width=775,height=923))
    hit('#help')
    snap('workspace-help')
    page.keyboard.press('Escape')
    hit('#project')
    snap('workspace-library')
    hit('#archive summary')
    page.locator('#subjects a').first.wait_for()
    snap('workspace-archive')
    page.locator('#searchStudies').fill('gatehouse')
    links = page.locator('#subjects a:visible').all_text_contents()
    assert links and all('gatehouse' in label.lower() for label in links)
    page.locator('#searchStudies').fill('no matching trial')
    assert page.locator('#subjects p').is_visible()
    page.locator('#searchStudies').clear()
    page.locator('#searchStudies').blur()
    page.keyboard.press('Escape')
    hit('#detailsOpen')
    page.locator('#inspectBody a:text-is("Study report")').click()
    direct = page.locator('#orbit .orbit-title nav a:text-is("Review sculpt steps ↗")')
    direct.wait_for()
    assert state()['orbit'] == pin and state()['shot'] == '2'
    direct.click()
    ready()
    assert state()['walk'] == pin and state()['step'] == '2'
    hit('#detailsOpen')
    page.locator('#inspectBody a:text-is("Compare side by side")').click()
    page.wait_for_selector('main:not([hidden])')
    assert state()['b'] == page.locator('#b').input_value()
    page.locator('#commits button').nth(2).click()
    page.wait_for_selector('main:not([hidden])')
    assert state()['v'] == '2'
    page.locator('#backToWork').click()
    ready()
    assert state()['walk'] == pin and state()['step'] == '3'
    hit('#detailsOpen')
    page.locator('#inspectBody a:text-is("Reference inspector")').click()
    page.locator('#backToSculpt[href*="walk="]').wait_for()
    assert state()['u'] == state()['v'] == 'R 45'
    page.locator('#openLibrary').click()
    page.locator('#studyLibrary[open]').wait_for()
    assert page.locator('#workLinks a:text-is("Orla · View count")').count() == 1
    page.keyboard.press('Escape')
    page.locator('#backToSculpt').click()
    ready()
    assert state()['walk'] == pin and state()['step'] == '3'
    page.context.close()
    assert not errors, errors
    (output/'workspace.json').write_text(json.dumps(captures, indent=2)+'\n')
    print('Verified', len(captures), 'views and a fresh copy-link restore')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser')
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser,args=['--enable-unsafe-swiftshader'])
        try:
            inspect(browser, args.out)
        finally:
            browser.close()
