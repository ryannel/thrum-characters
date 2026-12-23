"""Verify local review URLs and save unmodified browser screenshots."""
import argparse
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
from playwright.sync_api import sync_playwright


BASE = 'http://127.0.0.1:5204/'
OUT = Path(__file__).resolve().parents[2]/'.cache/body83/sequence/review'


def orbit(page,args,path):
    """Exercise the saved camera, step navigation and compact layouts."""
    page.wait_for_selector('#orbit .orbit-strip button')
    controls=page.locator('#orbit .orbit-strip button')
    if controls.count()!=10 or page.locator('#orbit .original-scores tbody tr').count()!=7:
        raise ValueError('Missing angles or closure scores')
    if page.locator('#orbit .lock-study').count():
        section=page.locator('#orbit .lock-study')
        selected=section.locator('.lock-buttons button[aria-pressed=true]')
        index=int(args.get('shot',['3'])[0])-1
        if (section.locator('tbody button').count()!=8 or selected.count()!=1 or
                section.locator('.lock-buttons button').nth(index).get_attribute('aria-pressed')!='true'):
            raise ValueError('Incomplete locked-body controls')
        original=page.url
        section.locator('tr button',has_text='Ten · profiles first').click()
        section.locator('.lock-buttons button').nth(1).click()
        href=section.locator('a',has_text='Before & after').get_attribute('href')
        state=parse_qs(urlsplit(page.url).query)
        if state['lock']!=['axis'] or state['shot']!=['2'] or 'v=1' not in href:
            raise ValueError('Cannot identify the profile lock')
        page.reload(wait_until='networkidle')
        if selected.inner_text()!='Right' or section.locator('a',has_text='Before & after').get_attribute('href')!=href:
            raise ValueError('Lost the chosen GLBs or camera after reload')
        page.goto(original,wait_until='networkidle')
    if page.locator('#orbit .shortlist').count():
        primary=page.locator('#orbit .shortlist table').first
        if primary.locator('tbody tr').count()!=4:
            raise ValueError("Missing camera finalists")
        selected=page.locator('#orbit .shortlist tr.picked button')
        if selected.inner_text()!=args.get('fitCount',['5'])[0]:
            raise ValueError("Missing selected trial")
        if 'window' in args and args['window'][0]!='body':
            if not primary.locator('caption').inner_text().lower().startswith(args['window'][0]):
                raise ValueError("Wrong scores")
        if page.locator('.foot-scores').count():
            if (page.locator('.foot-scores tbody tr').count()!=4 or
                page.locator('.shortlist a',has_text='Low source').count()!=1):
                raise ValueError("Missing foot controls")
        original=page.url
        page.locator('.orbit-switch button').nth(2).click()
        page.locator('#orbit .shortlist tbody tr button').nth(2).click()
        state=parse_qs(urlsplit(page.url).query)
        if state['fitCount']!=['6'] or state['window']!=['hands']:
            raise ValueError("Unshareable selection")
        page.reload(wait_until='networkidle')
        if selected.inner_text()!='6' or 'Hands' not in primary.locator('caption').inner_text():
            raise ValueError("Lost selection on reload")
        page.goto(original,wait_until='networkidle')
    expected=int(args.get('step',['6'])[0])
    if controls.nth(expected-1).get_attribute('aria-pressed')!='true':
        raise ValueError('Wrong restored camera')
    if not page.locator('#orbit img').evaluate_all('(imgs)=>imgs.every(i=>i.complete&&i.naturalWidth)'):
        raise ValueError('Missing camera thumbnail')
    for width in (390,834,1380):
        page.set_viewport_size(dict(width=width,height=945))
        if page.evaluate('document.documentElement.scrollWidth>window.innerWidth'):
            raise ValueError(f'Horizontal overflow at {width}')
        if width<1380:
            page.screenshot(path=path.with_stem(path.stem+'-'+str(width)),full_page=True)
    test=2 if expected!=2 else 8
    controls.nth(test-1).click()
    href=parse_qs(urlsplit(page.url).query)
    if href!=dict(args,step=[str(test)]):
        raise ValueError('Step not shareable')
    page.reload(wait_until='networkidle')
    if controls.nth(test-1).get_attribute('aria-pressed')!='true':
        raise ValueError('Step not restored after reload')
    controls.nth(expected-1).click()
    page.evaluate('window.scrollTo(0,0)')
    print(page.locator('.orbit-focus').inner_text(),flush=True)


def inspect(browser, url, path, width=1380, height=945):
    parts = urlsplit(url)
    if not url.startswith(BASE) or parts.path not in ('/sculpt/','/references/'):
        raise ValueError('Pass a local sculpt or reference URL')
    page = browser.new_page(viewport=dict(width=width,height=height))
    errors = []
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('console',lambda msg: errors.append(msg.text) if msg.type=='error' else None)
    page.route('**/*',lambda r: r.continue_() if r.request.url.startswith(BASE) else r.abort())
    page.goto(url)
    page.wait_for_load_state('networkidle')
    args = parse_qs(parts.query)
    path.parent.mkdir(parents=True,exist_ok=True)
    if page.locator('#error').is_visible():
        raise ValueError(page.locator('#error').inner_text())
    if parts.path=='/sculpt/' and ('walk' in args or page.locator('#desk').count()):
        page.locator('#desk[aria-busy=false]').wait_for(timeout=10000)
        if page.locator('#desk').get_attribute('data-step')!=args.get('step',['1'])[0]:
            raise ValueError('Wrong step')
        if page.locator('body').get_attribute('data-page')!=args.get('page',['sculpt'])[0]:
            raise ValueError('Wrong review area')
        if page.locator('#film button[aria-pressed=true]').count()!=1:
            raise ValueError('No unique selection in review strip')
        if page.locator('body').evaluate('(b)=>b.scrollWidth>window.innerWidth'):
            raise ValueError('Workspace overflows horizontally')
        if errors:
            raise ValueError([url,errors])
        page.wait_for_function("""()=>Array.from(document.querySelectorAll('#desk img')).every(
          el=>el.hidden||(!el.hasAttribute('src')&&!el.getClientRects().length)||el.complete&&el.naturalWidth)
          || document.querySelector('#error')?.offsetWidth""",timeout=15000)
        if page.locator('#error').is_visible():
            raise ValueError(page.locator('#error').inner_text())
    elif parts.path=='/sculpt/':
        for k in ('a','b'):
            if page.locator('#'+k).input_value()!=args[k][0]:
                raise ValueError('Build changed '+k)
        if page.locator('body').get_attribute('data-mode')!=args.get('mode',['clay'])[0]:
            raise ValueError('Wrong display mode')
        if page.locator('#angles button').nth(int(args.get('v',['0'])[0])).get_attribute('aria-pressed')!='true':
            raise ValueError('Wrong view')
        if not page.locator('#image').evaluate('(i)=>i.complete && i.naturalWidth'):
            raise ValueError('Missing source photograph')
        if 'errors' in args.get('mode',[]):
            page.wait_for_function("()=>document.querySelectorAll('canvas.difference[data-ready]').length===2")
        print(page.locator('#statsA').inner_text(),page.locator('#statsB').inner_text())
    elif 'orbit' in args:
        orbit(page,args,path)
    else:
        have = parse_qs(urlsplit(page.url).query)
        for k in ('a','b','keepA','keepB','mx','my','cause','note','follow'):
            if k in args and args[k]!=have.get(k):
                raise ValueError(f'Wrong reference {k} in {page.url}')
        for pair,selector in [('uv','.view'),('lr','.channel')]:
            for i,k in enumerate(pair):
                if k in args and page.locator('select'+selector).nth(i).input_value()!=args[k][0]:
                    raise ValueError(f'Wrong active control {k} in {page.url}')
        if args.get('follow')==['1'] and args.get('region')==['Hand']:
            page.get_by_role('button',name='Both · Normals',exact=True).click()
            page.wait_for_load_state('networkidle')
            for i in range(2):
                if page.locator('select.channel').nth(i).input_value()!='normal':
                    raise ValueError('Hand shortcut clipped by the torso field')
            page.screenshot(path=path.with_stem(path.stem+'-normals'))
            page.goto(url,wait_until='networkidle')
    if errors:
        raise ValueError(errors)
    page.screenshot(path=path)
    print(path,flush=True)
    page.context.close()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pairs',nargs='+',help='Name=URL')
    cli.add_argument('--browser')
    cli.add_argument('--width',type=int,default=1380)
    cli.add_argument('--height',type=int,default=945)
    args=cli.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser,args=['--enable-unsafe-swiftshader'])
        for pair in args.pairs:
            name,_,url = pair.partition('=')
            if not re.fullmatch('[a-z0-9_-]+',name):
                raise ValueError('Use a filename stem')
            inspect(browser,url,OUT/(name+'.png'),args.width,args.height)
        browser.close()
