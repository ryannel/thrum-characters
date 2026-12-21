"""Verify local review URLs and save unmodified browser screenshots."""
import argparse
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
from playwright.sync_api import sync_playwright


BASE = 'http://127.0.0.1:5204/'
OUT = Path(__file__).resolve().parents[2]/'.cache/body83/sequence/review'


def inspect(browser, url, path):
    parts = urlsplit(url)
    if not url.startswith(BASE) or parts.path not in ('/sculpt/','/references/'):
        raise ValueError('Pass a local sculpt or reference URL')
    page = browser.new_page(viewport=dict(width=1380,height=945))
    errors = []
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('console',lambda msg: errors.append(msg.text) if msg.type=='error' else None)
    page.route('**/*',lambda r: r.continue_() if r.request.url.startswith(BASE) else r.abort())
    page.goto(url)
    page.wait_for_load_state('networkidle')
    args = parse_qs(parts.query)
    if page.locator('#error').is_visible():
        raise ValueError(page.locator('#error').inner_text())
    if parts.path=='/sculpt/':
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
    else:
        have = parse_qs(urlsplit(page.url).query)
        for k in ('a','b','keepA','keepB','mx','my','cause','note'):
            if k in args and args[k]!=have.get(k):
                raise ValueError(f'Wrong reference {k} in {page.url}')
        for pair,selector in [('uv','.view'),('lr','.channel')]:
            for i,k in enumerate(pair):
                if k in args and page.locator('select'+selector).nth(i).input_value()!=args[k][0]:
                    raise ValueError(f'Wrong active control {k} in {page.url}')
    if errors:
        raise ValueError(errors)
    path.parent.mkdir(parents=True,exist_ok=True)
    page.screenshot(path=path)
    print(path,flush=True)
    page.context.close()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pairs',nargs='+',help='Name=URL')
    cli.add_argument('--browser')
    args=cli.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser,args=['--enable-unsafe-swiftshader'])
        for pair in args.pairs:
            name,_,url = pair.partition('=')
            if not re.fullmatch('[a-z0-9_-]+',name):
                raise ValueError('Use a filename stem')
            inspect(browser,url,OUT/(name+'.png'))
        browser.close()
