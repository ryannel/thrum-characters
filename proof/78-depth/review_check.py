"""Exercise both panels against the real loopback viewer at a split window size."""
import argparse
from inspect_viewer import sync_playwright,photo,ready,DEST,assert_projection,sha256,Image,BytesIO
from common import HERE,read,sha,save


def run(port=5202):
    origin=f'http://127.0.0.1:{port}/'
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport=dict(width=776,height=775))
        page.set_default_timeout(12000)
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith(origin) else route.abort())
        errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('console',lambda msg:errors.append(msg.text) if msg.type=='error' else None)
        page.on('response',lambda res:None if res.ok else errors.append(res.url))
        try:
            state=page.request.get(origin+'state.json').json()
            key=state['orla']['targets']['saved']['current']
            page.goto(origin+'?test&person=orla')
            def inspect(label,**kw):
                result=ready(page,kw)
                shot=DEST/('review-'+label+'.jpg')
                photo(page,shot)
                return result
            def click(selector,label,**params):
                page.locator(selector).click()
                return inspect(label,**params)
            inspect('entry',method=key,mode='clay',ref='photo')
            assert not page.locator('#archive').is_visible() and not page.locator('#build').is_visible()
            assert 'Study 75' not in page.locator('body').inner_text()
            click('[data-ref="normal"]','normal-clay',mode='clay',ref='normal')
            click('[data-mode="normal"]','normals',mode='normal',ref='normal')
            click('[data-ref="depth"]','depth-normal',mode='normal',ref='depth')
            click('[data-mode="depth"]','depth',mode='depth',ref='depth')
            click('#raw','raw',mode='depth',ref='raw')
            click('[data-mode="clay"]','raw-clay',mode='clay',ref='raw')
            click('[data-ref="photo"]','photo',mode='clay',ref='photo')
            click('#views [data-key="left"]','profile',key='left',mode='clay')
            click('#overlay','wipe',wiping=True)
            page.locator('#divider').press('ArrowRight')
            click('#overlay','paired',wiping=False)
            click('#baseline','baseline',method='legacy')
            click('#now','now',method=key)
            click('#details','metrics')
            click('#showError','error',mode='error')
            click('[data-band="fine"]','fine',mode='fine')
            for size in [(1500,942),(1000,760),(776,775),(414,880),(360,720)]:
                page.set_viewport_size(dict(width=size[0],height=size[1]))
                click('[data-mode="clay"]','clay-'+str(size[0]),mode='clay')
                click('[data-mode="error"]','error-'+str(size[0]),mode='error')
            assert not errors,errors
            print('Source, sculpt, divider, baseline, error maps and layout passed',flush=True)
        finally:
            print('Errors',errors,flush=True)
            browser.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=5202)
    run(**vars(parser.parse_args()))
