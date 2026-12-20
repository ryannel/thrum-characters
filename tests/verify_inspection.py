"""Exercise the quick inspection bar and check flat shading against a rotating key."""
import argparse,base64,io,json
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


def verify(browser,opt):
    errors=[]
    out=opt.out
    out.mkdir(exist_ok=True,parents=True)
    page=browser.new_page(viewport=dict(width=1420,height=910),device_scale_factor=1)
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('console',lambda m:errors.append(m.text[:1100]) if m.type=='error' else None)
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    url=opt.url.rstrip('/')+'/?hair=1&shot=Portrait&c='+opt.name
    page.goto(url)
    page.wait_for_function('window.ready',timeout=65000)
    page.click('#run')
    page.wait_for_timeout(450)
    has_beard=page.is_visible('#quickBeard')
    report=dict(name=opt.name,beard=has_beard,widths=[])
    for w,h in [(1420,910),(1010,780),(940,750),(851,700),(710,640),(390,844),(320,620)]:
        page.set_viewport_size(dict(width=w,height=h))
        page.wait_for_timeout(130)
        if w in [1420,390,320,940]:page.screenshot(path=out/f'{w}.jpg',quality=92)
        fit=page.evaluate("""()=>{
          const bounds=e=>e.getBoundingClientRect()
          const ui=document.querySelector('#shots'), rect=bounds(ui)
          const right=bounds(document.querySelector(window.innerWidth<=850?'#mobile':'#panel')).left
          const buttons=Array.from(ui.querySelectorAll('button,summary')).map(bounds).filter(r=>r.width)
          return [rect.left,rect.right,right,buttons.filter(b=>b.left<0||b.right>right||b.bottom>innerHeight).length]
        }""")
        report['widths'].append([w,*fit])
        print(w,fit,flush=True)
    page.set_viewport_size(dict(width=1420,height=910))
    def pressed(query):return page.get_attribute(query,'aria-pressed')=='true'
    for k in ('Flat','Clay','Normals','Beauty'):
        btn='#quickViews [data-view='+k+']'
        page.click(btn)
        assert pressed(btn)
        if k!='Flat':assert pressed('#views [data-key='+k+']')
    if has_beard:
        page.click('#quickBeard')
        assert not pressed('#quickBeard') and 'beard=0' in page.url
        page.click('#quickBeard')
        assert pressed('#quickBeard')
    page.click('#quickFibres')
    assert not page.is_checked('#hairFibres') and 'fibres=0' in page.url
    page.click('#quickFibres')
    page.click('#quickHair')
    page.wait_for_function("location.search.includes('hair=0')")
    assert not page.is_checked('#groom') and page.is_disabled('#quickFibres')
    page.click('#quickHair')
    page.wait_for_function("location.search.includes('hair=1')")
    assert page.is_checked('#groom') and not page.is_disabled('#quickFibres')
    page.click('#cameras summary')
    page.click('#presets [data-key=Profile]')
    assert 'shot=Profile' in page.url and not page.locator('#cameras').evaluate('e=>e.open')
    page.click('#cameras summary')
    page.keyboard.press('Escape')
    assert not page.locator('#cameras').evaluate('e=>e.open')
    page.click('#reset')
    assert pressed('#quickViews [data-view=Beauty]') and 'view=' not in page.url
    if page.is_enabled('#surface option[value="baseline"]'):
        page.goto(url+'&view=Flat&surface=baseline&split=1')
        page.wait_for_function('window.ready',timeout=65000)
        assert page.input_value('#surface')=='baseline'
        assert page.input_value('#rightSide')=='combined'
        assert pressed('#splitToggle') and pressed('#quickViews [data-view=Flat]')
        assert page.is_visible('#wipeTrack')
        page.screenshot(path=out/'comparison.jpg',quality=92)
        page.click('#quickViews [data-view=Clay]')
        page.wait_for_function("!location.search.includes('split=1')")
        assert not pressed('#splitToggle')
    page.goto(url+'&test=1')
    page.wait_for_function('window.ready',timeout=65000)
    page.set_viewport_size(dict(width=720,height=720))
    page.evaluate('studio.resize(0,0,720,720);studio.preset("Portrait",false);studio.drive("Smile");studio.active.hair.update(0,.42,1,false)')
    def render(mode,angle):
        data=page.evaluate("""([mode,angle])=>{
            studio.debug(mode)
            studio.light("Capture",angle)
            studio.drive("Smile")
            studio.render()
            return studio.canvas.toDataURL().split(',')[1]
        }""",[mode,angle])
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(data)))).astype('i2')
    for mode in ('Beauty','Flat'):
        delta=np.max(abs(render(mode,-70)-render(mode,70)),axis=-1)
        report[mode]=dict(changed=int((delta>1).sum()),maximum=int(delta.max()))
        print(mode,report[mode],flush=True)
    report['errors']=errors
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['Beauty']['changed']>10000 and report['Flat']['changed']==0
    assert not any(row[-1] for row in report['widths']),report['widths']
    assert not errors,errors[:1]
    page.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--url',default='http://127.0.0.1:5189/')
    p.add_argument('--out',required=True,type=Path)
    opt=p.parse_args()
    if urlparse(opt.url).hostname not in ('127.0.0.1','localhost','::1'):p.error('Local viewer required')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        try:verify(browser,opt)
        finally:browser.close()
