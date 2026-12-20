"""Loopback Chrome acceptance and visual review for the actual skinned file."""
from io import BytesIO
from pathlib import Path
import argparse,json
from PIL import Image,ImageChops
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent


def check(page,name,quick):
    folder=HERE/name
    def click(label):
        page.get_by_role('button',name=label,exact=True).click()
    def frame():
        a=Image.open(BytesIO(page.locator('canvas').screenshot())).convert('RGB')
        w,h=a.size
        assert a.getextrema()[0][1]>130
        return a.crop(((w-h)//2,0,(w+h)//2,h))
    def row(labels):
        a=Image.new('RGB',(442*len(labels),460))
        for i,k in enumerate(labels):
            click(k)
            im=frame().resize((460,460),Image.Resampling.LANCZOS)
            a.paste(im.crop((9,0,451,460)),(442*i,0))
        return a
    click(name.title())
    live=json.loads((folder/'live.json').read_text())
    page.get_by_text('Build '+live['sha'][:7],exact=True).wait_for(timeout=15000)
    click('Latest')
    click('Rest')
    click('Front')
    assert page.locator('#download').get_attribute('href')==name+'/clay.glb'
    if quick:
        page.screenshot(path=str(folder/'quick.png'))
        row(['Front','Bust','Body']).save(folder/'scale.jpg',quality=95)
        click('Bust')
        row(['Left','Nod','Up']).save(folder/'poses.jpg',quality=95)
        return
    click('Camera map')
    assert page.get_by_role('dialog').is_visible()
    assert page.get_by_role('img').evaluate('(img)=>img.complete && img.naturalWidth>1000')
    click('Close')
    click('Tilt')
    expected=[(k,az,0,'top') for k,az in enumerate(range(0,360,45),1)]
    expected.extend([(1,0,0,'side'),(9,0,30,'side'),(10,0,-30,'side')])
    for k,az,el,plane in expected:
        label={1:'Front',5:'Back',9:'Above',10:'Below'}.get(k,f'{az}°')
        click('Camera map')
        click(f'Camera {k} · {label} · {plane} view')
        assert not page.get_by_role('dialog').is_visible()
        for selected in ('Rest',label):
            assert page.get_by_role('button',name=selected,exact=True).get_attribute('aria-pressed')=='true'
        actual=page.locator('#azimuth').text_content()
        assert actual==f'Camera · {az}° azimuth  /  {("+" if el>0 else "")}{el}° elevation',actual
    click('Front')
    page.add_style_tag(content='#capture,#tools,#azimuth {opacity:0}')
    latest=row(['Front','45°','90°'])
    click('Previous')
    before=row(['Front','45°','90°'])
    assert ImageChops.difference(latest,before).getbbox()
    sheet=Image.new('RGB',(latest.width,latest.height*2))
    sheet.paste(before)
    sheet.paste(latest,(0,latest.height))
    sheet.save(folder/'comparison.jpg',quality=95)
    click('Compare')
    click('Front')
    page.locator('canvas').screenshot(path=str(folder/'compare.png'))
    click('Latest')
    row(['315°','270°','Back']).save(folder/'opposite.jpg',quality=95)
    row(['135°','225°','Above','Below']).save(folder/'angles.jpg',quality=95)
    row(['Front','Bust','Body']).save(folder/'scale.jpg',quality=95)
    click('Bust')
    left=row(['Left','Right','Nod'])
    right=row(['Up','Tilt','Rest'])
    assert ImageChops.difference(left,right).getbbox()
    sheet.paste(left);sheet.paste(right,(0,left.height))
    sheet.save(folder/'poses.jpg',quality=95)
    click('Face')
    frame().save(folder/'detail.jpg',quality=96)
    row(['Plain','Clay']).save(folder/'lighting.jpg',quality=95)
    click('Front')
    row(['Normals','Wire','Clay']).save(folder/'debug.jpg',quality=95)
    click('Bust')
    click('Motion')
    # Compare against Rest and make sure the mesh is actually changing.
    frames=[frame().resize((350,350)) for _ in range(4)]
    assert all(ImageChops.difference(a,b).getbbox() for a,b in zip(frames,frames[1:]))
    click('Motion')
    assert page.get_by_role('button',name='Rest',exact=True).get_attribute('aria-pressed')=='true'
    click('Front')
    print(name,live['sha'],'matched builds, rig, cameras and materials OK',flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('names',nargs='+',choices=['orla','arun'])
    args.add_argument('--quick',action='store_true')
    a=args.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1180,'height':910})
        errors=[]
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.on('console',lambda msg: errors.append(msg.text) if msg.type=='error' else None)
        page.goto('http://127.0.0.1:5199/')
        page.locator('#version').get_by_text('Build',exact=False).wait_for(timeout=18000)
        for name in a.names:
            check(page,name,a.quick)
        assert not errors,errors
        browser.close()
