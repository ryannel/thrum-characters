"""Smoke-test all five local models, the ten inspection cameras and debug views."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image
from io import BytesIO

here=Path(__file__).resolve().parent
with sync_playwright() as pw:
    chrome=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
    page=chrome.new_page(viewport={'width':1000,'height':820})
    errors=[]
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('console',lambda msg: print(msg.text[:240]) if msg.type=='error' else None)
    page.goto('http://127.0.0.1:5197/')
    page.add_style_tag(content='#status,#materials {opacity:0}')
    cast=page.locator('#cast button')
    views=page.locator('#views button')
    assert cast.count()==5 and views.count()==10
    sheet=Image.new('RGB',(1400,320))
    for i in range(5):
        b=cast.nth(i)
        name=b.inner_text()
        if i:b.click()
        page.get_by_text(name+' · MakeHuman + Nano Banana',exact=True).wait_for(timeout=15000)
        assert page.locator('#download').get_attribute('href')==name.lower()+'/head.glb'
        views.first.click()
        page.wait_for_timeout(160)
        frame=Image.open(BytesIO(page.locator('canvas').screenshot()))
        w,h=frame.size
        sheet.paste(frame.crop((w/2-h*.4375,0,w/2+h*.4375,h)).resize((280,320)),(i*280,0))
        for j in range(10):
            views.nth(j).click()
            assert views.nth(j).get_attribute('aria-pressed')=='true'
        for key in ('Clay','Hair','Lit','Hair','Colour'):
            page.get_by_role('button',name=key,exact=True).click()
        print(name,'loaded, 10 cameras, material and hair controls OK',flush=True)
    sheet.save(here/'cast.jpg',quality=96)
    assert not errors,errors
    chrome.close()
