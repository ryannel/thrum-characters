"""Exercise the actual loopback viewer and capture matched comparisons."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image,ImageChops
from io import BytesIO

here = Path(__file__).resolve().parent
with sync_playwright() as pw:
    chrome = pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
    page = chrome.new_page(viewport={'width':1060,'height':938})
    errors = []
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('console',lambda msg: errors.append(msg.text[:240]) if msg.type=='error' else None)
    page.goto('http://127.0.0.1:5198/')
    page.add_style_tag(content='#status,#materials {opacity:0}')
    cast = page.locator('#cast button')
    views = page.locator('#views button')
    cast.first.wait_for()
    assert cast.count()==2 and views.count()==10
    def click(label):
        page.get_by_role('button',name=label,exact=True).click()
    def frame():
        im = Image.open(BytesIO(page.locator('canvas').screenshot())).convert('RGB')
        w,h = im.size
        assert im.getextrema()[0][1]>130
        return im.crop(((w-h)//2,0,(w+h)//2,h))
    def row(seq):
        sheet = Image.new('RGB',(440*len(seq),480))
        for i,k in enumerate(seq):
            views.nth(k).click()
            f = frame().resize((480,480),Image.Resampling.LANCZOS)
            sheet.paste(f.crop((20,0,460,480)),(440*i,0))
        return sheet
    result = []
    for i in [1,0]:
        b = cast.nth(i)
        b.click()
        page.get_by_text(b.inner_text()+' · MakeHuman + Nano Banana',exact=True).wait_for(timeout=15000)
        assert page.locator('#download').get_attribute('href')==['orla','previous'][i]+'/head.glb'
        for j in range(10):
            views.nth(j).click()
            assert views.nth(j).get_attribute('aria-pressed')=='true'
        result.append(row([0,1,2]))
        if i==0:
            views.first.click()
            frame().save(here/'orla/portrait.jpg',quality=97)
            click('Hair')
            click('Colour')
            flat = row([0,7,6])
            click('Clay')
            clay = row([0,7,6])
            assert ImageChops.difference(flat,clay).getbbox()
            modes = Image.new('RGB',(1320,960))
            modes.paste(flat)
            modes.paste(clay,(0,480))
            modes.save(here/'modes.jpg',quality=94)
            click('Lit')
            click('Hair')
        print(b.inner_text(),'loaded, 10 cameras OK',flush=True)
    assert ImageChops.difference(*result).getbbox()
    sheet = Image.new('RGB',(1320,960))
    for j,f in enumerate(result):
        sheet.paste(f,(0,j*480))
    sheet.save(here/'compare.jpg',quality=95)
    assert not errors,errors
    chrome.close()
