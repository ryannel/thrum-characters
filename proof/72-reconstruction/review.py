"""Visual checks against the actual local Studio viewer, including pose and lighting."""
from io import BytesIO
from pathlib import Path
import argparse
import json
from PIL import Image,ImageChops
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/'.cache/reconstruction72'


def check(page,name,quick):
    folder=CACHE/name/'review'
    folder.mkdir(exist_ok=True)
    def click(label):
        page.get_by_role('button',name=label,exact=True).click()
    def wait():
        page.wait_for_function('window.review?.ready || !document.querySelector("#error").hidden',timeout=30000)
        if page.locator('#error').is_visible():
            raise ValueError(page.locator('#error').inner_text())
    def frame(path):
        image=Image.open(BytesIO(page.locator('canvas').screenshot())).convert('RGB')
        image.save(folder/(path+'.jpg'),quality=97,subsampling=0)
        if image.getextrema()[0][1]<116:
            raise ValueError('Blank image '+path)
        return image
    def select(key):
        page.select_option('#motion',key)
    def profile_samples():
        click('Mouth')
        # Use the same public pose resolver as both Studio and the mesh checks.
        for side in (-1,1):
            for key in ['jaw','A','full','laugh','stretch','rest']:
                page.evaluate("""async ([side,key])=>{
                    const {studyPoses}=await import('./web/poses.js')
                    const {studio}=window.review
                    studio.skinView({angle:side*90,height:.122,offset:[0,-.071,-.011]})
                    studio.apply(studyPoses[key]||{},null,1,0)
                    studio.render()
                }""",[side,key])
                frame(('right-' if side<0 else 'left-')+key)
        select('Rest')
        click('Front')
    click(name.title())
    wait()
    click('Portrait')
    wait()
    select('Rest')
    click('Studio')
    click('Front')
    print(page.evaluate('window.review.key'),flush=True)
    page.screenshot(path=str(folder/'desktop.jpg'),quality=93)
    front=frame('front')
    click('Unlit')
    unlit=frame('flat')
    assert ImageChops.difference(unlit,front).getbbox()
    click('Studio')
    click('45°')
    frame('three')
    click('90°')
    frame('side')
    click('Face')
    frame('face')
    select('Smile')
    frame('smile')
    select('Blink')
    frame('blink')
    select('Speech')
    frame('speech')
    select('Rest')
    click('Compare capture')
    wait()
    page.wait_for_function('document.querySelector("figure img").naturalWidth>1000')
    page.locator('#frames').screenshot(path=str(folder/'match.jpg'),quality=95)
    click('Compare capture')
    click('Sculpt')
    wait()
    frame('sculpt')
    click('Previous')
    wait()
    frame('previous')
    click('Portrait')
    wait()
    if not quick:
        profile_samples()
        for shot in ['Above','Below','270°','315°','135°','Back','225°','Eyes','Mouth']:
            click(shot)
            frame(shot.lower().replace('°',''))
        click('Front')
        for label in ['Clay','Normals','Depth','Wire','Studio']:
            click(label)
            frame(label.lower())
        for pose in ['Soft','Stretch','Compress','Laugh','Pucker','Frown','Surprise']:
            select(pose)
            frame(pose.lower())
        select('Rest')
        click('Play')
        page.wait_for_function('document.querySelector("#time").value>0')
        click('Pause')
        select('Rest')
    print(name,'viewer checked',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+',choices=['orla','arun'])
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--port',type=int,default=5200)
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1275,'height':1000})
        errors=[]
        def record(msg):
            errors.append(str(msg))
            print(str(msg)[:500],flush=True)
        page.on('pageerror',record)
        page.on('console',lambda msg: record(msg.text) if msg.type=='error' else None)
        page.on('response',lambda r: record(str(r.status)+' '+r.url) if not r.ok else None)
        page.goto(f'http://127.0.0.1:{args.port}/?test&id={args.names[0]}')
        page.wait_for_function('window.review?.ready || !document.querySelector("#error").hidden',timeout=30000)
        for name in args.names:
            check(page,name,args.quick)
        assert not errors,errors
        browser.close()


if __name__=='__main__':
    main()
