"""Exercise an offline comparison page, including paired movies and seeking."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright


def verify(browser,folder,out,films_only=False):
    data=json.loads((folder/'comparison.json').read_text())
    url=(folder/'index.html').resolve().as_uri()
    page=browser.new_page(viewport=dict(width=1420,height=1000),service_workers='block')
    errors=[]
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.on('console',lambda msg:errors.append(msg.text) if msg.type=='error' else None)
    def restrict(route):
        if route.request.url.startswith(('file:','data:','blob:')):return route.continue_()
        errors.append('Unexpected external request')
        route.abort()
    page.route('http://**/*',restrict)
    page.route('https://**/*',restrict)
    def ready():
        page.wait_for_function("""()=>{
            const v=document.getElementById('film')
            return v.readyState>=2 && v.paused && !v.seeking && v.currentTime>0
        }""")
    def at(index,entry):
        page.wait_for_function("""([index,fps])=>{
          const v=document.getElementById('film')
          return v.readyState>=2 && v.paused && !v.seeking
            && Math.floor(v.currentTime*fps)===index
            && document.getElementById('scrub').valueAsNumber===index
        }""",arg=[index,entry['rate']])
        if entry.get('smile'):
            read=page.locator('#measure strong').all_text_contents()
            expected=entry['smile']
            for side,value in enumerate(expected):
                for k,s in enumerate(read):
                    actual=float(s.split(' → ')[side].split()[0])
                    if abs(actual-value['frames'][index][k])>(.0501 if k==0 else .5001):
                        raise ValueError(f'Frame {index} readout mismatch')
    def images():
        page.wait_for_function("""()=>Array.from(document.querySelectorAll('#photos img')).every(i=>i.naturalWidth>0)""")
        return page.locator('#photos img').count()
    out.mkdir(parents=True,exist_ok=True)
    records={}
    first=data[0]['name']
    page.goto(url+'#'+urlencode({'view':'Motion','c':first,'frame':18}))
    for i,person in enumerate(data):
        name=person['name']
        if not person['clips']:raise ValueError('No paired clips')
        if i:page.locator('#cast button').nth(i).click()
        ready()
        clip=person['clips'][0]
        if i==0:at(18,clip)
        else:at(19,clip)
        clips=[]
        for j,c in enumerate(person['clips']):
            file=folder/'pairs'/name/c['file']
            with file.open('rb') as src:sha=hashlib.file_digest(src,'sha256').hexdigest()
            if sha!=c['sha256']:raise ValueError('Corrupt movie')
            if j:page.locator('#clip').select_option(str(j))
            ready()
            duration=page.locator('#film').evaluate('v=>v.duration')
            if abs(duration*c['rate']-c['frames'])>.06:raise ValueError('Movie length mismatch')
            page.locator('#scrub').evaluate("e=>{e.value=18;e.dispatchEvent(new Event('input'))}")
            at(18,c)
            page.locator('#next').click()
            at(19,c)
            page.locator('#previous').click()
            at(18,c)
            if page.locator('#measure').is_visible()!=bool(c.get('smile')):raise ValueError('Wrong measurement group')
            page.locator('#speed').select_option('0.5')
            page.locator('#play').click()
            page.wait_for_function("()=>!document.querySelector('video').paused && document.querySelector('#scrub').valueAsNumber>20")
            page.locator('#play').click()
            ready()
            if i==0 and j==0:
                page.locator('#scrub').evaluate("e=>{e.value=54;e.dispatchEvent(new Event('input'))}")
                at(54,c)
                page.screenshot(path=str(out/'wide.jpg'),quality=92,full_page=True)
                page.set_viewport_size(dict(width=390,height=844))
                if page.evaluate('document.documentElement.scrollWidth>innerWidth'):raise ValueError('Narrow view overflows')
                page.screenshot(path=str(out/'narrow.jpg'),quality=92,full_page=True)
                page.set_viewport_size(dict(width=1420,height=1000))
            clips.append(dict(mode=c['mode'],file=c['file'],seconds=duration,sha256=sha,frameStep=True))
        if len(clips)>1:page.locator('#clip').select_option('0')
        ready()
        page.locator('#scrub').evaluate("e=>{e.value=19;e.dispatchEvent(new Event('input'))}")
        at(19,clip)
        if not films_only:
            for tab in ['Portrait','Bare head','Mouth']:
                page.locator('#view').get_by_role('button',name=tab,exact=True).click()
                if images()!=2 or page.locator('video').is_visible():raise ValueError('Pair comparison unavailable')
                page.locator('#layout').get_by_role('button',name='Split').click()
                if not page.locator('#divider').is_visible():raise ValueError('No split')
                page.locator('#layout').get_by_role('button',name='Pair').click()
            page.locator('#view').get_by_role('button',name='Motion').click()
            ready()
            at(19,clip)
        if errors:raise RuntimeError(errors)
        records[name]=clips
        print(name,len(clips),'movies, speed, step, readout and character switch ok',flush=True)
    page.reload()
    ready()
    at(19,clip)
    if errors:raise RuntimeError(errors)
    page.close()
    (out/'checks.json').write_text(json.dumps(dict(page=hashlib.sha256((folder/'index.html').read_bytes()).hexdigest(),
        movies=records,images=not films_only,errors=errors),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--films-only',action='store_true')
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True)
        try:verify(browser,args.folder,args.out,args.films_only)
        finally:browser.close()
