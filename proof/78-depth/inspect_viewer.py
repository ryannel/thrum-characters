"""Audit loopback viewers and exercise the real exported rigs in Chromium."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image,ImageChops
from playwright.sync_api import sync_playwright
from common import HERE,CACHE,BASE,read,sha,np,save

OLD = 'http://127.0.0.1:5201/'
DEST = CACHE/'browser'


def baseline(request,name):
    current = read(BASE/name/'study.json')
    assert request.get(OLD+'state.json').json()[name]==current
    files = {}
    for key,path in [('clay',name+'/clay.glb'),('actor','characters/'+name+'/lod0.glb')]:
        if not current[key]:
            continue
        file = request.get(OLD+path)
        assert file.ok and sha256(file.body()).hexdigest()==current[key]
        files[key] = current[key]
    return files


def photo(page,filename):
    page.screenshot(path=str(filename),quality=94,animations='disabled')
    print(filename.relative_to(HERE.parents[1]),sha(filename)[:14],flush=True)


def ready(page,state=None):
    page.locator('#waiting').wait_for(state='hidden',timeout=25000)
    if not page.locator('#error').is_hidden():
        raise ValueError(page.locator('#error').inner_text())
    actual = page.evaluate('window.review.state')
    assert all(actual[k]==v for k,v in (state or {}).items()),(actual,state)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth + 1')
    return actual


def assert_projection(page,view):
    w,h = view['size']
    cw,ch = page.evaluate('''() => {
        const c = document.querySelector('canvas')
        return [c.clientWidth,c.clientHeight]
    }''')
    cam = view['camera']
    x,y,z = np.array(cam['R'])@np.array([0.,-19.,20.])
    u,v = cam['offset'][:2]+np.array([x,-y])*cam['scale']
    expected = np.array([(u+.5-w/2)/cw,(h/2-v-.5)/ch])*2*min(cw/w,ch/h)
    diff = np.abs(expected-page.evaluate('window.review.check'))
    if diff.max()>1.e-6:
        raise ValueError(['Camera drift',view['key'],expected,diff])
    return float(diff.max())


def capture(page):
    image = Image.open(BytesIO(page.locator('canvas').screenshot())).convert('RGB')
    if image.getextrema()[0][1]<118:
        raise ValueError('Empty GLB render')
    return image


def inspect(page,base,name,record,*,all_assets=False):
    rec = dict(previous=baseline(page.request,name),frames={},modes=[],poses={},models={})
    print('Previous',name,rec['previous'],flush=True)
    page.goto(base+f'?test&experiments&person={name}')
    ready(page,dict(person=name,method=record['targets']['saved']['current']))
    page.locator('#baseline').click()
    ready(page,dict(person=name,method='legacy'))
    rec['boundary'] = page.evaluate('[-16, 0, 625, 1250, 12500].map(window.review.anglesAt)')
    np.testing.assert_allclose(rec['boundary'],[[0,0,0],[0,0,0],[-23,0,0],[-46,0,0],[0,0,0]],atol=1.e-12)
    photo(page,DEST/(name+'-baseline.jpg'))
    before = capture(page)
    def pick(label,value,state):
        page.get_by_label(label,exact=True).select_option(value)
        return ready(page,state)
    def camera(view):
        page.locator('#views [data-key="'+view['key']+'"]').click()
        return ready(page,dict(key=view['key']))
    def layer(mode):
        if mode in ('local','fine'):
            if page.locator('#errorModes').is_hidden():
                page.locator('#showError').click()
                ready(page,dict(mode='error'))
            page.locator('#errorModes [data-band="'+mode+'"]').click()
        else:
            page.locator('#modes [data-mode="'+mode+'"]').click()
        return ready(page,dict(mode=mode))
    for target,data in record['targets'].items():
        if target!='saved':
            pick('Evidence',target,dict(target=target))
        selected = 'ten-checked' if target=='saved' else 'direct-checked'
        pick('Sculpt',selected,dict(method=selected))
        assert page.locator('#status').inner_text()=='Experimental'
        after = capture(page)
        if not ImageChops.difference(before,after).getbbox():
            raise ValueError('Model never changed')
        rec['frames'][target] = {}
        for v in data['views']:
            which = camera(v)
            frame = capture(page)
            assert which['triangles']==data['triangles']
            diff = assert_projection(page,v)
            actual = page.locator('#within').inner_text()
            assert abs(float(actual.rstrip('%'))/100-v['methods'][selected]['depth']['within'])<.00051
            if v['restricted']:
                assert 'Geometry only' in page.locator('#sourceLabel').inner_text()
                assert page.locator('[data-ref="photo"]').is_disabled()
                assert page.locator('#photo').get_attribute('src')==v['measured']
            rec['frames'][target][v['key']] = dict(ndcMaxError=diff,
                image=sha256(frame.tobytes()).hexdigest(),display=actual)
        hashes = [k['image'] for k in rec['frames'][target].values()]
        assert len(set(hashes))==len(hashes)
        camera(data['views'][0])
        if target=='saved':
            photo(page,HERE/name/'viewer.jpg')
            page.locator('#zoom').click()
            ready(page,dict(zoom=True))
            photo(page,DEST/(name+'-detail.jpg'))
            page.locator('#reset').click()
            ready(page,dict(zoom=False))
            for p in page.locator('#pose option').all_text_contents():
                pick('Pose',p,dict(pose=p))
                frame = capture(page)
                rec['poses'][p] = sha256(frame.tobytes()).hexdigest()
            assert len(set(rec['poses'].values()))==11
            page.locator('#play').click()
            ready(page,dict(playing=True))
            a,b = capture(page),capture(page)
            assert ImageChops.difference(a,b).getbbox()
            page.locator('#play').click()
            ready(page,dict(playing=False,pose='Rest'))
            for light in ['Raking','Even','Wireframe','Studio']:
                pick('Lighting',light,{})
                capture(page)
            canvas = page.locator('canvas').bounding_box()
            x,y = canvas['x']+canvas['width']/2,canvas['y']+canvas['height']/2
            page.mouse.move(x,y)
            page.mouse.down()
            page.mouse.move(x+92,y-18,steps=6)
            page.mouse.up()
            ready(page,dict(userMoved=True))
            page.locator('#reset').click()
            ready(page,dict(userMoved=False))
            assert_projection(page,data['views'][0])
            if name=='arun':
                camera(data['views'][1])
                photo(page,DEST/(name+'-restricted.jpg'))
        for m in ['depth','local','fine','clay']:
            layer(m)
            if m!='clay':
                ok = page.evaluate('''mode => ['photo',mode==='depth'?'render':'errorMap'].every(
                  id=>{const el=document.getElementById(id);return el.complete && !el.hidden && el.naturalWidth>700})''',m)
                assert ok
                rec['modes'].append(target+' '+m)
            if m=='depth':
                photo(page,DEST/(name+'-'+target+'-depth.jpg'))
        for m in (data['methods'] if all_assets else [selected]):
            pick('Sculpt',m,dict(method=m))
            capture(page)
            rec['models'][m] = record['builds'][m]['sha256']
            if m.endswith(('-bands','-balanced','-visibility','-chords','-reserve','-hull','-mutual')):
                assert page.locator('#status').inner_text()=='Experimental'
                camera(data['views'][0])
                for mode in ('depth','error','local','fine','normal','clay'):
                    assert layer(mode)['method']==m
                    if mode not in ('clay','normal'):
                        asset={'depth':'rendered','error':'depth'}.get(mode,mode)
                        url = data['views'][0]['methods'][m]['base']+asset+'.jpg'
                        ok = page.evaluate('''([expected,id]) => {
                          const el=document.getElementById(id)
                          return el.complete && !el.hidden && el.naturalWidth>700 && new URL(el.src).pathname===expected
                        }''',[url,'render' if mode=='depth' else 'errorMap'])
                        assert ok
                    elif mode=='normal':
                        capture(page)
                print('Relief test',name,target,m,'maps and model',flush=True)
        print(name,target,len(hashes),'matched cameras',max(k['ndcMaxError'] for k in rec['frames'][target].values()),flush=True)
    return rec


def run(port,smoke=False,all_assets=False):
    base = f'http://127.0.0.1:{port}/'
    DEST.mkdir(parents=True,exist_ok=True)
    records = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport={'width':1500,'height':942})
        errors = []
        def error(text):
            print(str(text)[:250],flush=True)
            errors.append(str(text))
        page.on('pageerror',error)
        page.on('console',lambda msg: error(msg.text) if msg.type=='error' else None)
        page.on('response',lambda res: None if res.ok else error(res.url))
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith(base) else route.abort())
        for key in ['.env','sources/orla/front.png','captures/sheet.jpg','private.json']:
            assert page.request.get(base+key).status==404
        state = page.request.get(base+'state.json').json()
        from band_views import include
        from review_state import setup
        expected = read(CACHE/'index.json')
        extra = include(expected)
        maps=setup(expected)
        assert state==expected
        for url,path in maps.items():
            assert sha256(page.request.get(base+url[1:]).body()).hexdigest()==sha(path)
        print(len(maps),'lossless RGB source maps verified',flush=True)
        for (person,method),file in extra.items():
            path = state[person]['builds'][method]['url']
            assert sha256(page.request.get(base+path[1:]).body()).hexdigest()==sha(file)
        if not smoke:
            for name,data in state.items():
                records[name] = inspect(page,base,name,data,all_assets=all_assets)
        page.goto(base+'?test&experiments&person=orla&build=ten-checked')
        ready(page)
        photo(page,DEST/'desktop.jpg')
        for w,h in [(1270,755),(982,729),(780,1110),(414,880),(360,720)]:
            page.set_viewport_size(dict(width=w,height=h))
            ready(page)
            photo(page,DEST/f'layout-{w}.jpg')
        page.locator('#showError').click()
        ready(page,dict(mode='error'))
        page.locator('#errorModes [data-band="local"]').click()
        ready(page,dict(mode='local'))
        photo(page,DEST/'mobile-maps.jpg')
        page.close()
        browser.close()
        if errors:
            raise RuntimeError(errors)
    if not smoke:
        for name,value in records.items():
            save(HERE/name/'viewer.json',value)
    print('Layout, route and asset checks passed',flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--port',type=int,default=5202)
    args.add_argument('--smoke',action='store_true')
    args.add_argument('--all-assets',action='store_true')
    run(**vars(args.parse_args()))
