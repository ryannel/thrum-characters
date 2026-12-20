"""One-shot portrait-only atlas transport. No retries, chaining or billing changes."""
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import os

from PIL import Image
import requests
from banana import MODEL, ROOT, available, publish, secret, sha

TEMPLATES = {'sheet':'head-orbit', 'depth':'head-ray-depth', 'normal':'head-ray-normal'}
FORMAT = {'type':'image', 'mime_type':'image/png', 'image_size':'8K', 'aspect_ratio':'21:9'}
CONFIG = {'responseModalities':['IMAGE'], 'imageConfig':{'aspectRatio':'21:9', 'imageSize':'8K'}}
HOST = 'https://generativelanguage.googleapis.com/v1beta/'


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def prompt(role,issues=(),*,unlit=False,wide=False,normal_control=False):
    if normal_control:
        if role!='normal' or unlit or wide or issues:
            raise ValueError('Historical control is for a normal field only')
        return (ROOT/'templates/head-normal-control.txt').read_text().strip()
    if wide:
        if role!='depth' or unlit or issues:
            raise ValueError('The expanded palette is a depth-only experiment')
        return (ROOT/'templates/head-ray-depth-wide.txt').read_text().strip()
    if unlit:
        if role!='sheet' or issues:
            raise ValueError('The unlit template is a complete colour request')
        return (ROOT/'templates/head-unlit.txt').read_text().strip()
    text = (ROOT/'templates'/(TEMPLATES[role]+'.txt')).read_text().strip()
    if not issues:
        return text
    from capture_light import RETRY
    if role!='sheet' or set(issues)-{'uneven side lighting','uneven vertical lighting',
                                     'nasal side shadow','nasal wing shadow'}:
        raise ValueError('Only recorded source-light failures can use the flat pass')
    instruction = (ROOT/'templates/head-unlit.txt').read_text().split('\n\n')[:2]
    return '\n\n'.join([*instruction,RETRY+', '.join(sorted(set(issues)))+'.',
        'In the frontal cell, sample two strips of bare skin on either side of the nasal ridge. '
        'If one side is darker than its cheek and the opposite strip, restore its colour before '
        'projecting the albedo. Keep the actual nose and skin microtexture intact.',text])


def retry(source,folder):
    """Only lighting flags pass through. The rejected image is never sent back."""
    sheet = plate(folder)
    check(sheet,'sheet',source)
    file = folder/'review.json'
    record = read(file)
    issues = sorted({flag for c in record['cells'] for flag in c['light']['flags']})
    if (not record['blocked'] or not issues or record['portrait']!=sha(source)
            or record['sha256']!=sha(sheet)):
        raise ValueError('Expected a failed lighting review of this portrait')
    return dict(issues=issues,rejectedReview=sha(file))


def plate(folder):
    files = [folder/('sheet'+ext) for ext in ('.png','.jpg') if (folder/('sheet'+ext)).exists()]
    if len(files)!=1:
        raise ValueError('Expected exactly one sheet')
    return files[0]


def check(path,role,source,*,normal_control=False):
    receipt = read(path.with_suffix('.json'))
    entry = read(path.with_name(role+'-submission.json'))
    result = read(path.with_name(role+'-outcome.json'))
    config = CONFIG if role=='sheet' else FORMAT
    target = {'prompt':prompt(role,entry.get('issues',()),unlit=entry.get('unlit',False),
                               wide=entry.get('wide',False),normal_control=normal_control),
              'inputs':{source.name:sha(source)}, 'config':config}
    if bool(entry.get('normalControl'))!=normal_control:
        raise ValueError('Historical control cannot replace an ordinary field')
    for k in ('issues','rejectedReview','approvedReview','unlit','wide','normalControl'):
        if k in entry:
            target[k] = entry[k]
    if (entry.get('model')!=MODEL or any(receipt.get(k)!=v or entry.get(k)!=v for k,v in target.items())
            or result.get('status')!='received' or result.get('sha256')!=sha(path)
            or result.get('source')!=target['inputs'][source.name] or result.get('role')!=role
            or result.get('outputs')!=1 or receipt.get('sha256')!=result['sha256']):
        raise ValueError('Different source, prompt or receipt for '+role)
    with Image.open(path) as im:
        if (any(list(im.size)!=r.get('size') or im.format!=r.get('format') for r in (receipt,result))
                or (role!='sheet' and im.format!='PNG')):
            raise ValueError('Different dimensions or encoding')
        if role!='sheet':
            with Image.open(source) as colour:
                if im.size!=colour.size:
                    raise ValueError('Map dimensions differ from reviewed colour')
        im.verify()
    return receipt


def _post(role,encoded,mime,details,key):
    headers = {'x-goog-api-key':key}
    if role=='sheet':
        image = {'inlineData':{'mimeType':mime,'data':encoded}}
        body = dict(contents=[dict(parts=[image,dict(text=details['prompt'])])],generationConfig=CONFIG)
        url = HOST+'models/'+MODEL+':generateContent'
    else:
        headers['Api-Revision'] = '2026-05-20'
        body = dict(model=MODEL,store=False,response_format=FORMAT,generation_config=dict(thinking_level='high'),
                    input=[dict(type='image',mime_type=mime,data=encoded),dict(type='text',text=details['prompt'])])
        url = HOST+'interactions'
    # Requests also uses the connection timeout while writing a request.
    # An 8K atlas encoded as JSON can be 30 MB before the response starts.
    upload = 120 if role!='sheet' and len(encoded)>16*1024*1024 else 25
    return requests.post(url,json=body,headers=headers,timeout=(upload,750),allow_redirects=False)


def submit(role,source,folder,*,paid=False,expected=None,previous=None,review=None,
           portrait=None,legacy=False,unlit=False,wide=False,normal_control=False):
    """Send exactly one image to the project's provider. Log before transport."""
    if role not in TEMPLATES:
        raise ValueError('Unknown observation role')
    data = source.read_bytes()
    digest = sha256(data).hexdigest()
    if expected is not None and digest!=expected:
        raise ValueError('Input changed before submission')
    with Image.open(BytesIO(data)) as im:
        mime = Image.MIME[im.format]
        size = im.size
        im.verify()
    dest = folder/(role+'.png')
    if role=='sheet' and dest.with_suffix('.jpg').exists():
        dest = plate(folder)
    meta = {}
    if previous is not None:
        meta = retry(source,previous)
    if unlit:
        meta['unlit'] = True
    if wide:
        meta['wide'] = True
    if normal_control:
        meta['normalControl'] = True
    if role!='sheet':
        from .admit import approved
        if not review or not portrait or approved(source.parent,portrait,review,legacy=legacy)!=source:
            raise ValueError('Expected the authorised plate before requesting fields')
        meta['approvedReview'] = review
    details = dict(model=MODEL,prompt=prompt(role,meta.get('issues',()),unlit=unlit,wide=wide,
                                            normal_control=normal_control),
                   config=CONFIG if role=='sheet' else FORMAT,
                   inputs={source.name:digest},**meta)
    if dest.exists():
        cached = check(dest,role,source,normal_control=normal_control)
        if (details['prompt']!=cached['prompt'] or
                (review is not None and cached.get('approvedReview',review)!=review)):
            raise ValueError('Different request in this capture directory')
        return dest
    if not paid:
        print(json.dumps(details,indent=2))
        return None
    if os.getenv('THRUM_OFFLINE')=='1':
        raise RuntimeError('Offline capture is missing '+role)
    if role!='sheet' and not expected:
        raise ValueError('Missing reviewed sheet hash')
    available()
    key = secret('GEMINI_API_KEY')
    if not key:
        raise RuntimeError('No Gemini credential configured')
    folder.mkdir(parents=True,exist_ok=True)
    # Exclusive creation is also a lock against simultaneous workers.
    with (folder/(role+'-submission.json')).open('x') as log:
        json.dump(details,log,indent=2)
    outcome = folder/(role+'-outcome.json')
    result = dict(status='submitted',role=role,source=digest)
    save(outcome,result)
    try:
        response = _post(role,b64encode(data).decode('ascii'),mime,details,key)
        result['http'] = response.status_code
        if response.status_code!=200:
            # Keep only a public error category. The message and payload
            # can echo user pixels, signed URLs or other private data.
            try:
                status=response.json()['error']['status']
                if status in ('INVALID_ARGUMENT','FAILED_PRECONDITION','RESOURCE_EXHAUSTED',
                              'UNAVAILABLE','DEADLINE_EXCEEDED','PERMISSION_DENIED','INTERNAL'):
                    result['category']=status
            except (TypeError,KeyError,ValueError,AttributeError):
                pass
            raise RuntimeError('Provider returned HTTP '+str(response.status_code))
        payload = response.json()
        if role=='sheet':
            candidates = payload.get('candidates',[])
            images = [p['inlineData']['data'] for c in candidates for p in c.get('content',{}).get('parts',[])
                      if 'inlineData' in p and not p.get('thought')]
            result['finish'] = [c.get('finishReason') for c in candidates]
            details['usage'] = payload.get('usageMetadata')
            details['model'] = payload.get('modelVersion',MODEL)
        else:
            images = [p['data'] for s in payload.get('steps',[]) if s['type']=='model_output'
                      for p in s.get('content',[]) if p['type']=='image']
            details['usage'] = payload.get('usage')
        result.update(outputs=len(images),usage=details['usage'])
        if len(images)!=1:
            raise ValueError('Unexpected output count')
        raw = b64decode(images[0],validate=True)
        result.update(sha256=sha256(raw).hexdigest())
        with Image.open(BytesIO(raw)) as im:
            result.update(size=im.size,format=im.format)
            if role=='sheet' and im.format=='JPEG':
                dest = dest.with_suffix('.jpg')
            elif im.format!='PNG' or (role!='sheet' and im.size!=size):
                (folder/(role+'-rejected.bin')).write_bytes(raw)
                raise ValueError('Unexpected output size or encoding')
            publish(dest,im,dict(details,format=im.format),raw)
        result['status'] = 'received'
        return dest
    except Exception as exc:
        # Never serialize raw responses, signed URLs, request bodies or secrets.
        result.update(status='failed',reason=type(exc).__name__)
        raise RuntimeError(f'{role} failed ({type(exc).__name__}, HTTP {result.get("http","unknown")}). '
                           'Inspect the attempt record before another submission.') from None
    finally:
        save(outcome,result)
