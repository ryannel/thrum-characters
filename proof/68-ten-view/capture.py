"""Plan a ten-view colour capture. A paid run submits exactly one request."""
import argparse
import base64
import io
import json
from pathlib import Path
import os
import sys

from PIL import Image
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from banana import MODEL, secret, sha, publish, available
from capture_set import roster


def run(name, paid, flat=False):
    base=HERE/'flat' if flat else HERE
    return request(name,base/name,(base/'prompt.txt').read_text().strip(),paid)


def references(name,guide=None,*,description_only=False,text_only=False,conditioned=None):
    if conditioned is not None and (guide is not None or description_only or text_only):
        raise ValueError('Conditioned trial requires one portrait')
    if text_only:
        if guide is not None or description_only:
            raise ValueError('Text-only capture cannot take a guide or portrait')
        return []
    if description_only:
        if guide is None:
            raise ValueError('Missing camera reference for written identity trial')
        return [guide]
    ref=ROOT/'sources'/name/'front.png'
    receipt=json.loads(ref.with_suffix('.json').read_text())
    if receipt['sha256']!=sha(ref) or receipt['inputs']!={'concept.png':sha(ref.parent/'concept.png')}:
        raise ValueError('Expected an original front capture made directly from the concept')
    if conditioned is not None:
        from turnaround.illumination import checked_conditioning
        return [checked_conditioning(conditioned,ref.parent)]
    return [ref] if guide is None else [ref,guide]


def request(name,folder,prompt,paid,guide=None,*,description_only=False,text_only=False,once=False,conditioned=None):
    """One generation. A layout guide is a separate, provenance-tracked input."""
    if conditioned is not None and not once:
        raise ValueError('Conditioned trial requires one submission')
    images=references(name,guide,description_only=description_only,text_only=text_only,conditioned=conditioned)
    dest=folder/'sheet.png'
    if dest.with_suffix('.jpg').exists():
        dest=dest.with_suffix('.jpg')
    config={'responseModalities':['IMAGE'],'imageConfig':{'aspectRatio':'21:9','imageSize':'8K'}}
    inputs={p.name:sha(p) for p in images}
    if dest.exists():
        r=json.loads(dest.with_suffix('.json').read_text())
        if (r['sha256'],r['inputs'],r['config'],r['prompt'])!=(sha(dest),inputs,config,prompt):
            raise ValueError('Existing capture differs from request. Keep it intact.')
        print('Cached',dest)
        return dest
    print(name,MODEL,config,'one colour output using',[p.name for p in images],flush=True)
    if not paid:
        return
    if os.getenv('THRUM_OFFLINE')=='1':
        raise RuntimeError('Offline')
    available()
    key=secret('GEMINI_API_KEY')
    if not key:
        raise RuntimeError('No Gemini key configured')
    parts=[]
    for p in images:
        with Image.open(p) as im:
            mime=Image.MIME[im.format]
        parts.append({'inlineData':{'mimeType':mime,'data':base64.b64encode(p.read_bytes()).decode()}})
    parts.append({'text':prompt})
    if text_only and (parts != [{'text':prompt}] or not prompt.strip()):
        raise ValueError('Text-only request must have exactly one text part')
    if text_only or once:
        # A timeout consumes the attempt. Only a verified output is replayable.
        with (folder/'sheet-submission.json').open('x') as log:
            json.dump(dict(model=MODEL,prompt=prompt,inputs=inputs,config=config),log,indent=2)
    body={'contents':[{'parts':parts}],'generationConfig':config}
    response=requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent',
        headers={'x-goog-api-key':key},json=body,timeout=(20,600),allow_redirects=False)
    if response.status_code!=200:
        raise RuntimeError(str(response.status_code)+' '+response.text[:380].replace(key,'[redacted]'))
    data=response.json()
    candidate=data['candidates'][0]
    images=[p['inlineData'] for p in candidate.get('content',{}).get('parts',[]) if 'inlineData' in p and not p.get('thought')]
    if len(images)!=1:
        raise RuntimeError('Expected one image, finish reason '+str(candidate.get('finishReason')))
    raw=base64.b64decode(images[0]['data'])
    with Image.open(io.BytesIO(raw)) as im:
        print(im.size,im.format,flush=True)
        if im.format=='JPEG':
            dest=dest.with_suffix('.jpg')
        elif im.format!='PNG':
            raise ValueError(f'Unexpected file format {im.format}')
        meta=dict(model=data.get('modelVersion',MODEL),prompt=prompt,config=config,inputs=inputs,
                  usage=data.get('usageMetadata'),citationMetadata=candidate.get('citationMetadata'))
        return publish(dest,im,meta,raw)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--flat',action='store_true',help='Use the separate unlit base-colour trial')
    parser.add_argument('--one-paid-sheet',action='store_true')
    args=parser.parse_args()
    run(roster([args.name])[0],args.one_paid_sheet,args.flat)
