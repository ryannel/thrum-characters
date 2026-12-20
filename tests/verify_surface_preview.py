"""Confirm that an unchanged material preview matches the published renderer.

Requires a local viewer and saved build inputs. Compare the packed map on
its own and with the colour and normal overrides. No published bytes change.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlparse
import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from check_scalp import compare
from local_assets import mount


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(first,second):
    a,b=[cv2.imread(str(path)) for path in (first,second)]
    if a is None or b is None or a.shape!=b.shape:raise ValueError('Missing or mismatched comparison frames')
    changes=np.max(cv2.absdiff(a,b),axis=-1)
    return dict(reference=digest(first),frame=digest(second),
                changedPixels=int((changes>0).sum()),peakByte=int(changes.max()))


def check(browser,url,name,temp):
    saved=ROOT/'sources'/name/'maps'
    folder=ROOT/'web/public/characters'
    public=folder/name
    meta=json.loads((public/'asset.json').read_text())
    inputs={k:digest(saved/k) for k in ('orm.png','skin.jpg','normal.jpg')}
    if inputs['skin.jpg']!=digest(public/'surfaces/combined.jpg'):
        raise ValueError(f'{name} cached skin and published skin differ')
    shape=cv2.imread(str(saved/'orm.png'),cv2.IMREAD_UNCHANGED).shape
    if meta.get('beard') and shape[-1]!=4:
        raise ValueError(f'{name} missing the photographed skin fraction')
    root=temp/'packed'/name/'maps'
    root.mkdir(exist_ok=True,parents=True)
    (root/'orm.png').write_bytes((saved/'orm.png').read_bytes())
    keys=['right10','left88','right45']
    evidence=dict(glb=digest(public/'lod0.glb'),inputs=inputs,channels=shape[-1],comparisons={})
    public_frames=temp/'as-published'
    for label,overrides in [('as-published',None),('packed-only',temp/'packed'),('all',ROOT/'sources')]:
        page=browser.new_page(viewport=dict(width=668,height=668),service_workers='block')
        errors=[]
        page.on('pageerror',lambda e: errors.append(str(e)))
        mount(page,folder)
        shots=temp/label
        compare(page,name,argparse.Namespace(url=url,out=shots,maps=overrides,
            cameras=public_frames if overrides else None,mode=['Beauty','Albedo','Tangent'],
            light=0,keys=keys,plate=144))
        page.close()
        if errors:raise RuntimeError(errors)
        if not overrides:continue
        row={}
        for path in sorted((shots/name).glob('*.png')):
            row[path.stem]=measure(public_frames/name/path.name,path)
        if len(row)!=len(keys)*3:raise ValueError('Missing preview evidence')
        evidence['comparisons'][label]=row
    return evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--url',default='http://127.0.0.1:5189/')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if urlparse(args.url).hostname not in {'localhost','127.0.0.1','::1'}:parser.error('Use a local viewer')
    from capture_set import roster
    records={}
    with sync_playwright() as pw,tempfile.TemporaryDirectory() as work:
        browser=pw.chromium.launch(channel='chrome',headless=True,
            args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in roster(args.names):
            records[name]=check(browser,args.url.rstrip('/')+'/',name,Path(work))
        browser.close()
    missed=0
    for name,evidence in records.items():
        failures={group:sum(v['changedPixels'] for v in rows.values())
                  for group,rows in evidence['comparisons'].items()}
        print(name,'channels',evidence['channels'],'changed pixels',failures,flush=True)
        missed+=sum(failures.values())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(records,indent=2)+'\n')
    if missed:raise SystemExit('Preview changed identical material inputs')


if __name__=='__main__':main()
