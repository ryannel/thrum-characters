"""Plan by default. Generate dense fields only from the original unguided sheet."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from banana import perception, sha, MODEL
from extract import DEPTH, NORMAL
from capture_set import roster

SIDES = ('west','back','east')
PROMPT = {'depth':DEPTH, 'normal':NORMAL}

def verify(d):
    def check(stem,refs):
        rec = json.loads((d/(stem+'.json')).read_text())
        if rec['inputs'] != {p.name:sha(p) for p in refs} or rec['sha256'] != sha(d/(stem+'.png')):
            raise ValueError(f'Bad source or conditioning for {d.name}/{stem}')
    check('front',[d/'concept.png'])
    for k in ('views','normal','depth','mask'):
        check(k,[d/'front.png'])
    check('hair/views',[d/'concept.png'])
    for k in ('face',*SIDES):
        for kind in PROMPT:
            check(f'hair/{k}-{kind}',[d/f'hair/{k}.png'])
    for k in ('front','concept','face'):
        if sha(d/(k+('.jpg' if k=='face' else '.png'))) != json.loads((d/(k+'.points.json')).read_text())['sha256']:
            raise ValueError('Stale points '+k)

def split(d):
    im = Image.open(d/'views.png').convert('RGB')
    w,h = im.size
    density = (np.array(im).min(-1)<228).sum(0)
    cuts = [0]
    for k in [1,2,3]:
        ix = np.arange(int((k-.15)*w/4),int((k+.15)*w/4))
        gap = ix[density[ix]<=3]
        if len(gap)==0:
            raise ValueError('Unclear sheet boundary')
        cuts.append(int(np.median(gap)))
    cuts.append(w)
    for k,left,right in zip(('face',*SIDES),cuts,cuts[1:]):
        if right-left>h:
            raise ValueError('Expected tall portraits')
        tile = Image.new('RGB',(h,h),'white')
        tile.paste(im.crop((left,0,right,h)),((h-right+left)//2,0))
        yield k,tile.resize((2048,2048),Image.Resampling.LANCZOS)

def cached(path,ref):
    if not path.exists():
        return False
    r = json.loads(path.with_suffix('.json').read_text())
    if r['inputs']!={ref.name:sha(ref)} or sha(path)!=r['sha256'] or Image.open(path).size!=(2048,2048):
        raise ValueError('Unaligned or stale field '+str(path))
    return True

def prepare(name):
    d = ROOT/'sources'/name
    verify(d)
    folder = ROOT/'sources'/name/'direct-fields'
    folder.mkdir(exist_ok=True)
    missing = []
    for side,im in split(d):
        target = folder/(side+'.png')
        if not target.exists():
            im.save(target,compress_level=2)
        elif not np.array_equal(np.asarray(im),np.asarray(Image.open(target))):
            raise ValueError('Changed sheet '+name)
        if side=='face':
            continue
        for kind,prompt in PROMPT.items():
            dest=folder/f'{side}-{kind}.png'
            if not cached(dest,target):
                missing.append((dest,prompt,target))
    return missing

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--max-new',type=int,default=0)
    args=p.parse_args()
    jobs = [job for name in roster(args.names) for job in prepare(name)]
    print(MODEL,len(jobs),'missing outputs, limit',args.max_new,flush=True)
    if args.max_new<0 or (args.max_new and len(jobs)>args.max_new):
        p.error('Check the plan and the output limit')
    if args.max_new:
        for dest,prompt,ref in jobs:
            perception(dest,prompt,ref)
            if not cached(dest,ref):
                raise ValueError('Missing field')
