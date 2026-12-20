"""Dry run with one isolated, unfamiliar portrait. No paid calls or generated images."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from common import ROOT,CACHE,read,sha,np
from clay.registration import coordinates,template
from clay.observations import jaw_support
from turnaround.conditioning import frontal
from beard import evidence


def check(file):
    stock = ROOT/'templates/recipe.json'
    recipe = read(stock)
    with TemporaryDirectory(dir=CACHE) as tmp:
        portrait = shutil.copyfile(file, Path(tmp)/'single-photo.png')
        unused = ROOT/'sources/unlisted'
        previous = unused.stat() if unused.exists() else None
        plan = json.loads(subprocess.check_output([sys.executable,'thrum.py','depth','unlisted',
                          str(portrait),'--plan'],cwd=ROOT,env=dict(os.environ,THRUM_OFFLINE='1')))
        assert not plan['paid'] and not plan['publication'] and plan['studioJobs']==0
        assert plan['portrait']==sha(file) and plan['recipe']==sha(stock)
        assert plan['approvedReviewRequired'] and len(plan['requests'])==3
        assert [p['conditioning'] for p in plan['requests']]==['chosen portrait','approved sheet','approved sheet']
        assert all(not x['submitted'] for x in plan['requests'])
        assert (unused.stat() if unused.exists() else None)==previous
        colour,points = frontal(portrait)
        span = recipe['pupilSpanMm']
        p,_,scale = coordinates(points,span)
        weight,_ = jaw_support(evidence(colour,points))
        body = template(recipe)
        assert points.shape==(478,2) and np.isfinite(p).all() and scale>0
        assert 0<=weight<=1 and np.isfinite(body).all() and list(portrait.parent.iterdir())==[portrait]
        print('Only file in input directory',portrait.name)
        print('Portrait',plan['portrait'],'recipe',plan['recipe'])
        print('Plan',[(r['role'],r['conditioning']) for r in plan['requests']])
        print('Landmarks',len(points),'image pixels/mm',scale,'jaw confidence',weight,'template sites',len(body))
        print('No character record, paid requests, atlas, fitted result or publication')


if __name__=='__main__':
    check(ROOT/sys.argv[1])
