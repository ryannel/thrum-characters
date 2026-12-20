"""Refresh the reviews of immutable live meshes. Keep the camera and assets pinned."""
from pathlib import Path
import sys
import os
from run_pair import inputs, read, CACHE, unpack, review, save
from checkpoint import WEB, Portrait, attach
from datetime import datetime, timezone


def refresh(s, *, force=False):
    doc=read(WEB/'steps.json')
    views=read(WEB/'views.json')
    expected=doc['updated']
    if doc['sheet']!=s.raw['inputs']['sheet']:
        raise ValueError('Wrong sheet')
    for card in reversed(doc['steps']):
        if card.get('previous'):continue
        cameras=card['cameras']
        f,b=(Portrait(**cameras[k]) for k in ('front','left45'))
        for label,lens in [('front',f),('left45',b)]:
            if not force and card.get('inspections',{}).get(label,{}).get('creases'):continue
            prefix='review-'+card['key']+'-'+label
            review(s,lens,unpack(card),prefix,key=label,first=f,geo=True)
            result=read(CACHE/(prefix+'-report.json'))
            attach(s,views,card,result)
            print('reinspected',card['key'],label,result['rays']['creases']['regions']['pixels'])
    if read(WEB/'steps.json')['updated']!=expected:
        raise ValueError('A newer merge arrived during review')
    doc['updated']=datetime.now(timezone.utc).isoformat()
    dest=WEB/'inspections.next'
    save(dest,doc)
    dest.replace(WEB/'steps.json')


if __name__=='__main__':
    refresh(inputs(sys.argv[1]),force='--force' in sys.argv)

