"""Reproduce the local foot camera and lock study with saved images only."""
import argparse
import json
import subprocess
import sys
import time
import numpy as np
import h3_shortlist as shortlist
import h3_ground as ground
import h3_foot_fit
import h3_forefoot
import h3_tip
import h3_lens_review
import h3_sole_replay
from h3_closure import (HOME,HERE,OUTPUT,atomic,read,read_mesh,read_build,encode,key,
                        surface,digest)
from h3_intersections import detect
from h3_orbit_replay import bank,RUN,STUDY,URL,h3_replay

PIN=HERE/'orbit-feet.json'
AMOUNT=.75


def sensor_sets(n):
    return read(RUN/('short.json' if n==5 else 'order.json'))


def source():
    pin=read(shortlist.RESULT)['report']
    original=read(h3_replay.verify_blob(bank.REVIEW,pin+'.json'))
    return pin,original


def fit(study,n):
    series=sensor_sets(n)
    original=study['shortlist']['trials'][str(n)]['fits']['head']['build']
    row=read_build(HOME,original)
    if row['closure']['index']!=n or [f['job'] for f in row['frames'] if f['used']]!=series['order'][:n]:
        raise ValueError('Mismatch in camera order')
    report=ground.calibration(series,n)
    camera=ground.Portrait(**report[str(AMOUNT)]['cameras'][0])
    controls=dict(original=original)
    for k,j in [('coarse',0),('fine',1)]:
        options=dict(calibrate=True,step=.0035,blur=.004)
        if j:options['levels']=j
        controls[k]=h3_foot_fit.build(series,original,**options)
    if n==5:
        controls['align']=h3_forefoot.build(controls['fine'],camera,iterations=0)
    else:
        controls['strong']=h3_foot_fit.build(series,original,calibrate=True,step=.0035,
                                             blur=.004,levels=1,amount=1.)
    controls['toes']=h3_forefoot.build(controls['fine'],camera)
    controls['tips']=h3_tip.build(controls['toes'],camera)
    print("Matched evaluation on unused photographs",n,flush=True)
    scores=h3_lens_review.inspect(series,list(controls.values()),AMOUNT)
    native=h3_forefoot.compare(list(controls.values()),camera)
    table={}
    for name,k in controls.items():
        fit=read_build(HOME,k)
        mesh=read_mesh(HOME,fit)
        table[name]=dict(token=k,native=native[k],support=h3_foot_fit.support(mesh.xyz),
                         lost=fit['diagnostic']['changed']['Front']['lost'],**scores[k])
    return dict(models=table,cameras=report)


def build(pin,study):
    data=dict(parent=pin,amount=AMOUNT,options={})
    for n in ('5','6'):
        data['options'][n]=fit(study,int(n))
    low=data['options']['6']['models']['toes']['alias']
    for n,r in data['options'].items():
        toe=r['models']['toes']
        args=(toe['token'],toe['alias'],low,r['cameras'][str(AMOUNT)]['points'])
        r['sole']=h3_sole_replay.revise(*args)
        if n=='5':
            r['taper']=h3_sole_replay.revise(*args,constrained=False,counts=(2,5))
    return data


def verify(data,pin,study):
    if data['parent']!=pin or set(data['options'])!={'5','6'} or data['amount']!=AMOUNT:
        raise ValueError('Unrecognized foot study')
    for num,r in data['options'].items():
        n=int(num)
        expected=study['shortlist']['trials'][num]['fits']['head']['build']
        table=r['models']
        if table['original']['token']!=expected:
            raise ValueError('Wrong shortlist parent')
        base=read_build(HOME,expected)
        initial=read_mesh(HOME,base)
        frames=None
        for name,c in table.items():
            src=read_build(HOME,c['token'])
            lens=read_build(HOME,c['alias'])
            mesh=read_mesh(HOME,lens)
            if frames is None:
                frames=lens['frames']
            if (lens['frames']!=frames or src['frames']!=base['frames'] or
                    lens['trial']!=c['token'] or src['glb']!=lens['glb'] or
                    c['support']!=h3_foot_fit.support(mesh.xyz)):
                raise ValueError('Wrong camera or source mesh')
            if not np.array_equal(initial.xyz[initial.xyz[:,1]>-.53],mesh.xyz[mesh.xyz[:,1]>-.53]):
                raise ValueError('Changed body outside lower leg')
            if detect(mesh.xyz,mesh.faces)[0] or not surface.topology(mesh.xyz,mesh.faces)['closed']:
                raise ValueError('Broken closed control '+name)
        toe=table['toes']
        before=read_mesh(HOME,read_build(HOME,toe['token']))
        sensors=h3_sole_replay.cameras(base,read_build(HOME,toe['alias']),n)
        proof=h3_sole_replay.witness(before,sensors)[0]
        for mode in ('sole','taper'):
            if mode not in r:continue
            summary=r[mode]
            if summary['proof']!=proof or summary['source']!=toe['token']:
                raise ValueError('Wrong visibility proof')
            for k,trial in summary['results'].items():
                row=read_build(HOME,trial['alias'])
                after=read_mesh(HOME,row)
                changes=int(np.sum(np.any(before.xyz!=after.xyz,axis=1)))
                if (not np.array_equal(before.faces,after.faces) or changes!=trial['moved'] or
                        detect(after.xyz,after.faces)[0] or row['settings']['locks']!=int(k) or
                        row['frames'][n]['used']!=bool(int(k)) or row['frames'][n]['name']!='Low'):
                    raise ValueError("Wrong set of protected views")
                selected=sensors[:2*int(k)]
                observed=h3_sole_replay.witness(after,selected)[0]
                if not all(proof[a]==value for a,value in observed.items()):
                    raise ValueError('Changed earlier surface on reload')
        print(n,"inputs · checked calibrated controls and all protected pixels",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    for flag in ('check','candidate','plan'):
        mode.add_argument('--'+flag,action='store_true')
    args=cli.parse_args()
    print("Orla · offline, no network, new calls, rentals or retries",flush=True)
    if args.plan:
        print("Restore the five- and six-view parents, triangulate foot landmarks, compare lens and toe fits.")
        print("Test Low with two or all prior views fixed. Reopen GLBs and audit rays on both grids.")
        return
    start=time.perf_counter()
    if not args.check:
        try:
            pin,study=source()
            for n in ('5','6'):
                sensor_sets(int(n))
                read_mesh(HOME,read_build(HOME,study['shortlist']['trials'][n]['fits']['head']['build']))
        except (OSError,ValueError):
            subprocess.run([sys.executable,str(HERE/'h3_shortlist.py')],check=True)
    pin,study=source()
    contract=read(shortlist.CONTRACT)
    if shortlist.base.sources(contract,read(shortlist.INDEX))!=study['source']:
        raise ValueError('Source bank changed')
    if args.check:
        token=read(PIN)['report']
        frame=read(h3_replay.verify_blob(bank.REVIEW,token+'.json'))
        data=frame.pop('ground')
        if frame!=study or read(PIN)!=dict(schema=1,parent=pin,report=token):
            raise ValueError('Changed shortlist or address')
        verify(data,pin,study)
    else:
        data=build(pin,study)
        token=bank.Cache(bank.BANK,False).blob(encode(dict(study,ground=data)),'json').split('.')[0]
        result=dict(schema=1,parent=pin,report=token)
        atomic(RUN/PIN.name,(json.dumps(result,indent=2,sort_keys=True)+'\n').encode())
        if not args.candidate:
            if read(PIN)!=result:
                raise ValueError('Inspect changed proposal before replacing the pin')
            with bank.updating(bank.REVIEW/'catalog.json') as catalog:
                catalog['orla']['h3-'+STUDY]['ground']=token
    print(URL+token,flush=True)
    print('Elapsed',round(time.perf_counter()-start,1),'s',flush=True)


if __name__=='__main__':
    main()
