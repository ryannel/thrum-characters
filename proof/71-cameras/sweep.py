"""Stress the angular decision with deliberately shallow and steep local views."""
import argparse
import json
from collections import Counter
import numpy as np
from reference import setup,raw,ROOT,roster,VIEWS,evaluate,detect
from turnaround.check import assess

# The same offset is applied to the magnitude of the primary rotation.
# Keep the signed, secondary and roll axes in the decision.
DEVIATIONS=(-20,-15,-10,-5,0,5,10,15,20)
PANELS=(2,8,9,10)


def sweep(name,*,holdout=False,tolerance=7.5):
    dest,stamp,parts,target,span=setup(name)
    recipe=json.loads((ROOT/'sources'/name/'recipe.json').read_text())
    # Separate mixed-axis check with a different scale, opposite light,
    # and a distinct set of primary-axis errors. No changes to the decision.
    deviations=range(-18,19,6) if holdout else DEVIATIONS
    size=400 if holdout else 480
    light=(.62 if holdout else -.62,.68,.77)
    def render(yaw=0,elevation=0):
        return raw(parts,yaw,elevation,size,span,center=target,light=light)
    front=render()
    top=np.where(np.any(front!=[40,50,54],axis=2))[0].min()
    cases=[]
    for diff in deviations:
        for i in PANELS:
            angle=np.array([VIEWS[i-1].azimuth,VIEWS[i-1].elevation],int)
            angle[0]=(angle[0]+180)%360-180
            angle+=np.sign(angle)*diff
            if holdout:
                angle[angle==0]=3 if i in (2,9) else -3
            cases.append((i,diff,angle.tolist()))
    # Detect once. The estimator receives the images, never the offset values.
    detected=detect([front]+[render(*angle) for _,_,angle in cases])
    # Isolate the pose decision from upstream colour, crop and lighting checks.
    # No lateral/rear views are scored in this experiment.
    review={'cells':[dict(index=i,heads=1,clipped=False,light=dict(flags=[])) for i in range(1,11)]}
    output=[]
    groups={}
    baseline={}
    for j,diff in enumerate(deviations):
        obs=[detected[0]]+[None]*9
        subset=cases[j*4:j*4+4]
        for k,(i,_,_) in enumerate(subset):
            obs[i-1]=detected[j*4+k+1]
        rows=evaluate(obs,recipe,top)
        results=assess(rows,[front]*len(VIEWS),review,tolerance)
        nominal=assess([dict(row,sensitivityDeg=[0.,0.,0.]) for row in rows],
                       [front]*len(VIEWS),review,tolerance)
        def decision(cell):
            return 'blocked' if cell['flags'] else ('inspect' if cell['inspect'] else 'clear')
        for i,_,angle in subset:
            row=results['cells'][i-1]
            status=decision(row)
            original=decision(nominal['cells'][i-1])
            category='inTolerance' if abs(diff)<=tolerance else ('shallow' if diff<0 else 'steep')
            groups.setdefault(category,Counter())[status]+=1
            baseline.setdefault(category,Counter())[original]+=1
            output.append(dict(panel=i,actualDeg=angle+[0],offsetDeg=diff,status=status,pointOnly=original,measurement=row))
    result=dict(sha=stamp['sha'],toleranceDeg=tolerance,size=size,light=light,
                counts=groups,pointOnly=baseline,samples=output)
    path=dest/('mixed.json' if holdout else 'sweep.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(name,len(output),groups,flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('names',nargs='+')
    args.add_argument('--holdout',action='store_true')
    parsed=args.parse_args()
    for name in roster(parsed.names):
        sweep(name,holdout=parsed.holdout)
