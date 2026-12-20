"""Apply a detail decomposition to the solver prior only, after camera fitting."""
from dataclasses import replace
from depth.detail import decompose
from depth.palette import reliable
from depth.inspection import stats,angle
from scan import directory
from regions import areas
from run_pair import np,CACHE,save


def condition(p):
    outcome={}
    for attr,key,cam,domain,pts in [('oa','front',p.f,p.mask,p.a),('ob','left45',p.c,p.domain,p.b)]:
        src=getattr(p,attr)
        raw=np.load(directory(p.s)/(key+'-decoded.npz'))['raw']
        normal,weight=decompose(src.normal,raw,reliable(raw,src.valid),cam.scale,p.span)
        delta=angle(src.normal,normal)
        valid=src.valid&np.any(src.normal!=0,axis=2)
        outcome[key]={}
        for label,region in areas(pts,domain,cam.scale,p.span).items():
            mask=valid&region
            outcome[key][label]=dict(change=stats(delta[mask]),weight=stats(weight[mask]))
            print('detail',key,label,np.percentile(delta[mask],[50,95,99]).round(2))
        setattr(p,attr,replace(src,normal=normal))
    save(CACHE/'detail-influence.json',outcome)

