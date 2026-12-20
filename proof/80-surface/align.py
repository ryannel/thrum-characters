"""Front to oblique. Solve with landmarks only, then inspect other cues."""
from scan import *
from clay.registration import inputs as registration
from depth.paired import widths
from profiles import quantiles
from render import label,BG,MINT,ImageDraw
from dataclasses import replace
from raster import raster
from clean import ranges
from scipy.ndimage import median_filter

FIT={'outer eyes':(33,263),'inner eyes':(133,362),'pupils':(468,473),
     'mouth corners':(61,291),'inner mouth':(78,308)}
CHECK={'brow':(105,334),'upper lids':(159,386),'lower lids':(145,374),
       'lip peaks':(37,267),'chin':(152,),'nose':(1,4)}


def tracks(s,key,*,support=False):
    panels,_,_=registration(s.path)
    a,b=[(panels[k].points+.5)*4-.5 for k in ('front',key)]
    f=s.camera('front')
    o=measurement(s.native,'front',s.raw,normals=True)
    z=ranges(s,o)
    # Median over a small measured footprint, excluding gaps in the mask.
    r=round(f.scale*.02*s.fixture.span)
    def gauge(x,y):
        roi=np.s_[y-r:y+r+1,x-r:x+r+1]
        return np.median(z[roi][o.valid[roi]])
    ids=np.array(list(FIT.values()))
    d=np.array([gauge(x,y) for x,y in np.rint(a[ids].reshape(-1,2)).astype(int)]).reshape(ids.shape)
    base=s.camera(key)
    def fit(sub):
        k=ids[sub]
        params=f,a[k],b[k],d[sub],np.sign(base.R[2]@f.R[0])
        if support:
            from depth.paired import supported_turn
            c,row=supported_turn(*params,s.domain('front')[0],s.domain(key)[0])
        else:
            c,row=widths(*params)
        # Keep the depth gauge at the same physical centre as before.
        off=c.offset.copy()
        off[2]=base.offset[2]+(base.R[2]-c.R[2])@[0,0,-s.fixture.span]
        return replace(c,offset=off),row
    c,row=fit(np.ones(len(ids),bool))
    row['gauge']=d
    row['pairs']=FIT
    row['omit']={}
    for i,name in enumerate(FIT):
        cam,q=fit(np.arange(len(ids))!=i)
        row['omit'][name]=dict(yaw=q['yaw'],pitch=cam.scale,xy=cam.offset[:2])
    return a,b,c,row


def report(s,key):
    a,b,c,row=tracks(s,key)
    base=s.camera(key)
    v=s.camera('front').unproject(np.c_[a,sample(np.load(directory(s)/'c32.npy'),a)])
    row.update(original=base.record(),paired=c.record(),validation={})
    print(row)
    for name,cam in [('original',base),('paired',c)]:
        residual=(cam.project(v)[:,:2]-b)/cam.scale
        result={}
        for group,idx in {**FIT,**CHECK}.items():
            result[group]=residual[list(idx)]
        row['validation'][name]=result
        print(name,{k:np.round(np.linalg.norm(d,axis=1),2).tolist() for k,d in result.items()})
    save(OUT/(key+'-anchors.json'),row)


if __name__=='__main__':
    report(inputs(sys.argv[1]),sys.argv[2])

