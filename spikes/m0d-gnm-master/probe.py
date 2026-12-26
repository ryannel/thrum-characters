from foundation import *
from body.integrity import tree,crossings
def cuts(parts,allparts=False):
    tr={k:tree(v,t) for k,(v,t) in parts.items()}
    for k,(v,t) in parts.items():
        for l,(p,u) in parts.items():
            if k>l:continue
            if k==l:
                if k=='Hair':continue
                pairs=crossings(v,t,tr[k])
            else:pairs=np.array(tr[k].overlap(tr[l]))
            if len(pairs):
                pts=v[t[pairs[:,0]]].mean(1)*1000
                print(k,l,len(pairs),pts.min(0).round(2),pts.max(0).round(2))
if __name__=='__main__':
    a=dict(np.load(CACHE/'source.npz'))
    cuts({k:(a['v'][a[k+'.ids']],tri(a[k+'.q'])) for k in SCHEMA['parts']})
    print(a['bind'][[0,4,5,6,9,10,11,56,57,58,88],:3,3])
    print(a['Body.ids'][:10], a['Body.ids'][-10:])
    b=np.load(MODEL)
    g=dict(zip(b['vertex_group_names'],b['vertex_groups']>0))
    for k in ['mouth_sock','eye_sockets','lower_lip','upper_lip','nose_region']:
        p=a['v'][g[k]]*1000
        print(k,p.min(0),p.max(0))
    for i,e in enumerate(b['expression_basis']):
        if i not in (0,1,2,200,201,202,203,204,205,206,351): continue
        print(i,[(e[g[k]].mean(0)*1000).round(2) for k in ('lower_teeth_and_gums','lower_lip','upper_lip')],(e.min(0)*1000).round(2),(e.max(0)*1000).round(2))
