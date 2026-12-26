from asset import *
from face import skin,rot,cuts,evaluate_deformation_gate
from body.integrity import tree
def sample():
    a=Asset()
    clips={'Arrival':[0,45,148,204,209,211,213,225,248,255,262,268,277,283,294,299,305,311,320,326,332,340,353,366,385,401,420],'Signal':[26,60,90,120]}
    for clip,frames in clips.items():
        C=a.expression(clip)
        ts=a.sequence(clip)
        for f in frames:
            T=np.linalg.inv(ts[f,5])@ts[f]
            T[:6]=np.eye(4);T[8:88]=np.eye(4)
            parts={}
            for k,m in a.parts.items():
                if k in ['Trousers','Knit','Hair']:continue
                t=m.t
                d=sum(C['Face.'+key][f]*delta for key,delta,term in a.shapes(k) if term is None)
                p=skin(m.v+d,m.w,T)
                if k=='Body':t=t[p[t,1].mean(1)>1.4]
                if k in ['Body','Brows','Lashes','Tongue']:
                    r=evaluate_deformation_gate(m.v,p,t,region='face',stage='post_corrective',local_rotations=rot(m.w,T,t))
                    if not r.passed:print(clip,f,k,r.reasons)
                if k in ['Brows','Lashes']:
                    hits=tree(p,t).overlap(tree(*parts['Body']))
                    if hits:print(clip,f,k,'hits',len(hits),np.unique([i//6 for i,j in hits])[:12])
                else:parts[k]=p,t
            print(clip,f,flush=True)
            cuts(parts)
if __name__=='__main__':sample()
