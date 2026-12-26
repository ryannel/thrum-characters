"""Constrain the fitted GNM head and OpenXR poses against the playable shell."""
from foundation import *
from probe import cuts
from testpose import rot
from kinematics import skin,rx,ry
from thrum_pipeline.verify.geometry import evaluate_deformation_gate
from scipy.sparse.linalg import splu
from body.differential import gradient_operator

tags=['AA','OO','MM','FF','Smile','Blink','Brow']
def relax(v,q,n=1,r=.35,sel=None):
    A=adj(q,len(v))
    A=A+A.T
    A=sparse.diags(1/np.asarray(A.sum(1)).ravel())@A
    if sel is None:sel=np.arange(len(v))
    for _ in range(n):v[sel]+=r*((A@v)[sel]-v[sel])
    return v

def prepare():
    a=dict(np.load(CACHE/'stage.npz'))
    g=dict(np.load(CACHE/'groups.npz'))
    old=dict(np.load(BASELINE/'tmp/anatomy.npz'))
    V=a['v']*1000
    q=a['Body.q']
    v=V[:31750]
    x,y,z=v.T
    # Transition to the fitted Body identity below the nose and around the jaw.
    proj=np.load(HERO/'proj.npy')[:len(v)]*1000
    region=smooth(1518,1485,y)*smooth(1365,1410,y)*smooth(35,81,z)
    region*=1-.88*smooth(1483,1500,y)*smooth(36,20,abs(x))
    v+=region[:,None]*(proj-v)
    # Keep the stage fit on the face. The fitted ears fold through themselves.
    ear=smooth(63,77,abs(x))*smooth(1435,1460,y)*smooth(1560,1536,y)*smooth(73,48,z)
    ear[g['ears'][:len(v)]]=1
    relax(ear,q,10,.5)
    v+=ear[:,None]*(old['v'][:len(v)]*1000-v)
    # The standalone fit stops just below the mastoid. Fade its displacement
    # before the final shared row so the nape follows native Body curvature.
    nape=smooth(62,23,z)*smooth(1532,1485,y)*smooth(1360,1420,y)
    v+=nape[:,None]*(old['v'][:len(v)]*1000-v)
    sock=g['mouth_sock'][:len(v)]
    relax(v,q,4,.34,(abs(x)>52)&(z<56)&(y>1449)&(y<1476))
    v+=.065*a['AA.raw'][:len(v)]*1000
    ref=old['v'][:len(v)]*1000+[.3,6.,3.5]
    seal=(g['upper_lip']|g['lower_lip'])[:len(v)]
    alpha=seal*smooth(137,127,z)
    alpha[sock]=1
    v+=alpha[:,None]*(ref-v)
    # Ease the abrupt transition between oral insert clearance and fitted lips.
    weight=smooth(1440,1460,y)*smooth(1490,1476,y)*smooth(110,129,z)*smooth(43,23,abs(x))
    x+=.063*x*weight
    for side,s in [('Left',1),('Right',-1)]:
        c=np.array([30.5*s,1530.3,101.7])
        a['bind'][6+(s<0),:3,3]=c/1000
        for k in ('Eye','Cornea'):
            ids=a[k+side+'.ids']
            V[ids]=(old['v'][ids]*1000-[30.6*s,1531.55,102.4])+c
        sel=g['eye_sockets'][:len(v)]&(s*x>0)
        u=v[sel]-(c+[0,0,10.5])
        d=unit(u)
        o=np.array([0,0,10.5])
        h=d@o
        r=np.sqrt(14.55**2-o@o+h*h)-h
        v[sel]+=d*np.maximum(0,r-norm(u))[:,None]
        for _ in range(6):
            relax(v,q,2,.4,sel)
            d=v[sel]-c
            v[sel]=c+unit(d)*np.maximum(14.55+2*smooth(107,93,v[sel,2]),norm(d))[:,None]
    for k in ('UpperTeethGums','LowerTeethGums','Tongue'):
        ids=a[k+'.ids']
        V[ids]=old['v'][ids]*1000+[.3,6,3.5]
    a['w'][len(v):]=old['w'][len(v):]
    a['v']=V/1000.
    return a,g

def jaw(T,a,angles):
    for i,angle in zip((6,7,88),angles):
        j=a['bind'][i,:3,3]
        B=np.eye(4);B[:3,:3]=ry(angle[1])@rx(angle[0])
        B[:3,3]=j-B[:3,:3]@j
        T[i]=T[5]@B

def regularize(v,t,d,radius):
    idx,u=np.unique(t[(v[t,1].mean(1)>1.38)&(v[t,1].mean(1)<1.61)&(v[t,2].mean(1)>.022)],return_inverse=True)
    u=u.reshape(-1,3)
    G,size=gradient_operator(v[idx],u)
    mass=np.bincount(u.ravel(),weights=(size/3).repeat(3))
    back=G.T@sparse.diags(size.repeat(2))
    L=back@G
    x=splu((sparse.diags(mass)+radius**2*L).tocsc()).solve(mass[:,None]*d[idx])
    solve=splu((L+sparse.diags(mass/.01**2)).tocsc())
    H0=(G@v[idx]).reshape(-1,2,3)
    for _ in range(16):
        H=H0+(G@x).reshape(-1,2,3)
        dot=H@H0.transpose(0,2,1)
        eig,U=np.linalg.eigh((dot+dot.transpose(0,2,1))*.5)
        D=(U*np.maximum(0,.46-eig)[:,None,:])@U.transpose(0,2,1)@H0
        U,S,Vt=np.linalg.svd(H+D,full_matrices=False)
        D+=(U*(S.clip(.54,1.58)-S)[:,None,:])@Vt
        if abs(D).max()<.002:break
        x+=solve.solve(back@D.reshape(-1,3))
    d[idx]=x
    return d

def rigged(a,g):
    v=a['v'][:31750]
    w=a['w'][:len(v)]
    q=a['Body.q']
    x,y,z=v.T
    weights=smooth(1.492,1.454,y)*smooth(.035,.079,z)*smooth(.071,.044,abs(x))*smooth(1.387,1.423,y)
    sock=g['mouth_sock'][:len(v)]
    weights[sock]=smooth(1.478,1.461,y[sock])
    for key,h in [('lower_lip',.95),('upper_lip',.02)]:weights[g[key][:len(v)]]=h
    relax(weights,q,6,.47)
    weights*=smooth(.94,1,w[:,5])
    weights[weights<.002]=0.
    w[:,5]-=weights
    w[:,88]=weights
    a['w']=reduce(a['v'],a['w'],a['bind'][:,:3,3])
    weights=a['w'][:len(v),88]
    shapes=[]
    j=a['bind'][88,:3,3]
    amps=[.61,.67,.075,.65,.59,1.12,.84]
    a['degrees']=np.array([max(0,np.degrees(a[k+'.r'][0])*amp*.79) if k in ['AA','OO','FF'] else 0 for k,amp in zip(tags,amps)])
    for k,amp,angle in zip(tags,amps,a['degrees']):
        R=rx(angle)
        d=a[k+'.raw'][:len(v)]*amp
        if k in ['Blink','Brow']:
            d*= (smooth(1.494,1.52,y)*smooth(1.61,1.57,y)*smooth(.073,.05,abs(x))*smooth(.062,.092,z))[:,None]
        else:
            d*= (smooth(1.389,1.42,y)*smooth(1.525,1.49,y)*smooth(.077,.048,abs(x))*smooth(.035,.066,z))[:,None]
        if k in ['Blink','Brow']:
            d*=smooth(.103,.116,z)[:,None]
            if k=='Blink':
                width=smooth(.018,.006,abs(abs(x)-.031))
                lower=smooth(1.530,1.525,y)*smooth(1.503,1.524,y)
                upper=smooth(1.529,1.534,y)*smooth(1.55,1.535,y)
                d[:,1]+=width*smooth(.104,.115,z)*(.0033*lower-.0022*upper)
                d[:,2]+=width*smooth(.105,.115,z)*(.0013*lower+.0006*upper)
        else:
            d*=smooth(.084,.121,z)[:,None]
            if k=='MM':d*=smooth(.023,.011,abs(x))[:,None]
            lip=smooth(.121,.131,z)*smooth(.04,.023,abs(x))*smooth(1.444,1.46,y)*smooth(1.485,1.474,y)
            if k=='FF':
                d+=((lip*weights)[:,None]*[0,.0036,-.0048])
            if k=='OO':
                d[:,0]-=.32*x*lip
                d[:,2]+=.0022*lip
                d[:,1]+=.0013*lip*smooth(.018,.006,abs(x))*(1-2*weights)
            if k=='Smile':
                d[:,1]+=.0028*lip*smooth(.009,.025,abs(x))
            follow=weights[:,None]*((v-j)@R.T+j-v)
            d+=(follow-d)*smooth(.126,.102,z)[:,None]*sock[:,None]
        d=regularize(v,tri(q),d,.00125 if k=='Blink' else .00185)
        m=(v-j)@R.T+j-v
        M=np.eye(3)+weights[:,None,None]*(R-np.eye(3))
        d=np.linalg.solve(M,(d-weights[:,None]*m)[...,None])[...,0]
        d[norm(d)<.000001]=0
        if k=='Blink':
            d*=(.759+.163*np.exp(-.5*((abs(x)-.0308)/.0041)**2))[:,None]
        shapes.append(d)
    # Relaxed lid margin at rest, retaining the solved blink endpoint.
    v+=.155*shapes[5]
    shapes[5]*=.845
    a['Body.shapes']=np.stack(shapes)
    a['Tongue.shape']=a['Lift.d'][a['Tongue.ids']]*.398+[0,.002,.002]
    # Smooth the observed identity delta over canonical skin topology.
    # Preserve calibrated insert seats, the nape, the hair crown and the lip seal.
    diff=np.load(CACHE/'identity.npy')[:len(v)]
    relax(diff,q,8,.50)
    orbit=np.hypot(abs(x)-.0305,y-1.530)
    oral=np.hypot(x*.63,y-1.468)
    influence=smooth(1.378,1.425,y)*smooth(1.629,1.585,y)*smooth(.035,.087,z)
    influence*=smooth(.015,.031,orbit)*smooth(.019,.037,oral)
    influence[sock|g['eye_sockets'][:len(v)]]=0.
    relax(influence,q,6,.45)
    influence*=.92*smooth(.085,.062,abs(x))
    v+=influence[:,None]*diff
    print('Identity displacement mm',np.percentile(norm(influence[:,None]*diff)[influence>.1]*1000,[50,95,100]))
    return a

def test(a):
    for i,k in enumerate(['rest']+tags):
        T=np.tile(np.eye(4),(89,1,1))
        jaw(T,a,[(0,0),(0,0),(a['degrees'][i-1] if i else 0,0)])
        parts={}
        for name in SCHEMA['parts']:
            v=a['v'][a[name+'.ids']]
            w=a['w'][a[name+'.ids']]
            t=tri(a[name+'.q'])
            p=skin(v+(a['Body.shapes'][i-1] if i and name=='Body' else a['Tongue.shape'] if k=='AA' and name=='Tongue' else 0),w,T)
            if name in ['Body','Tongue']:
                r=evaluate_deformation_gate(v,p,t,region='face',stage='post_corrective',local_rotations=rot(w,T,t))
                if not r.passed or name=='Body': print(k,name,r.reasons, np.round([r.max_stretch,r.min_stretch,r.min_area_ratio,r.min_normal_dot],3),flush=True)
            parts[name]=p,t
        cuts(parts)
def save(a):
    np.savez(CACHE/'anatomy.npz',**a)
    np.savez(CACHE/'cage.npz',v=a['v'][:31750],w=a['w'][:31750],q=a['Body.q'],t=tri(a['Body.q']),uv=a['Body.uv'])
if __name__=='__main__':
    a=rigged(*prepare())
    save(a);test(a)
