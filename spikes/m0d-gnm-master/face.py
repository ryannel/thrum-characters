from foundation import *
from probe import cuts
from body.integrity import crossings
from kinematics import rx,skin
from thrum_pipeline.verify import evaluate_deformation_gate
from testpose import rot
def relax(v,q,n=1,r=.35,sel=None):
    A=adj(q,len(v))
    A=A+A.T
    A=sparse.diags(1/np.asarray(A.sum(1)).ravel())@A
    if sel is None:sel=np.arange(len(v))
    for _ in range(n):v[sel]+=r*((A@v)[sel]-v[sel])
    return v
def prepare(debug=False):
    a=dict(np.load(CACHE/'source.npz'))
    b=np.load(MODEL)
    g=dict(zip(b['vertex_group_names'],b['vertex_groups']>0))
    V=a['v']*1000
    q=a['Body.q']
    v=V[:31750]
    E=b['expression_basis']*1000.
    # Rest lip separation and oral vault.
    v-=.44*E[203,:len(v)]
    sock=g['mouth_sock'][:len(v)]
    x,y,z=v.T
    v[sock,0]*=1.045
    v[sock,1]=1460+(v[sock,1]-1460)*1.13
    v[sock,2]-=smooth(113,64,z[sock])*3
    for side,s in [('Left',1),('Right',-1)]:
        c=np.array([30.6*s,1531.55,102.4])
        a['bind'][6+(s<0),:3,3]=c/1000
        for k in ('Eye','Cornea'):
            ids=a[k+side+'.ids']
            p=V[ids]
            V[ids]=(p-[30.3*s,1532.7,101])*[.84,.79,.78]+c
            if k=='Eye':
                radius=norm((V[ids]-c)[:,:2])
                V[ids,2]+=1.33*np.maximum(0,1-(radius/4.85)**2)**1.5
        sel=g['eye_sockets'][:len(v)]&(s*x>0)
        u=v[sel]-[30.6*s,1531.55,112.3]
        d=unit(u)
        o=np.array([0,0,9.9])
        h=d@o
        r=np.sqrt(13.45**2-o@o+h*h)-h
        v[sel]+=d*np.maximum(0,r-norm(u))[:,None]
        relax(v,q,3,.32,sel)
        for _ in range(4):
            relax(v,q,2,.4,sel)
            d=v[sel]-c
            v[sel]=c+unit(d)*np.maximum(13.45,norm(d))[:,None]
    for k in ('UpperTeethGums','LowerTeethGums','Tongue'):
        ids=a[k+'.ids']
        p=V[ids]
        f=a[k+'.q']
        if k=='Tongue':
            p=(p-[0,1456,86])*[.56,.54,.56]+[0,1459,89]
            relax(p,f,15,.55)
        else:
            p=(p-[0,1460,97])*[.74,.72,.69]+[0,1461.1 if k.startswith('Upper') else 1459,98 if k.startswith('Upper') else 95]
            relax(p,f,3,.25)
        V[ids]=p
    a['v']=V/1000.
    return a
def view(a):
    parts={}
    for k in SCHEMA['parts']:
        v=a['v'][a[k+'.ids']]
        t=tri(a[k+'.q'])
        x,y,z=v[t].transpose(1,0,2)
        print(k,'min cross',norm(np.cross(y-x,z-x)).min()*1e6)
        parts[k]=v,t
    cuts(parts)
if __name__=='__main__':view(prepare())

def rigged(a):
    b=np.load(MODEL)
    g=dict(zip(b['vertex_group_names'],b['vertex_groups']>0))
    V=a['v']
    v=V[:31750]
    x,y,z=v.T
    q=a['Body.q']
    w=a['w']
    weights=smooth(1.48,1.441,y)*smooth(.025,.083,z)*smooth(.068,.042,abs(x))*smooth(1.38,1.425,y)
    sock=g['mouth_sock'][:len(v)]
    weights[sock]=smooth(1.469,1.452,y[sock])
    for key,h in [('lower_lip',.95),('upper_lip',.02)]:weights[g[key][:len(v)]]=h
    A=adj(q,len(v))
    A=sparse.diags(1/np.asarray(A.sum(1)).ravel())@A
    for _ in range(10):weights=.92*(A@weights)+.08*weights
    weights*=smooth(.85,1,w[:len(v),5])
    weights[weights<.001]=0
    j=a['bind'][88,:3,3]
    R=rx(6.7)
    moved=(v-j)@R.T+j-v
    # Invert blended jaw transform on the desired jaw-open field.
    E=b['expression_basis']
    target=weights[:,None]*moved-.35*E[203,:len(v)]
    for _ in range(6):target=.55*target+.45*(A@target)
    from body.differential import gradient_operator
    from scipy.sparse.linalg import splu
    t=tri(q)
    ids,u=np.unique(t[(v[t,1].mean(1)>1.39)&(v[t,1].mean(1)<1.53)],return_inverse=True)
    u=u.reshape(-1,3)
    G,size=gradient_operator(v[ids],u)
    mass=np.bincount(u.ravel(),weights=(size/3).repeat(3))
    L=G.T@sparse.diags(size.repeat(2))@G
    target[ids]=splu((sparse.diags(mass)+.003**2*L).tocsc()).solve(mass[:,None]*target[ids])
    back=G.T@sparse.diags(size.repeat(2))
    solve=splu((L+sparse.diags(mass/.01**2)).tocsc())
    for _ in range(45):
        H=(G@(v[ids]+target[ids])).reshape(-1,2,3)
        U,S,Vt=np.linalg.svd(H,full_matrices=False)
        D=(U*(S.clip(.57,1.58)-S)[:,None,:])@Vt
        target[ids]+=solve.solve(back@D.reshape(-1,3))
    M=np.eye(3)+weights[:,None,None]*(R-np.eye(3))
    d=np.linalg.solve(M,(target-weights[:,None]*moved)[...,None])[...,0]
    w[:len(v),5]-=weights
    w[:len(v),88]=weights
    smile=np.exp(-((abs(x)-.025)/.022)**2-((y-1.46)/.024)**2)*smooth(.075,.118,z)
    grin=smile[:,None]*np.column_stack([.004*np.tanh(x/.02),.005+0*x,-.003+0*x])
    roundlip=np.exp(-(x/.029)**2-((y-1.46)/.019)**2)*smooth(.103,.125,z)
    pout=roundlip[:,None]*np.column_stack([-.14*x,0*x,.004+0*x])
    shapes=np.stack([d,grin,pout])
    shapes[:,(y<1.407)|(y>1.515)]=0
    shapes[:,sock,1]*=1.
    shapes[norm(shapes)<.000001]=0
    a['Body.shapes']=shapes
    for k,joint in [('LowerTeethGums',88),('UpperTeethGums',5),('EyeLeft',6),('EyeRight',7),('CorneaLeft',6),('CorneaRight',7),('Tongue',88)]:
        ids=a[k+'.ids']
        w[ids]=0;w[ids,joint]=1
    a['w']=reduce(V,w,a['bind'][:,:3,3])
    return a
def jaw(T,a,amount):
    j=a['bind'][88,:3,3]
    B=np.eye(4);B[:3,:3]=rx(6.7*amount)
    B[:3,3]=j-B[:3,:3]@j
    T[88]=T[5]@B
def test(a):
    for amt in [(0,0,0),(.3,0,0),(.6,0,0),(1,0,0),(0,1,0),(.55,0,1)]:
        T=np.tile(np.eye(4),(89,1,1))
        jaw(T,a,amt[0])
        parts={}
        for k in SCHEMA['parts']:
            v=a['v'][a[k+'.ids']]
            w=a['w'][a[k+'.ids']]
            t=tri(a[k+'.q'])
            p=skin(v+(np.einsum('i,ijk->jk',amt,a['Body.shapes']) if k=='Body' else 0),w,T)
            if k=='Body':
                result=evaluate_deformation_gate(v,p,t,region='face',stage='post_corrective',local_rotations=rot(w,T,t))
                print(amt,result.reasons,result.max_stretch,result.min_stretch)
            parts[k]=p,t
        cuts(parts)
def save(a):
    np.savez(CACHE/'anatomy.npz',**a)
    np.savez(CACHE/'cage.npz',v=a['v'][:31750],w=a['w'][:31750],q=a['Body.q'],t=tri(a['Body.q']),uv=a['Body.uv'])
if __name__=='__main__':
    a=rigged(prepare())
    test(a);save(a)
