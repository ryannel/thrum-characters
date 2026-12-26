"""Tapered brow strokes and curved upper lashes projected onto the fitted face."""
from foundation import *
from body.integrity import tree
def hairpieces():
    a=dict(np.load(CACHE/'cage.npz'))
    v=a['v']
    t=a['t']
    obj=tree(v,t)
    rng=np.random.default_rng(744)
    for k in ['Brows','Lashes']:
        brow=k=='Brows'
        strands=[]
        for sign in (-1,1):
            for i in range(490 if brow else 92):
                u=rng.uniform(12,51) if brow else rng.uniform(21.,41.)
                x=sign*u
                if brow:
                    arc=1546+2.25*np.exp(-.5*((u-36)/9)**2)-.018*(u-31)**2-.48*sign
                    y=arc+rng.uniform(-1,1)*np.interp(u,[12,19,32,49,51],[1.6,3.2,2.6,.85,.3])
                    dx=sign*rng.uniform(2,5)*smooth(9,24,u)
                    dy=rng.uniform(1,4)-.17*(u-19)
                    width=rng.uniform(.16,.29)
                else:
                    # Scan from the open aperture upwards to the outer lid roll.
                    for y in np.arange(1529.8,1541,.08):
                        hit=obj.ray_cast((x,y,180),(0,0,-1))[0]
                        if hit and hit[2]>110.8:break
                    y+=rng.uniform(.55,.95)
                    dx=sign*(rng.uniform(.1,2.2)+.18*(u-31))
                    dy=rng.uniform(1.35,3.8)*smooth(16,26,u)
                    width=rng.uniform(.14,.27)
                path=[]
                L=rng.uniform(4.5,8)*(.48+.52*smooth(18,30,u))
                for step in np.linspace(0,1,4):
                    X=x+step*dx;Y=y+dy*step
                    hit=obj.ray_cast((X if brow else x,Y if brow else y,180),(0,0,-1))[0]
                    if not hit:break
                    Z=hit[2]+(.55+.35*np.sin(np.pi*step) if brow else .46+L*step)
                    if not brow:Y-=1.4*np.sin(np.pi*step)
                    d=unit(np.array([-dy,dx,.05]) if brow else np.array([sign,-.22,.13]))
                    path.extend([np.array([X,Y,Z])+s*d*width*(1-.86*step) for s in (-.5,.5)])
                if len(path)==8:strands.append(path)
        v=np.array(strands)/1000.
        def shape(v):
            idx=np.arange(len(v)*8).reshape(-1,4,2)
            return np.stack((idx[:,:-1,0],idx[:,:-1,1],idx[:,1:,1],idx[:,1:,0]),axis=-1).reshape(-1,4)
        q=shape(v)
        hits=np.array(obj.overlap(tree(v.reshape(-1,3),tri(q))),int).reshape(-1,2)
        v=np.delete(v,np.unique(hits[:,1]//6),axis=0)
        q=shape(v)
        v=v.reshape(-1,3)
        w=np.zeros((len(v),89),'f');w[:,5]=1
        uv=np.tile([[0,0],[1,0],[1,1],[0,1]],(len(q),1,1))
        print(k,len(v)//8)
        delta=np.load(CACHE/'anatomy.npz')['Body.shapes']
        p=v.reshape(-1,4,2,3)
        roots=p.mean(2).reshape(-1,3) if brow else p[:,0].mean(1)
        ids=np.array([obj.ray_cast((x,y,180),(0,0,-1))[2] for x,y,z in roots*1000])
        tr=t[ids]
        mat=np.concatenate((a['v'][tr,:2],np.ones((*tr.shape,1))),axis=2)
        bary=np.linalg.solve(mat.transpose(0,2,1),np.c_[roots[:,:2],np.ones(len(roots))][...,None])[...,0]
        drive=np.einsum('ij,kijh->kih',bary,delta[:,tr])
        shapes=np.repeat(drive,2 if brow else 8,axis=1)
        if not brow:
            R=Rotation.from_euler('x',36,degrees=True).as_matrix()
            shapes[5]+=(v-roots.repeat(8,axis=0))@(R-np.eye(3)).T
        shapes[norm(shapes)<.000001]=0
        np.savez(CACHE/(k.lower()+'.npz'),v=v,q=q,t=tri(q),uv=uv,w=w,shapes=shapes,tr=tr,bary=bary)
if __name__=='__main__':hairpieces()
