"""Install Mara's ICT oral and eye articulation independently of the body PSD."""
import numpy as np
from foundation import CACHE, PREV, OUT, Z, NAMES, ORIGIN, from_glb, unit, norm, Rotation, smooth, dump
from playback import Playback
from trial import CHANNELS
from study import oral_seams
from score import PERFORM,REPLACE,LENGTHS
from portable_model import inverse_skin

# Rest, individual smile, gaze / full blink, mouthed 'Let me out'.
LIB=np.r_[0,1,184:245,245:366]
def cue(name,f):
    """Library plane indices. x fades from the neutral, in head space."""
    if name==PERFORM:
        if f<=42:return int(round(60*f/42))+2,1.
        if 217<=f<=235:return 63,smooth(217,235,f)
        if 236<=f<=355:return 63+f-235,1.
        if f>=356:return 1,smooth(356,388,f)*smooth(420,397,f)
    if name==REPLACE:
        if f<=12:return 2,smooth(0,12,f)
        if f<=48:return 2+round((f-12)*60/36),1.
        if f>=54:return 1,.78*smooth(54,91,f)*smooth(152,106,f)
    return 0,0.

def schedule(name):
    ii,w=zip(*(cue(name,f) for f in range(LENGTHS[name]+1)))
    return np.array(ii),np.array(w)

def rest_mix(matrix,factor):
    # Rigid interpolation about local pivots. The jaw retains its quadratic
    # anterior/inferior glide through transitions between library states.
    from kinematics import bind
    R=matrix[:,:3,:3]
    J=bind()[70:,:3,3]
    new=matrix.copy()
    new[:,:3,:3]=Rotation.from_rotvec(factor*Rotation.from_matrix(R).as_rotvec()).as_matrix()
    above=matrix[:,:3,3]+np.einsum('ijk,ik->ij',R,J)-J
    above*=factor
    above[0]*=factor
    new[:,:3,3]=J+above-np.einsum('ijk,ik->ij',new[:,:3,:3],J)
    return new

def combined(motion,name,facial):
    index,gain=schedule(name)
    local=facial['rig'][index].copy()
    for i,x in enumerate(gain):
        if x!=1:local[i]=rest_mix(local[i],x)
    return np.concatenate([motion,motion[:,5:6]@local],axis=1)

def semantic():
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(PREV/'heads/mara-ict/trial.blend'),load_ui=False,use_scripts=False)
    m=bpy.data.objects['Body'].data
    def points(k):
        x=np.empty((len(k.data),3),'f')
        k.data.foreach_get('co',x.ravel())
        return x@Z[:3,:3]
    basis=points(m.shape_keys.key_blocks[0])
    keys={k.name[6:]:points(k)-basis for k in m.shape_keys.key_blocks if k.name.startswith('Local.')}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return keys

def factor(raw,eps):
    """Low-rank interactions on top of editable semantic channels.

    Positive coefficients with a shared origin shift avoid importer-dependent
    clipping. No fitted facial component can move the lower body.
    """
    raw=raw.reshape(len(raw),-1)
    ids=np.flatnonzero(abs(raw).max(0)>5.e-8)
    if not len(ids):return [],np.empty((len(raw),0)),0.
    X=raw[:,ids]
    lam,vec=np.linalg.eigh(X@X.T)
    vec=vec[:,::-1]
    values=vec.T@X
    lo,hi=0,len(X)
    while hi>lo:
        mid=(lo+hi)//2
        e=np.max(abs(X-vec[:,:mid]@values[:mid]))
        if e<=eps:hi=mid
        else:lo=mid+1
    V=vec[:,:hi]
    low=np.minimum(0,V.min(0))
    scale=V.max(0)-low
    c=np.c_[np.ones(len(X)),(V-low)/scale]
    c[abs(X).max(1)<1.e-9]=0.
    d=np.zeros((hi+1,raw.shape[1]),'f')
    d[:,ids]=np.vstack([low@values[:hi],scale[:,None]*values[:hi]])
    err=np.max(abs(X-c@d[:,ids]))
    return d.reshape(len(d),-1,3),c,err*1000

def margin(p,keys,basis):
    """Keep the wet rims ordered at float32 precision in moving world space."""
    from scipy.spatial import cKDTree
    from ict import lip_ribbons
    # Identify both chains on the original closed-lid sample in millimetres.
    # This leaves the caruncle, iris and adjacent folds undisturbed.
    v=p.parts['Body'][0]
    pairs=cKDTree(p.data['Body'][LIB[32]]).query_pairs(.001,output_type='ndarray')
    assert len(pairs)==40 and len(np.unique(pairs))==80
    a,b=pairs.T
    sense=np.sign(v[a,2]-v[b,2])
    lid=basis[keys.index('Face.blink')]
    gap=.0000035
    lid[a,1]+=sense*gap
    lid[b,1]-=sense*gap
    # At seal the two extremal lower sites meet upper edges, including
    # those endpoints in the same 7 micrometre clearance as the centre.
    top,bottom=lip_ribbons(np.load(CACHE/'source.npz')['hq'])
    seal=basis[keys.index('Face.seal')]
    seal[top[7],1]+=gap
    seal[bottom[7],1]-=gap

def library():
    p=Playback('ict','mara')
    controls=semantic()
    _,parts=from_glb()
    a=np.load(CACHE/'cage.npz')
    score=np.load(p.folder/'mesh.npz')
    mat=score['matrices'][LIB,1:].copy()
    mat[:,:,:3,3]*=.001
    convert=Z.T.copy()
    convert[:3,3]=ORIGIN
    rig=convert@mat@np.linalg.inv(convert)
    result={'rig':rig}
    seam,tongue=oral_seams(p.parts)['Tongue']
    floor_w=parts['OralFloor'][2].copy()
    floor_w[seam]=parts['Tongue'][2][tongue]
    result['floor_w']=floor_w
    meta={}
    for part in ('Body','OralFloor','Tongue'):
        v=p.parts[part][0]*.001@Z[:3,:3]+ORIGIN
        w=score[part+'_weights']
        if part=='OralFloor':w=floor_w[:,[5,*range(70,78)]]
        d=[]
        for i,k in enumerate(LIB):
            R=np.concatenate([np.eye(4)[None],rig[i]])
            pos=p.data[part][k].astype(float)*.001@Z[:3,:3]+ORIGIN
            d.append(inverse_skin(v,w,R,pos)[0])
        d=np.array(d)
        d[[0,62,-1]]=0.   # duplicate neutral samples
        if part=='OralFloor':d[:,seam]=0
        keys=[]
        vectors=[]
        coefs=[]
        if part=='Body':
            for key,delta in controls.items():
                c=score['score'][LIB,CHANNELS.index(key)]
                if not c.any():continue
                keys.append('Face.'+key)
                d-=c[:,None,None]*delta
                vectors.append(delta)
                coefs.append(c)
            # Store contact exactly, including its non-linear tissue response.
            for tick,label in [(107,'LipContact'),(108,'LipRelease')]:
                keys.append('Face.'+label)
                vectors.append(d[tick].copy())
                coefs.append(np.eye(len(LIB))[tick])
                d[tick]=0
        errors=[]
        for take,ix,eps in [('Blink',slice(2,62),.00000040),
                            ('Voice',np.r_[1,63:len(LIB)-1],.000009 if part=='Body' else .00000012)]:
            if take=='Blink' and part!='Body':continue
            basis,C,error=factor(d[ix],eps)
            errors.append(error)
            for i,(delta,curve) in enumerate(zip(basis,C.T)):
                keys.append(f'{take}.{i:02}')
                vectors.append(delta)
                c=np.zeros(len(d))
                c[ix]=curve
                coefs.append(c)
        if not vectors:continue
        basis=np.array(vectors,dtype='f')
        if part=='Body':
            margin(p,keys,basis)
            result_v=np.zeros((len(keys),len(a['v']),3),'f')
            jj=slice(len(a['bi']),len(a['bi'])+len(a['hi']))
            result_v[:,jj]=basis[:,a['hi']]*a['head_fade'][:,None]
            basis=result_v
        meta[part]=dict(count=len(keys),keys=keys,component_error_mm=errors)
        print(part,len(keys),errors,flush=True)
        result[part+'_keys']=np.array(keys)
        result[part+'_d']=basis
        result[part+'_c']=np.array(coefs).T
    # Give both sides of the physical cut exactly the same residuals as
    # well as identical bone influences, including fractional transitions.
    tongue_d=result['Tongue_d']
    copy=np.zeros((len(tongue_d),len(floor_w),3),'f')
    copy[:,seam]=tongue_d[:,tongue]
    result['OralFloor_d']=np.concatenate([result['OralFloor_d'],copy])
    result['OralFloor_keys']=np.r_[result['OralFloor_keys'],
                                   np.array(['Seam.'+k for k in result['Tongue_keys']])]
    result['OralFloor_c']=np.c_[result['OralFloor_c'],result['Tongue_c']]
    meta['OralFloor'].update(count=len(result['OralFloor_keys']),keys=result['OralFloor_keys'],
                             tongue_attachments=len(seam))
    dump(OUT/'articulation.json',meta)
    np.savez(CACHE/'face.npz',**result)

if __name__=='__main__':library()
