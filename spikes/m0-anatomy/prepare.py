"""Extract only geometry from the pinned Blender inputs into a private, replayable bank."""
import bpy
import numpy as np
from scipy import sparse
from trial import OUT, ACTORS, pinned, dev

DEST = OUT / "inputs"

def points(array):
    v = np.empty((len(array),3),dtype='f')
    array.foreach_get("co",v.ravel())
    return v.astype(float)*1000.

def faces(m):
    m.calc_loop_triangles()
    t = np.empty((len(m.loop_triangles),3),np.int32)
    m.loop_triangles.foreach_get("vertices",t.ravel())
    if not m.uv_layers:
        return t,None
    loops = np.empty_like(t)
    m.loop_triangles.foreach_get('loops',loops.ravel())
    uv = np.empty((len(m.loops),2),np.float32)
    m.uv_layers.active.data.foreach_get("uv",uv.ravel())
    return t,uv[loops]

def load_objects(src,names):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(str(pinned(src)), link=False) as (available, dest):
        assert set(names).issubset(available.objects)
        dest.objects = names
    for o in dest.objects:
        o.animation_data_clear()
        if o.data.shape_keys:
            o.data.shape_keys.animation_data_clear()
        bpy.context.collection.objects.link(o)
    bpy.context.view_layer.update()
    return dest.objects

def eye():
    obj, = load_objects('.cache/sculpt98/library/human-base.blend',['GEO-body_female_realistic.eye.L'])
    v = points(obj.data.vertices) @ np.asarray(obj.matrix_world.to_3x3()).T
    t,uv = faces(obj.data)
    assert len(v)==546 and 23.8 < np.ptp(v,axis=0).max() < 24.2
    v -= (v.max(0)+v.min(0))/2
    v *= 24/np.ptp(v,axis=0).max()
    # Pack the globe's original UV island in a single tile.
    uv -= np.floor(uv.reshape(-1,2).min(0))
    if uv.max()>1.00001:
        uv -= uv.reshape(-1,2).min(0)
        uv /= uv.max()
    np.savez_compressed(DEST/'globe.npz',v=v,tri=t,uv=uv.clip(0,1))
    print("GEO-body_female_realistic.eye.L",len(v),len(t),np.ptp(v,axis=0),uv.min(),uv.max())

def put(out,name,v,t,mask,uv=None,**extras):
    ids,remap = np.unique(t[mask],return_inverse=True)
    out[name]=v[ids]
    out[name+'_tri']=remap.reshape(-1,3).astype('i')
    if uv is not None:
        out[name+'_uv']=uv[mask]
    for k,arr in extras.items():
        out[name+'_'+k]=arr[ids]

def landmarks(v,eye):
    # Stable anatomical material sites of HM08. Approximate tragia and TMJs.
    m = {key:v[i] for key,i in dict(glabella=220,nasion=134,pronasale=297,subnasale=343,
                   labiale_superius=455,labiale_inferius=495,pogonion=733,menton=5296,
                   left_exocanthion=6805,right_exocanthion=21,left_endocanthion=6850,
                   right_endocanthion=66,left_chelion=7192,right_chelion=432,
                   left_tragion=12008,right_tragion=5409).items()}
    m['stomion'] = (v[474]+v[493])/2
    m['vertex_crown'] = v[v[:,2].argmax()]
    for i,side in enumerate(('right','left')):
        m[side+'_eye'] = eye[i]
        m[side+'_tmj'] = m[side+'_tragion'] + np.array([(1-2*i)*13.,-11.,3.])
    return {'mark_'+k:p for k,p in m.items()}

def actor(name):
    body,g0,g1,enamel,blade = load_objects(f'.cache/diff94/{dev(name)}/take.blend',
                                          ['Body','Globe0','Globe1','Enamel','TongueBody'])
    shells = [points(o.data.shape_keys.key_blocks[0].data) for o in (g0,g1)]
    # Match the anterior pole depth when replacing the previous ellipsoids.
    eye = np.array([[(v[:,0].max()+v[:,0].min())/2,v[:,1].min()+12.,
                     (v[:,2].max()+v[:,2].min())/2] for v in shells])
    center=eye.mean(0)
    eye -= center
    bank=body.data.shape_keys.key_blocks
    for k in list(bank)[1:]:
        k.value = float(k.name in ('Profile','sealBase','Sculpt'))
    # Latest common lid correction on the same pair of cages.
    with np.load(pinned(f'.cache/lids96/{name}/correction.npz')) as lids:
        for k in lids:
            arr=bank[k].data
            p=points(arr)/1000+lids[k][:,[0,2,1]]*[1,-1,1]
            arr.foreach_set('co', np.ascontiguousarray(p,'f').ravel())
    for mod in list(body.modifiers):
        if mod.type!='SUBSURF':
            body.modifiers.remove(mod)
        else:
            mod.levels=1
    def evaluated():
        bpy.context.view_layer.update()
        return body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    mesh=evaluated()
    v=points(mesh.vertices)-center
    assert len(v)==53514 and np.all(abs(v[474]-v[493])<2)
    t,uv=faces(mesh)
    out=landmarks(v,eye)
    # Independent head trial only. Keep enough neck for under-chin silhouettes.
    keep=v[t,2].min(1)>-180
    put(out,'Body',v,t,keep,uv,src=np.arange(len(v)))
    for k in list(bank)[1:]:
        if k.value:
            continue
        k.value=1
        delta = points(evaluated().vertices)-center-v
        out['delta_'+k.name] = delta[out['Body_src']].astype('f')
        k.value=0
    e=enamel.data
    t,_=faces(e)
    q=points(e.shape_keys.key_blocks[0].data)-center
    d=points(e.shape_keys.key_blocks['jawOpen'].data)-center-q
    graph=sparse.coo_matrix((np.ones(t.size),(t.ravel(),np.roll(t,-1,1).ravel())),shape=(len(q),)*2)
    count,labels=sparse.csgraph.connected_components(graph,directed=False)
    assert count==40
    gums = np.bincount(labels)[labels]>200
    lower=(np.bincount(labels,weights=np.linalg.norm(d,axis=1))/np.bincount(labels)>.1)[labels]
    for part in ('UpperTeeth','LowerTeeth','UpperGums','LowerGums'):
        m=(lower==part.startswith('Lower'))&(gums==part.endswith('Gums'))
        assert (m[t].all(1)==m[t].any(1)).all()
        put(out,part,q,t,m[t].all(1),displacement=d)
    v=points(blade.data.shape_keys.key_blocks[0].data)-center
    tri,_=faces(blade.data)
    put(out,'Tongue',v,tri,np.ones(len(tri),bool),tip=points(blade.data.shape_keys.key_blocks['tongueTip'].data)-center-v)
    np.savez_compressed(DEST/f'{name}.npz',**out)
    print(name,out['Body'].shape,{k[5:]:p.round(2).tolist() for k,p in out.items() if k.startswith('mark_')})

if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    eye()
    for name in ACTORS:
        actor(name)
    bpy.ops.wm.read_factory_settings(use_empty=True)

