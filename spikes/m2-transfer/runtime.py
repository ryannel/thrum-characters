"""Read the reopened Blender master, sample both actions, emit a root-skinned GLB."""
import time, json
from types import SimpleNamespace
import bpy
import numpy as np
from foundation import CACHE, OUT, PARENT, NAMES, Z, Rotation, norm, unit, normals, sha, dump
from asset import Asset, PARTS, MASTER, RUNTIME
from master import activate
from materials import MATERIALS, material
from score import LENGTHS, PERFORM
from portable_glb import GLB
from head_build import oriented

def points(data):
    v=np.empty((len(data),3),'f')
    data.foreach_get('co',v.ravel())
    return v@Z[:3,:3]

def actual(obj,dg):
    current=obj.evaluated_get(dg)
    mat=np.array(current.matrix_world)
    assert np.max(abs(mat-np.eye(4)))<1.e-6
    return points(current.data.vertices)

def capture(a,folder=CACHE,source=MASTER):
    """Freeze actual evaluated points for independent reload and deformation tests."""
    arm=bpy.data.objects['Deform']
    obs={k:bpy.data.objects[k] for k in PARTS}
    assert len(arm.data.bones)==89 and all(b.use_deform and b.bbone_segments==1 for b in arm.data.bones)
    for i,k in enumerate(NAMES):
        b=arm.data.bones[k]
        assert (b.parent.name if b.parent else None)==(NAMES[PARENT[i]] if i else None)
    data={'bind':Z.T@np.array([arm.data.bones[k].matrix_local[:] for k in NAMES])@Z}
    for k,obj in obs.items():
        m=obj.data
        keys=m.shape_keys
        if keys is not None:
            data[k+'.names']=np.array([b.name for b in keys.key_blocks[1:]])
            assert all(c.driver.is_valid and c.driver.is_simple_expression for c in keys.animation_data.drivers)
            data[k+'.delta']=np.stack([points(b.data)-points(m.vertices) for b in keys.key_blocks[1:]]).astype('f')
        data[k+'.rest']=points(m.vertices)
        n=len(m.vertices)
        w=np.zeros((n,len(NAMES)))
        grp={g.index:NAMES.index(g.name) for g in obj.vertex_groups}
        for v in m.vertices:
            for g in v.groups:w[v.index,grp[g.group]]=g.weight
        assert np.allclose(a.parts[k].w,w,atol=2.e-7,rtol=0.)
        data[k+'.skin']=w/w.sum(1,keepdims=True)
        if k=='Body':
            assert all(len(p.vertices)==4 for p in m.polygons)
            assert n-len(m.edges)+len(m.polygons)==2
        dg=bpy.context.evaluated_depsgraph_get()
        posed=obj.evaluated_get(dg).data
        tri=np.empty((len(posed.loop_triangles),3),'i')
        posed.loop_triangles.foreach_get('vertices',tri.ravel())
        assert np.array_equal(oriented(tri),oriented(a.parts[k].t)),k
        # Compose the loop order by material IDs, keeping canonical triangle
        # rows stable for hair pins and regional verification.
        assert len(posed.uv_layers)==1
        uv=np.empty((len(posed.loops),2),'f')
        posed.uv_layers[0].data.foreach_get('uv',uv.ravel())
        lp=np.empty_like(tri)
        posed.loop_triangles.foreach_get('loops',lp.ravel())
        ref=a.parts[k].t
        def rank(t):
            order=np.argsort(t,axis=1)
            s=np.take_along_axis(t,order,axis=1)
            return np.lexsort(s.T[::-1]),order
        order,corner=rank(tri)
        ri,rc=rank(ref)
        chart=np.empty((len(tri),3,2),'f')
        chart[ri[:,None],rc[ri]]=uv[lp[order[:,None],corner[order]]]
        assert np.max(abs(a.parts[k].uv-chart))<1.e-6,k
        data[k+'.uv']=chart
    for name,end in LENGTHS.items():
        activate(name)
        span=sum(len(m.v) for m in a.parts.values())
        stream=np.lib.format.open_memmap(folder/(name+'.master.npy'),mode='w+',dtype='f',
                                         shape=(end+1,span,3))
        keys={k:[] for k,o in obs.items() if o.data.shape_keys}
        poses=[]
        start=time.monotonic()
        for f in range(end+1):
            bpy.context.scene.frame_set(f)
            dg=bpy.context.evaluated_depsgraph_get()
            live=arm.evaluated_get(dg)
            poses.append(Z.T@np.array([live.pose.bones[k].matrix[:] for k in NAMES])@Z)
            stream[f]=np.concatenate([actual(o,dg) for o in obs.values()])
            for k,vals in keys.items():
                vals.append([block.value for block in obs[k].data.shape_keys.key_blocks[1:]])
            if f%90==0:print(name,f,round(time.monotonic()-start,1),'sec',flush=True)
        stream.flush()
        data[name+'.world']=np.asarray(poses)
        for k,vals in keys.items():data[name+'.'+k]=np.array(vals)
    data['hash']=sha(source)
    np.savez(folder/'playback.npz',**data)
    return data

def mikktspace(v,t,uv):
    """Run Blender's MikkTSpace on the exact frozen triangles and their corner UVs."""
    m=bpy.data.meshes.new('Tangent evaluation')
    m.from_pydata(v.tolist(),[],t.tolist(),shade_flat=False)
    m.update()
    layer=m.uv_layers.new(name='Surface')
    layer.data.foreach_set('uv',np.asarray(uv,'f').ravel())
    m.calc_tangents(uvmap=layer.name)
    n=len(m.loops)
    T=np.empty((n,4),'f')
    tan=np.empty((n,3),'f')
    sign=np.empty(n,'f')
    normal=np.empty_like(tan)
    m.loops.foreach_get('tangent',tan.ravel())
    m.loops.foreach_get('bitangent_sign',sign)
    m.loops.foreach_get('normal',normal.ravel())
    # glTF uses the source bitangent sign after exporting 1 - V, matching
    # Blender's exporter and the glTF Mikk convention for +Y normal maps.
    T[:,:3]=tan
    T[:,3]=sign
    bpy.data.meshes.remove(m)
    if not (np.allclose(norm(tan),1,atol=1.e-4) and np.all(abs(sign)==1)
            and np.allclose(norm(normal),1,atol=1.e-4) and np.max(abs((tan*normal).sum(1)))<1e-4):
        raise ValueError(('Invalid tangent frame',norm(tan).min(),np.unique(sign),norm(normal).min(),
                          np.max(abs((tan*normal).sum(1)))))
    # UV and handedness discontinuities are true vertex splits. The custom
    # point ID survives these splits without requiring a spatial weld.
    rows=np.column_stack([t.ravel(),uv.reshape(-1,2),normal.round(6),T.round(6)])
    _,first,inv=np.unique(rows,axis=0,return_index=True,return_inverse=True)
    return t.ravel()[first],inv.reshape(-1,3),uv.reshape(-1,2)[first],normal[first],T[first]

def localpose(world):
    local=world.copy()
    local[...,1:,:,:]=np.linalg.inv(world[...,PARENT[1:],:,:])@world[...,1:,:,:]
    return local

class Writer(GLB):
    """Reuse the M0-B aligned/sparse accessors and container, replacing the payload."""
    def __init__(self,data):
        self.binary=bytearray()
        self.g=dict(asset={'version':'2.0','generator':'Thrum M2 · Blender 5.3 · MikkTSpace',
                           'copyright':'Google GNM Body v4 Apache-2.0. See NOTICE.txt.'},
                    scene=0,scenes=[{'nodes':[0]}],nodes=[],skins=[],accessors=[],bufferViews=[],
                    meshes=[],materials=[],animations=[],images=[],textures=[])
        self.nodes={}
        self.data=data
        self.curves={name:{} for name in LENGTHS}
        self.rig()
        self.materials()

    def rig(self):
        for i,m in enumerate(localpose(self.data['bind'])):
            node=dict(name=NAMES[i],translation=m[:3,3].tolist(),rotation=Rotation.from_matrix(m[:3,:3]).as_quat().tolist())
            kids=np.flatnonzero(PARENT==i)
            if len(kids):node['children']=kids.tolist()
            self.g['nodes'].append(node)
        inv=self.accessor(np.linalg.inv(self.data['bind']).transpose(0,2,1),'MAT4')
        self.g['skins']=[dict(name='Deform',joints=list(range(89)),skeleton=0,inverseBindMatrices=inv)]

    def materials(self):
        used={}
        def image(name):
            if name in used:return used[name]
            packed=bpy.data.images[name].packed_file
            assert packed
            view=self.view(np.frombuffer(packed.data,dtype='u1'))
            i=len(used)
            used[name]=i
            self.g['images'].append(dict(name=name,bufferView=view,mimeType='image/png'))
            self.g['textures'].append(dict(name=name,source=i))
            return i
        for name,d in MATERIALS.items():
            pbr=dict(baseColorFactor=[*d['color'],1.],metallicFactor=0,roughnessFactor=d['rough'])
            mat=dict(name=name,pbrMetallicRoughness=pbr,doubleSided=d.get('double',False))
            if 'base' in d:pbr['baseColorTexture']=dict(index=image(d['base']))
            if 'normal' in d:mat['normalTexture']=dict(index=image(d['normal']),scale=d['strength'])
            if 'alpha' in d:mat.update(alphaMode='MASK',alphaCutoff=d['alpha'])
            if 'packed' in d:pbr['metallicRoughnessTexture']=dict(index=image(d['packed']))
            if name in ('Skin','Iris'):
                if 'KHR_materials_specular' not in self.g.setdefault('extensionsUsed',[]):self.g['extensionsUsed'].append('KHR_materials_specular')
                mat.update(extensions=dict(KHR_materials_specular=dict(specularFactor=.54 if name=='Skin' else .68)))
            if 'opacity' in d:
                pbr['baseColorFactor'][3]=d['opacity']
                self.g.setdefault('extensionsUsed',[]).append('KHR_materials_clearcoat')
                mat.update(alphaMode='BLEND',extensions=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1.,clearcoatRoughnessFactor=.06)))
            self.g['materials'].append(mat)

    def mesh(self,k,part):
        v=self.data[k+'.rest']
        t=part.t
        w=self.data[k+'.skin']
        ids,idx,uv,n,tan=mikktspace(v,t,self.data[k+'.uv'])
        def put(x,kind='VEC3',fmt='<f4',bounds=False,sparse=False):
            return self.accessor(x,kind,fmt,34962,bounds,sparse)
        order=np.argsort(-w,axis=1,kind='stable')[:,:4]
        weight=np.take_along_axis(w,order,axis=1)
        assert np.allclose(weight.sum(1),1)
        order[weight==0]=0
        attrs=dict(POSITION=put(v[ids],bounds=True),NORMAL=put(n),TANGENT=put(tan,'VEC4'),
                   TEXCOORD_0=put(uv*[1,-1]+[0,1],'VEC2'),JOINTS_0=put(order[ids],'VEC4','u1'),
                   WEIGHTS_0=put(weight[ids],'VEC4'),_VID=put(ids,'SCALAR'),_SID=put(np.arange(len(ids)),'SCALAR'))
        if part.colors is not None:attrs['COLOR_0']=put(part.colors[ids])
        if part.pin is not None:attrs['_PIN']=put(part.pin[ids],'SCALAR')
        index=self.accessor(idx.ravel(),'SCALAR','<u4' if len(ids)>65535 else '<u2',34963)
        prim=dict(attributes=attrs,indices=index,material=list(MATERIALS).index(material(k)),mode=4)
        mesh={'name':k,'primitives':[prim]}
        self.nodes[k]=len(self.g['nodes'])
        self.g['nodes'].append(dict(name=k,mesh=len(self.g['meshes']),skin=0))
        self.g['scenes'][0]['nodes'].append(self.nodes[k])
        self.g['meshes'].append(mesh)
        targets=[]
        labels=[]
        if k+'.names' in self.data:
            curves={a:[] for a in LENGTHS}
            rest=normals(v,t)
            for i,(tag,d) in enumerate(zip(self.data[k+'.names'],self.data[k+'.delta'])):
                # The two unipolar sliders are an exact re-expression of the
                # native signed driver. Neither importer needs negative targets.
                for sign in (1,-1):
                    pulse={name:np.maximum(sign*self.data[name+'.'+k][:,i],0.) for name in LENGTHS}
                    if not any(w.max()>0. for w in pulse.values()):continue
                    assert max(w.max() for w in pulse.values())<1.00001
                    delta=d*sign
                    active=np.flatnonzero((delta!=0).any(1))
                    if not len(active):continue
                    labels.append(str(tag)+('.Minus' if sign==-1 else ''))
                    for a in LENGTHS:curves[a].append(pulse[a])
                    dn=normals(v+delta,t)-rest
                    dn[norm(dn)<1.e-6]=0.
                    targets.append(dict(POSITION=put(delta[ids],bounds=True,sparse=True),
                                        NORMAL=put(dn[ids],sparse=True)))
            if targets:
                prim['targets']=targets
                mesh['extras']={'targetNames':labels}
                mesh['weights']=[0.]*len(targets)
                for a in LENGTHS:self.curves[a][k]=np.stack(curves[a],axis=1)
        print(k,len(ids),'split vertices',len(targets),'morphs',flush=True)

    def motion(self,name):
        local=localpose(self.data[name+'.world'])
        times=self.accessor(np.arange(len(local))/60.,'SCALAR',bounds=True)
        a=dict(name=name,samplers=[],channels=[])
        def channel(i,path,values,kind):
            output=self.accessor(values,kind)
            a['channels'].append(dict(sampler=len(a['samplers']),target=dict(node=i,path=path)))
            a['samplers'].append(dict(input=times,output=output,interpolation='LINEAR'))
        for i in range(len(NAMES)):
            q=Rotation.from_matrix(local[:,i,:3,:3]).as_quat()
            q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
            channel(i,'rotation',q,'VEC4')
            channel(i,'translation',local[:,i,:3,3],'VEC3')
        for k,curve in self.curves[name].items():channel(self.nodes[k],'weights',curve.ravel(),'SCALAR')
        self.g['animations'].append(a)

def export():
    a=Asset()
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False,use_scripts=False)
    cache=CACHE/'playback.npz'
    data=None
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved['hash'])==sha(MASTER):data=dict(saved)
    if data is None or any(not (CACHE/(k+'.master.npy')).is_file() for k in LENGTHS):data=capture(a)
    out=Writer(data)
    for k,part in a.parts.items():out.mesh(k,part)
    for name in LENGTHS:out.motion(name)
    out.write(RUNTIME)
    print('runtime',RUNTIME,sha(RUNTIME),flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)

if __name__=='__main__':export()
