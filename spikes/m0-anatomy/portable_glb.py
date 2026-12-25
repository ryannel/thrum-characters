"""Small deterministic glTF 2.0 writer for the fixed, unsmoothed Blender split."""
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation
from portable_model import AXIS, CLIP_LENGTH


def to_gltf(v):
    return v@AXIS[:3,:3].T


def local_pose(world,parents):
    converted=AXIS@world@AXIS.T
    result=converted.copy()
    result[...,1:,:,:]=np.linalg.inv(converted[...,parents[1:],:,:])@converted[...,1:,:,:]
    return result


class GLB:
    def __init__(self,model):
        self.binary=bytearray()
        self.g=dict(asset={'version':'2.0','generator':'Thrum M0-B Blender evaluation'},
             scene=0,scenes=[{'nodes':[0]}],nodes=[],skins=[],accessors=[],bufferViews=[],
             meshes=[],materials=[],animations=[])
        self.model=model
        self.nodes={}
        self.g['materials']=[dict(name='Clay',pbrMetallicRoughness=dict(metallicFactor=0,roughnessFactor=.68)),
                             dict(name='Opaque gaze',pbrMetallicRoughness=dict(metallicFactor=0,roughnessFactor=.42),
                                  alphaMode='OPAQUE')]
        self.rig()

    def view(self,array,target=None):
        data=np.ascontiguousarray(array).tobytes()
        slot={'buffer':0,'byteOffset':len(self.binary),'byteLength':len(data)}
        if target:slot['target']=target
        self.binary.extend(data)
        self.binary.extend(bytes(-len(data)%4))
        self.g['bufferViews'].append(slot)
        return len(self.g['bufferViews'])-1

    def accessor(self,array,kind,dtype='<f4',target=None,bounds=False,sparse=False):
        a=np.asarray(array,dtype=dtype)
        if not len(a) or not np.isfinite(a).all():raise ValueError('Bad accessor')
        component={'<f4':5126,'<u2':5123,'<u4':5125,'u1':5121}[dtype]
        acc=dict(type=kind,count=len(a),componentType=component)
        if bounds:
            x=a.reshape(len(a),-1)
            acc.update(min=x.min(0).tolist(),max=x.max(0).tolist())
        active=np.flatnonzero(np.any(a!=0,axis=1)) if sparse else []
        if 0<len(active)<.74*len(a) and len(a)<=65535:
            # Buffer views referenced from sparse indices/values have no target.
            acc['sparse']={'count':len(active),
              'indices':dict(componentType=5123,bufferView=self.view(active.astype('<u2'))),
              'values':dict(bufferView=self.view(a[active]))}
        else:acc['bufferView']=self.view(a,target)
        self.g['accessors'].append(acc)
        return len(self.g['accessors'])-1

    def rig(self):
        m=self.model
        for i,local in enumerate(local_pose(m.bind,m.parents)):
            node={'name':m.names[i],'translation':local[:3,3].tolist(),
                  'rotation':Rotation.from_matrix(local[:3,:3]).as_quat().tolist()}
            kids=np.flatnonzero(m.parents==i)
            if len(kids):node['children']=kids.tolist()
            self.g['nodes'].append(node)
        inv=np.linalg.inv(AXIS@m.bind@AXIS.T)
        ibm=self.accessor(inv.transpose(0,2,1),'MAT4')
        self.g['skins'].append(dict(name='Deform',skeleton=0,joints=list(range(m.n)),inverseBindMatrices=ibm))

    def mesh(self,name,part,keys):
        ids=part.ids
        def put(a,kind='VEC3',fmt='<f4',bounds=False,sparse=False):
            return self.accessor(a,kind,fmt,34962,bounds,sparse)
        order=np.argsort(-part.w,axis=1,kind='stable')[:,:4]
        weights=np.take_along_axis(part.w,order,axis=1)
        if not np.allclose(weights.sum(1),1):raise ValueError('Lost weight')
        order[weights==0]=0
        # _SID binds each split runtime vertex to the reference, even if an
        # importer reorders vertices. _VID exposes the unsplit material ID.
        attrs=dict(POSITION=put(to_gltf(part.v[ids]),bounds=True),
                   NORMAL=put(to_gltf(part.n[ids])),
                   TEXCOORD_0=put(part.atlas*[1,-1]+[0,1],'VEC2'),
                   COLOR_0=put(np.repeat(part.light[ids,None],3,1)),
                   JOINTS_0=put(order[ids],'VEC4','u1'), WEIGHTS_0=put(weights[ids],'VEC4'),
                   _VID=put(ids,'SCALAR'),_SID=put(np.arange(len(ids)),'SCALAR'))
        index=self.accessor(part.indices.ravel(),'SCALAR','<u2' if len(ids)<65535 else '<u4',34963)
        prim={'attributes':attrs,'indices':index,'material':int(name.startswith('Eye')),'mode':4}
        mesh={'name':name,'primitives':[prim]}
        if keys:
            mesh['extras']={'targetNames':[k for k,_ in keys]}
            mesh['weights']=[0.]*len(keys)
            prim['targets']=[dict(POSITION=put(to_gltf(d[ids,:3]),bounds=True,sparse=True),
                                  NORMAL=put(to_gltf(d[ids,3:]),sparse=True)) for _,d in keys]
        self.nodes[name]=len(self.g['nodes'])
        self.g['scenes'][0]['nodes'].append(self.nodes[name])
        self.g['nodes'].append(dict(name=name,mesh=len(self.g['meshes']),skin=0))
        self.g['meshes'].append(mesh)

    def motion(self,name,transforms,morph):
        m=self.model
        local=local_pose(transforms@m.bind,m.parents)
        times=self.accessor(np.arange(CLIP_LENGTH)/60.,'SCALAR',bounds=True)
        a=dict(name=name,samplers=[],channels=[])
        def channel(i,path,values,kind):
            output=self.accessor(values,kind)
            a['channels'].append(dict(sampler=len(a['samplers']),target=dict(node=i,path=path)))
            a['samplers'].append(dict(input=times,output=output,interpolation='LINEAR'))
        for i in range(m.n):
            r=Rotation.from_matrix(local[:,i,:3,:3]).as_quat()
            r[1:]*=np.cumprod(np.where((r[1:]*r[:-1]).sum(1)<0,-1.,1.))[:,None]
            channel(i,'rotation',r,'VEC4')
            channel(i,'translation',local[:,i,:3,3],'VEC3')
        for part,weights in morph.items():
            if weights.shape[1]:channel(self.nodes[part],'weights',weights.ravel(),'SCALAR')
        self.g['animations'].append(a)

    def write(self,path):
        self.g['buffers']=[{'byteLength':len(self.binary)}]
        payload=json.dumps(self.g,separators=(',',':'),allow_nan=False).encode()
        payload+=b' '*(-len(payload)%4)
        with path.open('wb') as f:
            f.write(struct.pack('<4sII',b'glTF',2,28+len(payload)+len(self.binary)))
            f.write(struct.pack('<I4s',len(payload),b'JSON'))
            f.write(payload)
            f.write(struct.pack('<I4s',len(self.binary),b'BIN\x00'))
            f.write(self.binary)

