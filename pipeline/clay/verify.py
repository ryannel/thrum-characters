"""Read back the portable rig. Test the real blend weights at intermediate poses."""
import json
import struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from swept import contacts
from exported import joint_origins

POSES={'Rest':(0,0,0),'Left':(-46,0,0),'Right':(46,0,0),'Nod':(0,24,0),'Up':(0,-25,0),'Tilt':(0,0,18)}


class Rig:
    def __init__(self,path):
        raw=Path(path).read_bytes()
        length=struct.unpack_from('<I',raw,12)[0]
        self.doc=doc=json.loads(raw[20:20+length])
        def acc(i):
            d=doc['accessors'][i]
            view=doc['bufferViews'][d['bufferView']]
            n={'VEC4':4,'VEC3':3,'MAT4':16,'SCALAR':1}[d['type']]
            pos=28+length+view.get('byteOffset',0)+d.get('byteOffset',0)
            return np.frombuffer(raw,{5123:'<u2',5125:'<u4',5126:'<f4'}[d['componentType']],
                                 count=n*d['count'],offset=pos).reshape(-1,n)
        bind=doc['skins'][0]
        self.names=[doc['nodes'][i]['name'] for i in bind['joints']]
        self.centers=joint_origins(path,tuple(self.names))
        origin=acc(bind['inverseBindMatrices']).reshape(-1,4,4)[:,3,:3]
        if not np.allclose(origin,-np.array([self.centers[key] for key in self.names]),atol=2e-6):
            raise ValueError('Inverse bind matrix mismatch')
        self.parts={}
        self.weights={}
        for mesh in doc['meshes']:
            primitive=mesh['primitives'][0]
            a=primitive['attributes']
            v=acc(a['POSITION']).astype(float)*1000.
            t=acc(primitive['indices']).reshape(-1,3)
            j=acc(a['JOINTS_0'])
            w=acc(a['WEIGHTS_0'])
            if not np.allclose(w.sum(1),1) or w.min()<0 or j.max()>=len(self.names):
                raise ValueError('Invalid rig weights')
            key=mesh['name']
            self.parts[key]=v,t
            self.weights[key]={joint:np.sum(w*(j==self.names.index(joint)),1).astype(float)
                               for joint in ('Head','Neck')}

    def pose(self,part,angles):
        v,t=self.parts[part]
        weight=self.weights[part]
        def bend(vertices,key,fraction):
            c=self.centers[key]*1000.
            R=Rotation.from_euler('YXZ',fraction*np.array(angles),degrees=True).as_matrix()
            return (vertices-c)@R.T+c
        h=bend(bend(v,'Head',.62),'Neck',.38)
        n=bend(v,'Neck',.38)
        return v+(n-v)*weight['Neck'][:,None]+(h-v)*weight['Head'][:,None]


def rig_checks(path,detailed=False):
    rig=Rig(path)
    v,t=rig.parts['Skin']
    part=t[v[t,1].min(1)>-148]
    # The skin must stay connected across the original UV seam.
    from scipy.sparse.csgraph import connected_components
    from scipy import sparse
    ids,remap=np.unique(part,return_inverse=True)
    links=remap.reshape(-1,3)
    count,_=connected_components(sparse.coo_matrix((np.ones(links.size),
        (links.ravel(),np.roll(links,1,1).ravel())),shape=(len(ids),len(ids))),directed=False)
    if count!=1:
        raise ValueError('Disconnected head and neck')
    def twice_area(p):
        a,b,c=p[part].transpose(1,0,2)
        return np.linalg.norm(np.cross(b-a,c-a),axis=1)
    rest=twice_area(v)
    skin=rig.weights['Skin']
    face=(v[:,2]>-36)&(v[:,1]>-103)
    result={'joints':len(rig.names),'components':count,'triangles':len(part),
            'minHeadWeightOnFace':float(skin['Head'][face].min()),'poses':{}}
    for key,angles in POSES.items():
        if key!='Rest' and not detailed:
            continue
        for frac in ((1.,) if key=='Rest' else (.5,1.)):
            p=rig.pose('Skin',np.array(angles)*frac)
            areas=twice_area(p)/rest
            # Rigidly transported triangles cannot develop new internal
            # contacts, but may hit the neck. Test the entire patch.
            hits=contacts([p],part,[[0,0]])[0]
            result['poses'][key+('50' if frac<1 else '')]=dict(
                intersections=int(hits.sum()),minAreaRatio=float(areas.min()),
                p01AreaRatio=float(np.percentile(areas,1)),maxAreaRatio=float(areas.max()))
    return result


if __name__=='__main__':
    import sys
    print(json.dumps(rig_checks(sys.argv[1],True),indent=2))
