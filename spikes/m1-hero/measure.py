"""Inspect final runtime identity, controls, edit and accompanying evidence."""
from foundation import *
from asset import RUNTIME,MASTER
from foundation import _read_accessor
def evidence():
    path=OUT/'edit_propagation'
    m=path/'mara_m1_edited.glb'
    def read_body(file):
        g,b=parse_glb_chunks(file)
        mesh=next(x for x in g['meshes'] if x['name']=='Body')
        attrs=mesh['primitives'][0]['attributes']
        ids=_read_accessor(g,b,attrs['_VID']).ravel().astype(int)
        v=_read_accessor(g,b,attrs['POSITION'])[np.unique(ids,return_index=True)[1]].astype(float)
        return v,mesh['extras']['targetNames']
    before,labels=read_body(RUNTIME)
    after,_=read_body(m)
    measurements=json.loads((OUT/'edit_propagation.json').read_text())
    assert measurements['source']==sha(MASTER) and measurements['glb']==sha(m)
    delta=1000*norm(after-before)
    values={}
    for name,(center,r,direction,mm) in measurements['strokes'].items():
        i=int(norm(before-center).argmin())
        values[name]=dict(id=i,mm=delta[i])
        assert abs(delta[i]-mm)<.001
    g=np.load(CACHE/'groups.npz')
    stage=np.load(CACHE/'stage.npz')['v'][:len(before)]
    mask=g['hockey_mask'][:len(before)]&~g['eye_sockets'][:len(before)]&~g['mouth_sock'][:len(before)]
    error=norm(stage[mask]-before[mask])*1000
    a=np.load(CACHE/'anatomy.npz')
    q=a['Body.q']
    _,incidence=np.unique(np.sort(edges(q),axis=1),axis=0,return_counts=True)
    assert np.all(incidence==2)
    s=dict(height=np.ptp(before[:,1]),closed_quads=len(q),boundary_edges=sum(incidence==1),
           strokes=values,targets=labels,glb=sha(RUNTIME),edited=sha(m),
           fitted_face_to_final_mm=dict(vertices=len(error),median=np.median(error),p95=np.percentile(error,95),max=error.max()))
    dump(OUT/'measurements.json',s)
    print({k:v for k,v in s.items() if k!='targets'})
if __name__=='__main__':evidence()
