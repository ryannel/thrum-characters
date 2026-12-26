"""Additional locked-schema and independent, off-clip stress checks."""
import bpy
import json
from asset import *
from foundation import _read_accessor
from testpose import rot
from kinematics import skin
from body.integrity import crossings
from thrum_pipeline.verify.geometry import evaluate_deformation_gate
from runtime import actual
def check():
    a=Asset()
    p=a.parts['Body']
    audit=json.loads((OUT/'audit_glb.json').read_text())
    assert audit['structure']['sha256']==sha(RUNTIME)
    assert audit['validator']['numErrors']==audit['validator']['numWarnings']==0
    assert audit['structure']['max_morph_targets_per_primitive']<=96
    assert all(0<x<=2048 and (x & (x-1))==0 for m in audit['structure']['images'] for x in (m['width'],m['height']))
    assert len(p.v)==31750 and len(p.q)==31748 and connected_components(adj(p.q,len(p.v)))[0]==1
    _,count=np.unique(np.sort(edges(p.q),axis=1),axis=0,return_counts=True)
    assert (count==2).all() and len(p.v)-len(count)+len(p.q)==2
    r=np.load(OUT/'hair_roots.npz')
    assert all(r[k].dtype.itemsize==4 for k in r.files)
    assert np.array_equal(p.t[r['triangle']],r['vertices'])
    roots=np.einsum('ij,ijk->ik',r['barycentric'],p.v[r['vertices']])
    pinerror=norm(roots[r['pin']]+r['offset_m']-a.parts['Hair'].v).max()*1000
    assert pinerror<.001
    g,b=parse_glb_chunks(RUNTIME)
    read=lambda i:_read_accessor(g,b,i)
    assert [g['nodes'][i]['name'] for i in g['skins'][0]['joints']]==NAMES
    for m in g['meshes']:
        at=m['primitives'][0]['attributes']
        w=read(at['WEIGHTS_0'])
        assert w.shape[1]==4 and np.allclose(w.sum(1),1)
        if 'TeethGums' in m['name']:
            assert (w[:,0]==1).all() and (read(at['JOINTS_0'])[:,0]==(5 if m['name'].startswith('Upper') else 88)).all()
    for c in json.loads((OUT/'garment_physics.json').read_text())['garments']:
        cage=OUT/c['rest_sim_cage']
        v=np.array([list(map(float,row.split()[1:])) for row in cage.read_text().splitlines() if row.startswith('v ')])
        assert np.array_equal(v,a.parts[c['mesh']].v) and len(v)==len(c['pin_weights'])
    assert len(json.loads((OUT/'soft_tissue.json').read_text())['vertex_region'])==31750
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False,use_scripts=False)
    arm=bpy.data.objects['Deform']
    arm.animation_data_clear()
    for k in arm.keys():
        if k.startswith('Face.'):arm[k]=0.
    L=np.tile(np.eye(4),(89,1,1))
    for k in NAMES:arm.pose.bones[k].matrix_basis=np.eye(4)
    for k,s in [(8,-1),(32,1)]:
        for i,degrees in [(k,24),(k+1,135)]:
            arm.pose.bones[NAMES[i]].rotation_quaternion=Rotation.from_rotvec([0,-s*np.radians(degrees),0]).as_quat(scalar_first=True)
    arm.update_tag()
    bpy.context.view_layer.update()
    world=Z.T@np.array([arm.pose.bones[k].matrix[:] for k in NAMES])@Z
    T=world@np.linalg.inv(a.bind)
    raw=skin(p.v,p.w,T)
    posed=actual(bpy.data.objects['Body'],bpy.context.evaluated_depsgraph_get())
    checks={}
    for label,v in [('raw',raw),('corrected',posed)]:
        gate=evaluate_deformation_gate(p.v,v,p.t,region='body',stage='post_corrective',local_rotations=rot(p.w,T,p.t))
        hits=crossings(v,p.t)
        checks[label]=dict(passed=gate.passed,stretch=gate.max_stretch,min_stretch=gate.min_stretch,
            inversions=gate.inverted_triangles,body_self_pairs=len(hits),
            pairs_outside_forearms=int(np.sum((abs(p.v[p.t[hits],0]).mean(2)<.33).any(1))))
    rep=dict(files=[sha(MASTER),sha(RUNTIME)],locked_schema=True,vertices=len(p.v),edges=len(count),quads=len(p.q),euler=2,
             root_peak_mm=pinerror,independent_bilateral_159_degrees=checks)
    print(rep)
    dump(OUT/'contract.json',rep)
    bpy.ops.wm.read_factory_settings(use_empty=True)
if __name__=='__main__':check()
