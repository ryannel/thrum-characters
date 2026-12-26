"""Non-destructive Basis sculpt, transfer, fresh export and independent GLB pose checks."""
import shutil
import bpy
from asset import *
from runtime import points,capture,Writer
from readback import open_runtime,inventory,activate,vertices
from deformation import contacts
from thrum_pipeline.verify.geometry import evaluate_reload_gate
from audit import run

folder=OUT/'edit_propagation'
edited=folder/'mara_m1_edited.blend'
glb=folder/'mara_m1_edited.glb'
work=folder/'tmp'

def move(name,d):
    m=bpy.data.objects[name].data
    for buf in [m.vertices]+([key.data for key in m.shape_keys.key_blocks] if m.shape_keys else []):
        buf.foreach_set('co',np.asarray((points(buf)+d)@Z[:3,:3].T,'f').ravel())
    m.update()

def clay(v):
    # Compact C2 brushes, all displacements in glTF world metres.
    strokes={
      'deltoid':([.153,1.336,.003],.097,[.36,.84,.40],5),
      'cheek':([.056,1.495,.102],.038,[.56,.04,.83],3),
      'temple':([.070,1.561,.069],.035,[.93,.15,.28],3),
      'hip':([.148,.872,.035],.088,[.92,.1,.38],3)}
    delta=np.zeros_like(v)
    for name,(center,r,direction,mm) in strokes.items():
        anchor=v[np.argmin(norm(v-center))]
        falloff=np.maximum(0,1-(norm(v-anchor)/r)**2)**3
        delta+=falloff[:,None]*unit(np.array(direction))*mm*.001
    return delta,strokes

def propagate():
    folder.mkdir(exist_ok=True);work.mkdir(exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False,use_scripts=False)
    a=Asset()
    shapes=bpy.data.objects['Body'].data.shape_keys.key_blocks
    rest=points(shapes['Basis'].data)
    delta,strokes=clay(rest)
    move('Body',delta)
    # Downstream processing uses only the difference observed in Blender.
    new=points(shapes['Basis'].data)
    diff=new-rest
    roots=dict(np.load(OUT/'hair_roots.npz'))
    tr=roots['vertices']
    assert np.array_equal(a.parts['Body'].t[roots['triangle']],tr)
    def anchors(v):
        return np.einsum('ij,ijk->ik',roots['barycentric'],v[tr])
    lift=anchors(new)-anchors(rest)
    move('Hair',lift[roots['pin']])
    roots['anchor_m']=anchors(new).astype('f')
    np.savez_compressed(folder/'hair_roots.npz',**roots)
    for k in ('Brows','Lashes'):
        params=np.load(CACHE/(k.lower()+'.npz'))
        moved=np.einsum('ij,ijk->ik',params['bary'],diff[params['tr']])
        move(k,moved.repeat(2 if k=='Brows' else 8,axis=0))
    clearance={}
    for k in ('Knit','Trousers'):
        mesh=bpy.data.objects[k].data
        before=points(mesh.vertices)
        ids=np.empty(len(before),'i')
        mesh.attributes['SkinPoint'].data.foreach_get('value',ids)
        move(k,diff[ids])
        after=points(mesh.vertices)
        clearance[k]=1000*norm((after-new[ids])-(before-rest[ids])).max()
        with (folder/(k+'_rest.obj')).open('w') as stream:
            for p in after:print('v',*p,file=stream)
            for q in a.parts[k].q:print('f',*(q+1),file=stream)
    for k in ['garment_physics.json','soft_tissue.json','NOTICE.txt']:
        shutil.copyfile(OUT/k,folder/k)
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(edited),compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(edited),load_ui=False,use_scripts=False)
    b=capture(a,work,edited)
    out=Writer(b)
    for k,part in a.parts.items():out.mesh(k,part)
    for clip in LENGTHS:out.motion(clip)
    out.write(glb)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    dump(work/'transfer.json',dict(strokes=strokes,anchors_moved=int((norm(lift)>1e-6).sum()),
        peak_anchor_mm=1000*norm(lift).max(),clearance_offset_error_mm=clearance,source=sha(MASTER),edited=sha(edited),glb=sha(glb)))

def check():
    r=json.loads((work/'transfer.json').read_text())
    assert sha(MASTER)==r['source'] and sha(edited)==r['edited'] and sha(glb)==r['glb']
    a=Asset()
    b=np.load(work/'playback.npz')
    orig=np.load(CACHE/'playback.npz')
    for k,m in a.parts.items():m.v=b[k+'.rest']
    arm,objs=open_runtime(glb)
    order,data,parts,ids,first=inventory(a,objs,glb)
    rest={k:data[k+'.v'][data[k+'.first']] for k in PARTS}
    r['reload_delta_mm']={k:float(norm(rest[k]-orig[k+'.rest']).max()*1000) for k in PARTS}
    r['moved_body_points']=int(np.sum(norm(rest['Body']-orig['Body.rest'])>1e-6))
    root=np.load(folder/'hair_roots.npz')
    pin=np.einsum('ij,ijk->ik',root['barycentric'],rest['Body'][root['vertices']])
    r['hair_reconstruction_mm']=norm(pin[root['pin']]+root['offset_m']-rest['Hair']).max()*1000
    r['rest_cage_error_mm']={}
    for k in ('Knit','Trousers'):
        cage=np.loadtxt(folder/(k+'_rest.obj'),comments='f',usecols=(1,2,3))
        r['rest_cage_error_mm'][k]=norm(cage-rest[k]).max()*1000
    tri={k:(rest[k],m.t) for k,m in a.parts.items()}
    r['contacts']={'bind':contacts(rest,tri)}
    r['reload']={}
    for clip,frames in [('Arrival',[0,41,95,149,211,226,248,268,283,305,353,387,401,420]),('Signal',[0,26,61,93,120,162])]:
        activate(arm,objs,clip)
        ref=np.load(work/(clip+'.master.npy'),mmap_mode='r')
        for f in frames:
            bpy.context.scene.frame_set(f)
            dg=bpy.context.evaluated_depsgraph_get()
            pos={k:vertices(objs[k],dg)[order[k]]@Z[:3,:3] for k in PARTS}
            dense=np.concatenate(list(pos.values()))
            label=clip+' '+str(f)
            r['reload'][label]=evaluate_reload_gate(ref[f,ids],dense)
            assert np.array_equal(dense,dense[first][ids])
            r['contacts'][label]=contacts({k:pos[k][data[k+'.first']] for k in PARTS},tri)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    r['crossings']={key:sum(sum(h[key].values()) if key=='strict' else h[key] for h in r['contacts'].values()) for key in r['contacts']['bind']}
    pkg=json.loads((folder/'audit_runtime_package.json').read_text())
    bounds=json.loads((folder/'audit_godot_bounds.json').read_text())
    r['package_passed']=pkg['passed'] and pkg['reasons']==[] and pkg['glb_audit']['structure']['sha256']==sha(glb)
    r['passed']=bool(r['package_passed'] and bounds['passed'] and not any(r['crossings'].values()) and
        all(p['passed'] for p in r['reload'].values()) and 4.999<r['reload_delta_mm']['Body']<5.001 and
        r['anchors_moved']>0 and r['hair_reconstruction_mm']<.001 and max(r['rest_cage_error_mm'].values())<.001 and
        max(r['clearance_offset_error_mm'].values())<.001 and min(r['reload_delta_mm'][k] for k in ['Hair','Knit','Trousers'])>.1)
    dump(OUT/'edit_propagation.json',r)
    print(r['passed'],r['reload_delta_mm'],r['crossings'])
    if not r['passed']:raise SystemExit(1)
if __name__=='__main__':
    if 'check' not in sys.argv:
        propagate()
        run(True)
    check()
