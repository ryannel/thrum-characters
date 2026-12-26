"""Reopen the shipping file, retain imported corner splits, sample every key."""
import time
import numpy as np
import bpy
from foundation import (CACHE, OUT, Z, NAMES, PARENT, norm, sha, dump, parse_glb_chunks, _read_accessor)
from asset import Asset, PARTS, MASTER, RUNTIME
from score import LENGTHS
from recast import activate
from head_build import oriented,vertices
from thrum_pipeline.verify import evaluate_reload_gate

def open_runtime(path=RUNTIME):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=60
    scene.render.fps_base=1.
    scene.frame_start,scene.frame_end=0,max(LENGTHS.values())
    status=bpy.ops.import_scene.gltf(filepath=str(path),merge_vertices=False,
                                     disable_bone_shape=True,bone_heuristic='BLENDER')
    assert status=={'FINISHED'}
    objs={o.data.name:o for o in bpy.data.objects if o.type=='MESH'}
    arm,=[o for o in bpy.data.objects if o.type=='ARMATURE']
    assert set(objs)==set(PARTS) and len(arm.data.bones)==89
    assert {a.name for a in bpy.data.actions}==set(LENGTHS)
    for i,k in enumerate(NAMES):
        b=arm.data.bones[k]
        assert (b.parent.name if b.parent else None)==(NAMES[PARENT[i]] if i else None)
    return arm,objs

def index(m,k):
    src=m.attributes[k]
    assert src.domain=='POINT'
    val=np.empty(len(m.vertices),'f')
    src.data.foreach_get('value',val)
    assert np.array_equal(val,val.astype(int))
    return val.astype(int)

def inventory(a,objs,path=RUNTIME):
    g,b=parse_glb_chunks(path)
    read=lambda i:_read_accessor(g,b,i)
    assert {n['name'] for n in g['animations']}==set(LENGTHS)
    for anim in g['animations']:
        for input_id in {s['input'] for s in anim['samplers']}:
            assert np.array_equal(read(input_id).ravel(),(np.arange(LENGTHS[anim['name']]+1)/60.).astype('f'))
    root=set(g['scenes'][g['scene']]['nodes'])
    assert len(root)==1+len(PARTS)
    assert all(i in root and n['skin']==0 for i,n in enumerate(g['nodes']) if 'mesh' in n)
    offsets=np.cumsum([0]+[len(a.parts[k].v) for k in PARTS])
    meta,sorts,rep={},{},{}
    for i,item in enumerate(g['meshes']):
        k=item['name']
        assert k==PARTS[i]
        p,=item['primitives']
        attr=p['attributes']
        assert 'TANGENT' in attr and 'JOINTS_1' not in attr and 'WEIGHTS_1' not in attr
        assert 'TEXCOORD_0' in attr and 'TEXCOORD_1' not in attr
        ids=read(attr['_VID']).ravel().astype(int)
        idx=read(p['indices']).reshape(-1,3).astype(int)
        assert np.array_equal(ids[idx],a.parts[k].t)
        m=objs[k].data
        sid=index(m,'_SID')
        assert np.array_equal(index(m,'_VID'),ids[sid])
        assert np.array_equal(np.sort(sid),np.arange(len(ids)))
        order=sorts[k]=np.argsort(sid)
        tri=np.empty_like(idx,dtype='i')
        m.loop_triangles.foreach_get('vertices',tri.ravel())
        assert np.array_equal(oriented(sid[tri]),oriented(idx))
        assert len(m.uv_layers)==1
        uv=np.empty((len(m.loops),2),'f')
        m.uv_layers.active.data.foreach_get('uv',uv.ravel())
        assert uv.min()>=0 and uv.max()<=1
        v=np.empty((len(sid),3),'f')
        m.vertices.foreach_get('co',v.ravel())
        mat=np.array(objs[k].matrix_world)
        base=(v[order]@mat[:3,:3].T+mat[:3,3])@Z[:3,:3]
        error=evaluate_reload_gate(a.parts[k].v[ids],base)
        assert error['passed']
        meta[k+'.v']=base
        meta[k+'.t']=idx
        meta[k+'.ids']=ids
        meta[k+'.first']=np.unique(ids,return_index=True)[1]
        assert np.array_equal(np.unique(ids),np.arange(len(a.parts[k].v)))
        rep[k]=dict(bind=error,triangles=len(tri),vertices=len(sid),uv_sets=1,tangent=True,
                    root_skin=True,max_weights=int(np.count_nonzero(read(attr['WEIGHTS_0']),axis=1).max()))
    transpose=np.concatenate([offsets[i]+meta[k+'.ids'] for i,k in enumerate(PARTS)])
    start=np.cumsum([0]+[len(meta[k+'.ids']) for k in PARTS])
    first=np.concatenate([start[i]+meta[k+'.first'] for i,k in enumerate(PARTS)])
    return sorts,meta,rep,transpose,first

def sample():
    a=Asset()
    arm,objs=open_runtime()
    sorts,meta,rep,ids,first=inventory(a,objs)
    state=np.load(CACHE/'playback.npz')
    assert str(state['hash'])==sha(MASTER)
    report={'master':sha(MASTER),'glb':sha(RUNTIME),'parts':rep,'clips':{}}
    for name,end in LENGTHS.items():
        activate(arm,objs,name)
        ref=np.load(CACHE/(name+'.master.npy'),mmap_mode='r')
        stream=np.lib.format.open_memmap(CACHE/(name+'.runtime.npy'),mode='w+',dtype='f',
                                         shape=(end+1,len(ids),3))
        frames=[]
        world=state[name+'.world']
        start=time.monotonic()
        for f in range(end+1):
            bpy.context.scene.frame_set(f)
            dg=bpy.context.evaluated_depsgraph_get()
            active=arm.evaluated_get(dg)
            pivots=np.asarray([active.matrix_world@active.pose.bones[k].head for k in NAMES])@Z[:3,:3]
            joints=evaluate_reload_gate(world[f,:,:3,3],pivots)
            points=np.concatenate([vertices(objs[k],dg)[sorts[k]] for k in PARTS])@Z[:3,:3]
            stream[f]=points
            split=norm(points-points[first][ids]).max()*1000
            check=evaluate_reload_gate(ref[f,ids],points)
            frames.append(dict(frame=f,dense=check,duplicate_mm=split,pivots=joints))
            if f%75==0 or f==end:print(name,f,check['p99_mm'],check['peak_mm'],split,joints['peak_mm'],
                                         round(time.monotonic()-start,1),'sec',flush=True)
        stream.flush()
        dump(CACHE/(name+'.readback.json'),frames)
        report['clips'][name]=dict(frames=len(frames),passed=all(r['dense']['passed'] and r['pivots']['passed'] for r in frames),
          worst_p99_mm=max(r['dense']['p99_mm'] for r in frames),peak_mm=max(r['dense']['peak_mm'] for r in frames),
          split_mm=max(r['duplicate_mm'] for r in frames),pivot_peak_mm=max(r['pivots']['peak_mm'] for r in frames))
        meta[name+'.world']=world
    np.savez(CACHE/'imported.npz',**meta,bind=state['bind'])
    dump(OUT/'readback.json',report)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert all(r['passed'] for r in report['clips'].values()),report['clips']

if __name__=='__main__':sample()
