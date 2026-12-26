"""Bind all evidence to actual files, including a binary swap comparison."""
import json,gzip,hashlib,sys
import numpy as np
from freeze import root,src,out,sha,freeze
sys.path.insert(0,str(root))
from thrum_pipeline.verify import parse_glb_chunks
from thrum_pipeline.verify.glb_audit import _read_accessor

def load(p):return json.loads(p.read_text())
def write(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

cfg=load(src/'cast_config.json')
who=cfg['wardrobe_swap']['subject']
swap='wardrobe_swap'

def digest(data):return hashlib.sha256(data).hexdigest()

def analyze(glb,params):
    g,b=parse_glb_chunks(glb)
    def buffer(i):
        view=g['bufferViews'][i]
        j=view.get('byteOffset',0)
        return b[j:j+view['byteLength']]
    def accessor(i):
        # Include the bytes behind every sparse corrective and its index list.
        def resolve(d):
            if isinstance(d,dict):
                return {k:digest(buffer(v)) if k=='bufferView' else resolve(v) for k,v in d.items()}
            return d
        return digest(json.dumps(resolve(g['accessors'][i]),sort_keys=True).encode())
    def read(i):return _read_accessor(g,b,i)
    skin,=g['skins']
    assert len(skin['joints'])==89
    rig=dict(joints=[g['nodes'][i] for i in skin['joints']],ibm=accessor(skin['inverseBindMatrices']))
    chans={}
    for anim in g['animations']:
        for c in anim['channels']:
            target=c['target']
            key=(anim['name'],g['nodes'][target['node']]['name'],target['path'])
            if key[1] in ('Trousers','Knit'):continue
            s=anim['samplers'][c['sampler']]
            chans[str(key)]=[accessor(s['input']),accessor(s['output']),s['interpolation']]
    meshes={}
    for m in g['meshes']:
        p,=m['primitives']
        attrs=p['attributes']
        meshes[m['name']]=dict(attributes={n:accessor(i) for n,i in attrs.items()},
            triangles=accessor(p['indices']),labels=m.get('extras',{}),
            targets=[{n:accessor(i) for n,i in t.items()} for t in p.get('targets',[])])
        if m['name']=='Body':
            v=read(attrs['POSITION'])
            height=float(np.ptp(v[:,1]))
            assert abs(height-params['stature'])<.00001
    images={m['name']:digest(buffer(m['bufferView'])) for m in g['images']}
    maps={n:h for n,h in images.items() if n.startswith(('skin_','eye_','teeth_','tongue_'))}
    assert len(maps)==9 and all(sha(root/params['textures']/k)==h for k,h in maps.items())
    return height,rig,chans,meshes,maps

def details(base,height,glb):
    """Frontal rays in head space on the *imported* runtime, following M1 features.py."""
    sys.path.insert(0,str(root/'spikes/m0-anatomy'))
    from body.integrity import tree
    scale=height/1.6404049
    data=dict(np.load(base/'tmp/imported.npz'))
    runtime=np.load(base/'tmp/Arrival.runtime.npy',mmap_mode='r')
    projected=data['Arrival.world']@np.linalg.inv(data['bind'])
    g,_=parse_glb_chunks(glb)
    keys=[m['name'] for m in g['meshes']]
    cuts=np.cumsum([len(data[k+'.v']) for k in keys])[:-1]
    result={}
    for frame in (211,226,283,305):
        parts=dict(zip(keys,np.split(runtime[frame],cuts)))
        H=projected[frame,5]
        obj={}
        for k in keys[:8]:
            v=(parts[k]-H[:3,3])@H[:3,:3]/scale
            obj[k]=tree(v,data[k+'.t'])
        def visible(x,y,names):
            def depth(k):
                p=obj[k].ray_cast((x,y,210),(0,0,-1))[0]
                return p[2] if p is not None else -1000
            return max(names,key=depth)
        step=.25
        if frame in (211,226):
            for name,sign in [('Left',1),('Right',-1)]:
                targets=['Body','Eye'+name,'Cornea'+name]
                rays=[visible(x*sign,y,targets)!='Body' for x in np.arange(15,48,step) for y in np.arange(1520,1540,step)]
                result[f'{name}_{frame}_mm2']=float(np.count_nonzero(rays)*(step*scale)**2)
        else:
            targets=['Body','Tongue','UpperTeethGums','LowerTeethGums']
            rays=[visible(x,y,targets) for x in np.arange(-33,33,step) for y in np.arange(1440,1483,step)]
            result[f'oral_{frame}_mm2']={k:rays.count(k)*(step*scale)**2 for k in targets[1:]}
    def area(f):return sum(result[f'{side}_{f}_mm2'] for side in ('Left','Right'))
    result['blink_reduction_percent']=100*(1-area(211)/area(226))
    result['sha256']=sha(glb)
    write(base/'features.json',result)
    return result

def verify(job,revision):
    base=out/job
    cid=who if job==swap else job
    glb=base/(cid+('_swapped.glb' if job==swap else '_m2.glb'))
    master=base/(cid+'_master.blend')
    assert (base/'revision.txt').read_text().strip()==revision
    assert all(sha(root/k)==v for k,v in load(base/'inputs.json').items())
    def gate(name):
        r=load(base/(name+'.json'))
        assert r['passed'] and not r['reasons'],(job,name,r.get('reasons'))
        return r
    gate('audit_blend_file')
    a=gate('audit_runtime_package')
    godot=gate('audit_godot_bounds')
    lod=gate('clean_project')
    st=a['glb_audit']['structure']
    validator=a['glb_audit']['validator']
    assert validator['numErrors']==validator['numWarnings']==0
    assert godot['tier1b_custom_aabb_applied']==len(st['meshes'])==13
    assert not godot['tier1b_missing_meshes']
    assert all(v['godot_passed'] and v['validator_passed'] and v['animation_count']==2 for v in lod['lods'].values())
    assert st['skin_joint_counts']==[89] and a['budget_audit']['body_morph_targets']<=96
    assert all(0<d<=2048 and not (d&(d-1)) for m in st['images'] for d in (m['width'],m['height']))
    assert all(r.dtype.itemsize==4 for r in np.load(base/'hair_roots.npz').values())
    de=load(base/'deformation.json')
    read=load(base/'readback.json')
    assert sha(master)==de['files']['blend']==read['master']
    assert sha(glb)==sha(base/'package/lod0.glb')==de['files']['glb']==godot['asset_sha256']==st['sha256']==read['glb']==load(base/'renders.json')['glb']
    assert de['passed'] and sha(base/'deformation.jsonl.gz')==de['raw_sha256']
    clips=de['clips']
    for k,n in [('Arrival',421),('Signal',163)]:
        assert read['clips'][k]['passed'] and read['clips'][k]['split_mm']==0
        for stage in ('post_corrective','evaluated_runtime'):
            r=clips[k][stage]
            assert r['frames']==n and r['passed'] and not(r['failed'] or r['inverted_triangles'] or any(r['hits'].values()))
    height,rig,chans,meshes,maps=analyze(glb,cfg['subjects'][cid])
    rows=[r for clip in clips.values() for r in clip.values()]
    stats=dict(height_m=height,mib=st['file_size_mb'],verts=st['total_vertices'],triangles=st['total_triangles'],
        morphs=a['budget_audit']['body_morph_targets'],roots=load(base/'hair.json')['anchors'],
        seated=de['seated'],peak_loss=max(r['max_volume_loss_percent'] for r in rows),
        tooth_mm=max(r['lower_teeth_peak_mm'] for r in rows),calls=sum(r['calls'] for r in rows),
        peak_reload_mm=max(x['peak_mm'] for x in read['clips'].values()),lods=lod['lods'])
    stats['features']=details(base,height,glb)
    return stats,(rig,chans,meshes,maps)

def compare(before,after):
    a,b,c,d=before
    e,f,g,h=after
    assert a==e and b==f and d==h
    # Report floating-point tangent differences separately. Bind positions,
    # weights, normals, topology, deltas and motion must match byte for byte.
    def tangents(path):
        doc,blob=parse_glb_chunks(path)
        return {m['name']:_read_accessor(doc,blob,m['primitives'][0]['attributes']['TANGENT']) for m in doc['meshes']}
    orig=tangents(out/who/(who+'_m2.glb'))
    alt=tangents(out/swap/(who+'_swapped.glb'))
    precision={}
    for k in c:
        if k in ('Knit','Trousers'):continue
        if c[k]['attributes'].pop('TANGENT')!=g[k]['attributes'].pop('TANGENT'):
            peak=float(np.max(abs(orig[k]-alt[k])))
            precision[k]=peak
            assert peak<1e-6 and np.array_equal(orig[k][:,3],alt[k][:,3])
    changed=[k for k in c if c[k]!=g[k]]
    assert sorted(changed)==['Knit','Trousers'],changed
    poses={}
    with gzip.open(out/swap/'deformation.jsonl.gz','rt') as stream:
        for line in stream:
            item=json.loads(line)
            if item['frame'] in {'Arrival':[0,41,155,178,226,305],'Signal':[66,95]}[item['clip']]:
                hits=item['evaluated_runtime']['hits']
                poses[item['clip']+' '+str(item['frame'])]=hits['garment_skin']+hits['garment_self']
    assert len(poses)==8 and not any(poses.values())
    write(out/swap/'swap_proof.json',dict(passed=True,skeleton_and_bind_identical=True,
        unchanged_noncloth_channels=len(b),tangent_peak_delta=precision,changed_geometry=changed,unchanged_geometry=[k for k in c if k not in changed],
        unchanged_stage5_maps=sorted(d),key_pose_cloth_crossings=poses))

if __name__=='__main__':
    revision=freeze()
    metrics={}
    evidence={}
    for job in [*cfg['subjects'],swap]:
        metrics[job],evidence[job]=verify(job,revision)
        print(job,metrics[job],flush=True)
    compare(evidence[who],evidence[swap])
    write(out/'metrics.json',metrics)
    paths=[p for job in [*cfg['subjects'],swap] for p in (out/job).iterdir() if p.is_file()]
    paths+=list(out.glob('*.png'))+[out/'metrics.json',out/'frozen.json']
    write(out/'verified_files.json',{str(p.relative_to(out)):sha(p) for p in sorted(paths)})
