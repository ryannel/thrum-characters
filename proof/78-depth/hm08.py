"""Known-shape recovery through the real HM08 subdivision stencils and skin export."""
from common import HERE, ROOT, CACHE, read, save, sha, np
from control import observe, camera, precision, score, MAIN, DEST
from base import triangles, normals, catmull
from conform import EAR_EDGE, LID, mirror
from clay.rig import template, patches, model, export
from clay.registration import head_triangles
from clay.verify import Rig
from depth import fusion
from depth.evaluate import all_pass
from scipy import sparse


def head():
    cfg = read(ROOT/'templates/recipe.json')
    body = template(cfg)
    span = cfg['pupilSpanMm']
    ids,q,tag = patches(body)
    base = body[ids]
    S,first = catmull(len(ids),q)
    U,last = catmull(S.shape[0],first)
    B = (U@S).tocsr()
    v = B@base
    t = head_triangles(v,triangles(last),span)
    axis = normals(base,q)
    # The control basis is fixed by the rest topology, before sampling
    # a goal. Several controls lie on thin pinch points or near occlusions.
    sites = {'crown':881,'root':135,'tip':294,'philtrum':317,'upperLip':455,
             'lowerLip':496,'chin':747}
    for key,idx in [('ear',EAR_EDGE[4]),('lid',LID[8]),('wing',7086),('cheek',11788),('jaw',11904)]:
        sites[key+'A'] = int(idx)
        sites[key+'B'] = int(mirror()[idx])
    head = np.unique(q[tag==0])
    sites.update(rear=int(ids[head[base[head,2].argmin()]]))
    # Radial support is in the rig's mm frame, never in the map.
    delta = base[:,None,:]-body[list(sites.values())][None,:,:]
    radius = np.array([14. if k in ('crown','rear') else 5. for k in sites])
    dist = np.sum(delta**2,axis=2)/radius**2
    W = sparse.csr_matrix(np.where(dist<16.,np.exp(-.5*dist),0.))
    maps = tuple((B@sparse.diags(a)@W).tocsr() for a in axis.T)
    amplitudes = np.sin(np.arange(len(sites))*1.28+1.)*np.minimum(2.,radius*.17)
    target = v+fusion.apply(maps,amplitudes)
    cameras = {k:camera(yaw,pitch,1.51,(197.13,178.32,0.) ) for k,yaw,pitch in
               [('front',0,0),('left',-90,0),('rear',180,0),('right',90,0),('held',39,-27)]}
    from depth.camera import Camera
    cameras = {k:Camera(c.R,c.scale,c.offset+(np.array([0,0,80])@c.R.T)*[c.scale,-c.scale,1.])
               for k,c in cameras.items()}
    obs = [observe(k,cam,target,t,(398,421)) for k,cam in cameras.items()]
    # Compute and save raster bounds before estimating any parameter.
    bounds = precision(target,t,obs)
    save(DEST/'hm-precision.json',bounds)
    print('precision', {k:r['tolerance'] for k,r in bounds.items()},flush=True)
    visible = obs[:-1]
    result = dict(controls=sites,amplitudes=amplitudes,limits=bounds,
                  vertices=len(v),triangles=len(t),start=score(v,t,obs,bounds))
    recovered,log = fusion.solve(v,t,visible,maps,iterations=12)
    result['iterations'] = log
    result['maximumPositionErrorMm'] = np.linalg.norm(target-recovered,axis=1).max()
    result['unchanged'] = np.max(abs(fusion.solve(target,t,visible,maps,iterations=2)[0]-target))
    joints,parts = model(body)
    assert np.array_equal(parts[0].t,triangles(last))
    parts[0].v = recovered
    file = CACHE/'hm-control.glb'
    export(file,joints,parts)
    back = Rig(file)
    out,faces = back.parts['Skin']
    assert np.array_equal(faces,triangles(last))
    result['exported'] = score(out,t,obs,bounds)
    result['sha256'] = sha(file)
    save(DEST/'hm-head.json',result)
    for k,r in result['exported'].items():
        row = r['depth']
        print(k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print('Maximum displacement discrepancy',result['maximumPositionErrorMm'])
    assert not all_pass(result['start'],MAIN)
    assert result['unchanged']==0.
    assert all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    head()
