"""Lossless front sample archive. Authored normals are data, not a geometric claim."""
from scan import *
from publish_step import WEB,update
from depth.rays import digest
from clay.score import angular_error
from raster import raster,interp
from hashlib import sha256


def run(s,continuous=None):
    o=measurement(s.native,'front',s.raw,normals=True)
    with np.load(s.native/'front.npz') as data:
        raw,domain,normal_ok=data['normal'],data['domain'],data['normalValid']
    assert digest(raw)==s.raw['views']['front']['normal']
    reference=s.crop('front','normal') if s.target=='single' else np.array(Image.open(ROOT/'sources'/s.name/'normal.png').convert('RGB'))
    assert np.array_equal(raw,reference)
    # Extend a single sample around the ROI so every boundary vertex has a
    # supporting triangle. Outside that domain we do not claim measurements.
    mask=cv2.dilate(ndi.binary_fill_holes(domain).astype('uint8'),np.ones((3,3),'uint8'))>0
    corrected=('--continuous' in sys.argv) if continuous is None else continuous
    if corrected:
        from clean import ranges
        from dataclasses import replace
        o=replace(o,z=ranges(s,o))
    z=o.z.copy()
    from depth.palette import reliable
    measured=reliable(z,o.valid) if corrected and s.target=='single' else o.valid
    outliers=o.valid&~measured
    missing=mask&~measured
    idx=ndi.distance_transform_edt(~measured,return_distances=False,return_indices=True)
    z[missing]=z[tuple(idx[:,missing])]
    y,x=np.nonzero(mask)
    q=np.c_[x,y,z[mask]].astype('f')
    _,t=mesh(z,mask,o.camera)
    # An unmeasured support vertex must never turn background RGB into a
    # surface direction. Keep the original field and mask for all comparisons.
    from depth.turn import complete
    normal=complete(raw,normal_ok,mask)[mask] if s.target=='single' else raw[mask]
    payload=q.tobytes()+t.astype('uint32').tobytes()+normal.tobytes()
    key=sha256(payload).hexdigest()[:16]
    file=WEB/(key+'.bin')
    file.write_bytes(payload)
    packed=file.read_bytes()
    assert packed==payload
    q=np.frombuffer(packed,'f',3*len(q)).reshape(-1,3)
    t=np.frombuffer(packed,'uint32',3*len(t),offset=q.nbytes).reshape(-1,3)
    n=np.frombuffer(packed,'uint8',offset=q.nbytes+t.nbytes).reshape(-1,3)
    v=o.camera.unproject(q)
    hit,bar,d=o.render(v,t)
    assert np.all(hit[domain]>=0)
    assert np.array_equal(d[measured],o.z[measured])
    # Interpolate literal codes on projected triangles. No normalization.
    actual=interp(n,t,hit[normal_ok],bar[normal_ok])
    assert np.array_equal(actual,raw[normal_ok])
    gpu=v.astype('f')
    gh,gb,gz=o.render(gpu,t)
    gpu_err=np.abs(gz[measured]-o.z[measured])
    assert (gh[domain]>=0).all()
    assert np.array_equal(np.rint(interp(n,t,gh[normal_ok],gb[normal_ok])),raw[normal_ok])
    a,m=angular_error(o,(v,t),hit,bar)
    stats=dict(sha256=sha(file),points=len(q),triangles=len(t),source=s.raw['views']['front']['pack'],
               depth=int(measured.sum()),depthInSource=int(o.valid.sum()),
               outliers=int(outliers.sum()),allSourceDepthMismatches=int((d[o.valid]!=o.z[o.valid]).sum()),
               outlierMask=digest(outliers),normals=int(normal_ok.sum()),normalRGBMismatch=0,depthMismatch=0,
               supportOnly=int(missing.sum()),normalSupportOnly=int((mask&~normal_ok).sum()),
               normalSupportChanged=int(np.any(normal!=raw[mask],axis=1).sum()),float32MaxMm=float(gpu_err.max()),
               geometricErrorDegrees=np.percentile(a[m],[50,95]))
    print(stats)
    stats.update(depthDigest=digest(o.z),continuous=corrected)
    save(OUT/('stamp-continuous.json' if corrected else 'stamp.json'),stats)
    card=dict(key=key,count=len(q),triangles=len(t),title='Input stamp',stamp=True,
              description='Original depth at every measured pixel. Switch between supplied normals and the directions of the triangles.')
    if s.target=='single':
        card.update(stage=1,title='1 image · Front',sheet=s.raw['inputs']['sheet'],used=['front'])
    if corrected:
        card['description']='Continuous colour conversion. Every measured depth and supplied normal is retained. The rear is open.'
    if outliers.any():
        card['description']=(f"Front samples and supplied normals. {int(outliers.sum()):,} extreme depth codes use neighbouring support. "
                             "They still count in the comparison.")
    save(CACHE/('corrected-card.json' if corrected else 'card.json'),card)
    if '--live' in sys.argv and continuous is None:
        doc=read(WEB/'steps.json')
        if not (CACHE/'front-trials.json').exists():
            save(CACHE/'front-trials.json',doc)
        if corrected:
            lo,hi=read(WEB/'views.json')['front']['depth']
            tile=Image.fromarray(np.uint8(np.where(domain,np.clip((o.z-lo)*218/(hi-lo)+24,24,242),14)))
            tile.save(WEB/'pending.jpg',quality=99)
            (WEB/'pending.jpg').replace(WEB/'front-depth.jpg')
        doc['steps']=[card]+[d for d in doc['steps'] if not d.get('stamp') and d['title'] in ('Continuous depth','Fitted surface')]
        if len(doc['steps'])>1:
            doc['steps'][1]['title']='Fitted surface'
        save(WEB/'pending.json',doc)
        (WEB/'pending.json').replace(WEB/'steps.json')
        update('','',current='Checking the corrected depth in profile')


if __name__=='__main__':
    run(inputs(sys.argv[1]))
