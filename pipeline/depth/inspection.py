"""Find discrepancies in a fixed pair of calibrated renders, without landmarks.

Return image coordinates so every statistic can be checked on the actual
source and the re-rendered mesh. A missing measurement, a missed ray and a
hit on background have different meanings. Never score a missing ray as 0.
"""
import cv2
import numpy as np


def stats(values):
    if not values.size:return None
    absolute=np.abs(values)
    q=np.percentile(absolute,[50,95,100])
    return dict(count=int(values.size),median=float(q[0]),p95=float(q[1]),maximum=float(q[2]),
                signedMedian=float(np.median(values)))


def angle(a,b):
    num=np.einsum('ijk,ijk->ij',a,b)
    norm=np.sqrt(np.einsum('ijk,ijk->ij',a,a)*np.einsum('ijk,ijk->ij',b,b))
    return np.float32(np.degrees(np.arccos(np.clip(num/np.maximum(norm,1.e-10),-1.,1.))))


def crease_signal(expected, actual, valid, sigma):
    """High-frequency disagreement in the direction of the visible surface.

    A fold entirely within one source layer can escape an ownership test.
    Subtract the measured direction first so shared ridges cancel, including
    through missing samples. Compare to the local mean on the same support.
    """
    def directions(v):
        size = np.sqrt(np.einsum('ijk,ijk->ij',v,v))
        return np.float32(v / np.maximum(size[...,None],1.e-10))
    diff = np.where(valid[...,None],directions(actual)-directions(expected),0.)
    def blur(x):
        return cv2.GaussianBlur(x,(0,0),sigma,borderType=cv2.BORDER_CONSTANT)
    residual = diff-blur(diff)/np.maximum(blur(np.float32(valid)),1.e-7)[...,None]
    return np.where(valid,np.sqrt(np.einsum('ijk,ijk->ij',residual,residual)),0.)


def change(first,second,valid,step):
    """Excess discontinuity in a render relative to that same reference edge.

    A real fold can be sharp in both scans. Charge only additional contrast
    here. The pointwise comparisons still cover lost and displaced detail.
    """
    jump=np.zeros(valid.shape,np.float32)
    pairs=np.zeros(valid.shape,bool)
    vector=first.ndim==3
    for axis in (0,1):
        a,b=((slice(None,-step),slice(None)),(slice(step,None),slice(None))) if not axis else (
            (slice(None),slice(None,-step)),(slice(None),slice(step,None)))
        both=valid[a]&valid[b]
        if vector:
            def distance(v):
                d=v[b]-v[a]
                return np.sqrt(np.einsum('ijk,ijk->ij',d,d))
            e=distance(second)-distance(first)
        else:
            e=abs(second[b]-second[a])-abs(first[b]-first[a])
        jump[a]=np.maximum(jump[a],np.where(both,e,0.))
        pairs[a]|=both
    return jump,pairs


def returns(coverage,added,window):
    """Mark endpoints of short runs bounded by the other surface.

    A single clean change of source does not qualify. A hole breaks the
    run, and a real edge can still justify two changes. This is a review
    location, not by itself a failing measurement.
    """
    if window<1:raise ValueError('Expected a positive window')
    found=np.zeros_like(coverage,bool)
    for axis in (0,1):
        inside=np.swapaxes(coverage,axis,1)
        layer=np.swapaxes(added,axis,1)
        out=np.swapaxes(found,axis,1)
        both=inside[:,1:]&inside[:,:-1]
        transitions=both&(layer[:,1:]!=layer[:,:-1])
        y,x=np.nonzero(transitions|(~both&(inside[:,1:]|inside[:,:-1])))
        if len(x)<2:continue
        real=transitions[y,x]
        use=(y[1:]==y[:-1])&(np.diff(x)<=window)&real[:-1]&real[1:]
        j=np.flatnonzero(use)
        out[y[j],x[j]+1]=True
        out[y[j],x[j+1]]=True
    return found


def boundary_errors(valid,layer,target,actual):
    """One-sided differences on exactly the pairs crossing the join.
    Measure signed gradient disagreement, including a reversed edge.
    """
    seen=np.zeros(valid.shape,bool)
    mismatch=np.zeros(valid.shape,'f')
    for axis in (0,1):
        a,b=((slice(None,-1),slice(None)),(slice(1,None),slice(None))) if not axis else (
            (slice(None),slice(None,-1)),(slice(None),slice(1,None)))
        use=valid[a]&valid[b]&(layer[a]!=layer[b])
        jump=(actual[a][use]-actual[b][use])-(target[a][use]-target[b][use])
        value=np.linalg.norm(jump,axis=-1) if jump.ndim==2 else np.abs(jump)
        for sl in (a,b):
            seen[sl]|=use
            mismatch[sl][use]=np.maximum(mismatch[sl][use],value)
    return mismatch,seen


def components(mask,n=8):
    count,l,boxes,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    ranks=np.argsort(-boxes[1:,4],kind='stable')[:n]+1
    return dict(pixels=int(mask.sum()),components=count-1,largest=boxes[ranks].tolist())


def peaks(values,valid,radius,*,count=6,clip=None):
    """Pick disjoint concentrations of error, including thin lines.

    Use energy over a neighbourhood. A noisy pixel cannot determine what
    to review. Ranking caps affect only navigation, never the statistics.
    """
    h,w=valid.shape
    radius=max(1,min(radius,(h-1)//2,(w-1)//2))
    field=np.where(valid,np.abs(values),0.).astype('f')
    if clip is not None:field=np.minimum(field,clip)
    area=2*radius+1
    energy=cv2.boxFilter(field**2,-1,(area,area),normalize=False,borderType=cv2.BORDER_CONSTANT)
    boxes=[]
    for _ in range(count):
        y,x=np.unravel_index(energy.argmax(),energy.shape)
        if energy[y,x]<=1.e-6:break
        ys=slice(max(0,y-radius),min(y+radius+1,h))
        xs=slice(max(0,x-radius),min(x+radius+1,w))
        weights=field[ys,xs]**2
        if weights.sum()<1.e-6:break
        a=np.arange(xs.start,xs.stop)
        b=np.arange(ys.start,ys.stop)
        cx=int(np.rint(np.average(a,weights=weights.sum(0))))
        cy=int(np.rint(np.average(b,weights=weights.sum(1))))
        boxes.append([cx,cy])
        # Suppress the whole inspected neighbourhood for the next pick.
        energy[max(cy-2*radius,0):cy+2*radius+1,max(cx-2*radius,0):cx+2*radius+1]=0.
    return boxes


def projected_spans(positions, triangles, hit):
    """Longest image-axis span of the visible face at each pixel, in native pixels."""
    field = np.zeros(hit.shape, np.float32)
    pixels = np.flatnonzero(hit >= 0)
    for start in range(0, len(pixels), 131072):
        index = pixels[start:start+131072]
        vertices = positions[triangles[hit.flat[index]], :2]
        field.flat[index] = np.ptp(vertices, axis=1).max(axis=1)
    return field


def pair(depth,rendered,normal,pred,geometry,domain,covered,depth_valid,normal_valid,span_px,*,full=True,subpixels=None,extension=None,footprint=None,extent=None):
    """No registration, image-space correction or per-candidate calibration."""
    hit=domain&covered
    zd=hit&depth_valid
    nd=hit&normal_valid
    delta=np.float32(rendered-depth)
    error=angle(pred,normal)
    reference=depth[domain&depth_valid]
    q1,q3=np.percentile(reference,[25,75])
    # Isolated invalid palette values may be metres away. Keep those
    # errors in the statistics but cap their influence on review order.
    # A perfectly flat reference can still have a real discrepancy. With
    # zero interquartile range use no cap instead of crushing every error.
    limit=float(q3-q1) if q3>q1 else np.inf
    weird=domain&depth_valid&((depth<q1-3*limit)|(depth>q3+3*limit))
    result=dict(domain=int(domain.sum()),covered=int(hit.sum()),
                coverage=float(hit.sum()/max(1,domain.sum())),missed=components(domain&~covered),
                spill=components(~domain&covered),absentDepth=int((domain&~depth_valid).sum()),
                absentNormal=int((domain&~normal_valid).sum()),rangeOutliers=int(weird.sum()),
                depth=stats(delta[zd]),normal=stats(error[nd]),steps={},focus={})
    geo=None
    radius=max(3,round(span_px*.11))
    if geometry is not None:
        geo=angle(geometry,normal)
        result['surface']=stats(geo[nd])
    focus=result['focus']
    def spot(cx,cy):
        reach=max(1,round(span_px*.29))
        rect=[max(0,cx-reach),max(0,cy-reach),min(cx+reach+1,domain.shape[1]),min(cy+reach+1,domain.shape[0])]
        x,y,u,v=rect
        roi=np.s_[y:v,x:u]
        return dict(x=cx,y=cy,box=[x,y,u-x,v-y],missed=int((domain[roi]&~covered[roi]).sum()),
                    spill=int((~domain[roi]&covered[roi]).sum()),
                    depth=stats(delta[roi][zd[roi]]),normal=stats(error[roi][nd[roi]]),
                    surface=stats(geo[roi][nd[roi]]) if geo is not None else None)

    def locate(name,field,valid,clip,count=6,spacing=1.):
        focus[name]=[spot(*p) for p in peaks(field,valid,round(radius*spacing),count=count,clip=clip)]

    def pinpoint(row,mask,field):
        # Keep a small number of original sample centres per focus area.
        # Spatially spread them along the line rather than marking every ray.
        x,y,w,h=row['box']
        roi=np.s_[y:y+h,x:x+w]
        valid=mask[roi]
        local=np.where(valid,field[roi],0.).astype('f')
        row['events']=int(valid.sum())
        row['markers']=[]
        padding=max(2,round(span_px*.013))
        for _ in range(32):
            i,j=np.unravel_index(local.argmax(),local.shape)
            if local[i,j]<=0:break
            row['markers'].append([int(x+j),int(y+i)])
            local[max(0,i-padding):i+padding+1,max(0,j-padding):j+padding+1]=0.

    if geometry is not None:
        # Keep the existing ten-degree chord for review, not acceptance.
        sigma=max(1.,.012*span_px)
        threshold=2*np.sin(np.deg2rad(5.))
        signal=crease_signal(normal,geometry,nd,sigma)
        creases=nd&(signal>threshold)
        result['creases']=dict(sigmaPx=float(sigma),chord=float(threshold),
                               samples=int(nd.sum()),residual=stats(signal[nd]),
                               regions=components(creases))
        locate('creases',signal,creases,1.,count=12,spacing=1.65)
        for rec in focus['creases']:
            pinpoint(rec,creases,signal)

    if extent is not None:
        if extent.shape != domain.shape or not np.isfinite(extent[hit]).all():
            raise ValueError('Projected widths must refer to this camera')
        # Native stamps are one pixel wide. A long projected face is only a
        # review location when there is also a direction mismatch. No effect
        # on geometry, admission, scoring support or previous locks.
        discrepant = np.maximum(geo, error) if geo is not None else error
        long = hit & (extent > 6.)
        stretched = long & nd & (discrepant > 10.)
        signal = np.log1p(extent) * np.minimum(90., discrepant)
        result['stretch'] = dict(widthPx=6, degrees=10, projected=components(long),
                                 regions=components(stretched), span=stats(extent[hit]))
        locate('stretch', signal, stretched, 500., count=12, spacing=1.65)
        for rec in focus['stretch']:
            pinpoint(rec, stretched, signal)
            x, y, w, h = rec['box']
            ids = np.s_[y:y+h, x:x+w]
            rec['longestPx'] = float(extent[ids][stretched[ids]].max(initial=0.))

    if subpixels is not None:
        misses,interior,tests=subpixels
        if interior.shape!=domain.shape or misses.shape!=domain.shape or np.any(interior&~domain):
            raise ValueError('Different interior sample frame')
        if np.any(misses>tests) or tests<1:raise ValueError('Invalid sample count')
        cut=(misses>0)&interior
        result['seams']=dict(samples=int(interior.sum())*tests,missed=int(misses[interior].sum()),
            excludedRim=int((domain&~interior).sum()),nativeMissed=int((~covered&interior).sum()),
            fullMiss=int((cut & (misses==tests)).sum()),partial=int((cut & (misses<tests)).sum()),
            perPixel=tests,regions=components(cut))
        # A lattice can miss narrow openings. Preserve the original counts,
        # but navigate to all cracks measured by polygon subtraction as well.
        area = None
        signal = misses.astype('f') / tests
        if footprint is not None:
            xy, values = footprint
            xy = np.asarray(xy)
            values = np.asarray(values)
            if (xy.shape != (len(values),2) or not np.isfinite(xy).all()
                    or not np.isfinite(values).all() or np.any((values <= 0) | (values > 1))):
                raise ValueError('Invalid open areas')
            x,y = np.floor(xy+.5).astype(int).T
            if (np.any(x<0) or np.any(y<0) or np.any(x>=domain.shape[1])
                    or np.any(y>=domain.shape[0]) or not np.all(interior[y,x])):
                raise ValueError('Footprint outside the measured interior')
            area = np.zeros_like(signal)
            area[y,x] = values
            if np.count_nonzero(area)!=len(values):raise ValueError('Repeated footprint')
            result['seams'].update(openArea=float(values.sum(dtype=float)),
                                   touched=len(values),largestOpening=float(values.max(initial=0.)))
            cut |= area>0
            signal=np.maximum(area,signal)
        # Scale the navigation scores only. Keep the unrounded area for each crop.
        scale=max(float(signal.max()),1.e-20)
        locate('gaps',np.sqrt(signal/scale),interior,None,count=12,spacing=1.65)
        for rec in focus['gaps']:
            x,y,w,h=rec['box']
            roi=np.s_[y:y+h,x:x+w]
            rec['interiorGaps']=int(misses[roi][interior[roi]].sum())
            rec['interiorSamples']=int(interior[roi].sum())*tests
            if area is not None:rec['openArea']=float(area[roi].sum(dtype=float))
            pinpoint(rec,cut,signal)
        focus['gaps'].sort(key=lambda row:-row.get('openArea',row['interiorGaps']))

    locate('outline',domain!=covered,domain|covered,1.)
    locate('depth',delta,zd,limit)
    locate('normal',error,nd,90.)
    if geo is not None:locate('surface',geo,nd,90.)
    if full:
        result['magnitude']=dict(
            depthMm={str(t):components(zd&(abs(delta)>t)) for t in (1,3,6)},
            normalDegrees={str(t):components(nd&(error>t)) for t in (10,20,45)})
        if geo is not None:
            result['magnitude']['surfaceDegrees']={str(t):components(nd&(geo>t)) for t in (10,20,45)}
    for step in ((1,4,16) if full else (1,)):
        jump,pairs=change(depth,rendered,zd,step)
        extra,both=change(normal,pred,nd,step)
        # Chord of two unit directions at 10 degrees, also sensitive to
        # sudden changes in the length of the supplied normal codes.
        threshold=2*np.sin(np.deg2rad(5.))
        s=dict(depth=stats(jump[pairs]),normal=stats(extra[both]),
               depthOver1mm=components(pairs&(jump>1.)),normalOver10Chord=components(both&(extra>threshold)))
        if step==1:
            locate('rangeEdge',jump,pairs,limit*.25)
            locate('mapEdge',extra,both,1.)
        if geometry is not None:
            edges,good=change(normal,geometry,nd,step)
            s['surface']=stats(edges[good])
            s['surfaceOver10Chord']=components(good&(edges>threshold))
            if step==1:
                locate('surfaceEdge',edges,good,1.)
        if step==1 and extension is not None:
            # Search actual transitions between the retained and new surfaces.
            # No labels or expected seam locations are supplied by the solver.
            first=np.uint8(covered&~extension)
            last=np.uint8(covered&extension)
            kernel=np.ones((3,3),'uint8')
            join=hit&(cv2.dilate(first,kernel)>0)&(cv2.dilate(last,kernel)>0)
            valid=join&(pairs|both)
            signal=np.maximum(np.where(pairs,np.minimum(jump,3.),0.),
                              np.where(both,np.minimum(extra/threshold,3.),0.))
            if geometry is not None:
                signal=np.maximum(signal,np.where(good,np.minimum(edges/threshold,3.),0.))
            abrupt=valid&(signal>1.)
            locate('joins',signal,abrupt,3.,count=12,spacing=1.65)
            for rec in focus['joins']:
                pinpoint(rec,abrupt,signal)
                x,y,w,h=rec['box']
                roi=np.s_[y:y+h,x:x+w]
                rec['joinSamples']=int(valid[roi].sum())
                rec['joinDepth']=stats(jump[roi][(join&pairs)[roi]])
                rec['joinNormal']=stats(extra[roi][(join&both)[roi]])
                if geometry is not None:rec['joinSurface']=stats(edges[roi][(join&good)[roi]])
            result['joins']=dict(samples=int(valid.sum()),newSurface=int((extension&hit).sum()),
                abrupt=components(abrupt),depth=stats(jump[join&pairs]),
                normal=stats(extra[join&both]))
            # Audit the signed jump on the crossing itself. Keep these
            # counts separate from the older 3x3 neighbourhood detector.
            depth_jump,depth_ok=boundary_errors(zd,extension,depth,rendered)
            code_jump,code_ok=boundary_errors(nd,extension,normal,pred)
            exact=depth_ok|code_ok
            bad_depth=depth_ok&(depth_jump>1.)
            bad_code=code_ok&(code_jump>threshold)
            reverse=returns(hit,extension,max(1,round(span_px/16)))
            info=dict(samples=int(exact.sum()),depth=stats(depth_jump[depth_ok]),
                      normal=stats(code_jump[code_ok]),depthDisagreement=int(bad_depth.sum()),
                      normalDisagreement=int(bad_code.sum()),window=max(1,round(span_px/16)))
            strength=np.maximum(depth_jump,code_jump/threshold)
            if geometry is not None:
                surf_jump,mesh_ok=boundary_errors(nd,extension,normal,geometry)
                info.update(surface=stats(surf_jump[mesh_ok]),
                            surfaceDisagreement=int((mesh_ok&(surf_jump>threshold)).sum()))
                strength=np.maximum(strength,surf_jump/threshold)
            review=reverse&exact&(strength>1.)
            info.update(returns=components(reverse),conflicts=components(review))
            result['joins']['crossing']=info
            locate('overlap',strength,review,3.,count=10,spacing=1.65)
            for rec in focus['overlap']:pinpoint(rec,review,strength)
        result['steps'][str(step)]=s
    return result

