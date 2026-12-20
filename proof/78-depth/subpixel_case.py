"""Keep a minimal geometric witness of the two failed silhouette centres."""
from common import HERE, ROOT, save, sha, read, np
from render import page,export,label,ImageDraw,TEXT,BG,DIM,MINT,GOLD,FIRE
from cells import free, DENSE, MARGIN, draw, Cells
from subpixel import coverage


def triangle(b):
    ink = (51,85,87)
    im = page(1420,740,'Sampling at a silhouette',
              'A triangle can cross a cell without covering its centre',
              'The same surface point in a left oblique and the front camera. The unit grid is the native detector.')
    draw=ImageDraw.Draw(im)
    for j,key in enumerate(('source','front')):
        r=b[key]
        x0=38+690*j
        x,y=np.floor(np.array(r['point'][:2])+.5).astype(int)
        left,top=x-13,y-7
        h,w=11,16
        def xy(p):
            return (x0+(p[0]-left+.5)*40,205+(p[1]-top+.5)*40)
        label(im,(x0,163),'Left oblique' if not j else 'Frontal witness',23,MINT,'bold')
        for v in range(top,top+h):
            for u in range(left,left+w):
                p,q=xy((u-.5,v-.5)),xy((u+.5,v+.5))
                actual=[u,v] in r['sampled']
                draw.rectangle((p,q),fill=ink if actual else BG,outline=(75,92,96))
                xx,yy=xy((u,v))
                col=MINT if actual else (95,111,118)
                draw.ellipse((xx-2,yy-2,xx+2,yy+2),fill=col)
        a=[xy(p) for p in r['triangle']]
        assert all(x0<=u<=x0+40*w and 205<=v<=205+40*h for u,v in a)
        draw.line(a+[a[0]],fill=GOLD,width=3)
        xx,yy=xy(r['point'])
        draw.ellipse((xx-8,yy-8,xx+8,yy+8),fill=FIRE,outline=TEXT,width=2)
        label(im,(x0,671),f'Native point ({r["point"][0]:.3f}, {r["point"][1]:.3f})',18,DIM,'mono')
    label(im,(36,707),'Green cells have a foreground centre. Gold marks the same triangle. Red marks the projected point.',17,TEXT)
    export(im,HERE/'control/subpixel.jpg')


def run():
    _,_,t,_,_,v,_=free.problem()
    used,inv=np.unique(t,return_inverse=True)
    v,t=v[used],inv.reshape(t.shape)
    v=v-.5*(v.min(0)+v.max(0))
    views = {k:draw(v,t,k,-45*i,0.,0.,2.) for i,k in enumerate(DENSE[:8])}
    old=read(HERE/'control/cells-centres.json')
    exact=read(HERE/'control/cells.json')
    report = dict(centre=sha(HERE/'control/cells-centres.json'),cell=sha(HERE/'control/cells.json'),
                  edgeCode=sha(HERE/'subpixel.py'),samples=[])
    assert old['program']==sha(HERE/'revisions/cells_centres.py')
    for key in ('left45','right45'):
        src=views[key]
        hit,_,_=src.render(v,t)
        y,x=np.where(src.valid)
        world=src.camera.unproject(np.column_stack((x,y,src.z[y,x])))
        tests = {k:Cells.from_mask(o.camera,o.foreground,pixels=MARGIN) for k,o in views.items() if k!=key}
        bad=~np.logical_and.reduce([c.contains(world) for c in tests.values()])
        assert bad.sum()==old['cases']['head']['cameras'][key]['bounded-ring']['impossible']==1
        assert exact['cases']['head']['cameras'][key]['bounded-ring']['impossible']==0
        p=world[bad][0]
        tri=hit[y[bad],x[bad]][0]
        row=dict(view=key,triangleIndex=int(tri),world=p)
        for tag,o in [('source',src),('front',views['front']),('rear',views['rear'])]:
            proj=o.camera.project(v)
            full=coverage(proj,t,o.foreground)
            h,w=o.foreground.shape
            point=o.camera.project(p)
            a,b=np.floor(point[:2]+.5).astype(int)
            assert full[b,a] and bool(o.foreground[b,a])==(tag=='source')
            if tag!='source':
                assert not tests[tag].contains(p[None,:])[0]
                assert Cells.from_mask(o.camera,full).contains(p[None,:])[0]
            rr,cc=np.where(o.foreground)
            distance=np.hypot(cc-point[0],rr-point[1])
            near=(abs(cc-a)<=16)&(abs(rr-b)<=11)
            row[tag]=dict(point=point,triangle=proj[t[tri]],nearestCentre=float(distance.min()),
                      cell=[int(a),int(b)],size=[w,h],sampled=np.column_stack((cc[near],rr[near])).tolist())
        report['samples'].append(row)
        print(key,tri,'projected',row['front']['point'],'nearest',row['front']['nearestCentre'])
    triangle(report['samples'][0])
    save(HERE/'control/subpixel.json',report)


if __name__=='__main__':
    run()
