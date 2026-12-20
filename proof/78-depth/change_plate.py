"""Compare the final two silhouette trials with identical rays and windows."""
from common import HERE,read,sha,np,save
from render import Source,Clay,page,label,frame,extract,export,ImageDraw,TEXT,DIM,MINT,SKY,FIRE,GOLD,BG,Image
from additional import records
from turnaround.fields import measurement
from native_peers import codes,policy,CATEGORIES
from clay import score
from depth.evaluate import residual,patches
from transitions import compare

SAMPLES = [('saved','atlasFront','tip','Saved sheet   /   front   /   tip'),
           ('direct','rear','crown','Replacement sheet   /   back   /   crown')]


def example(kind,key,region,size):
    source = Source('orla',kind)
    view = measurement(source.native,key,source.raw)
    domain = source.domain(key)[0]
    origin,crop,selection = score.windows(view,source.fixture,domain)[region]
    y,x = np.shape(selection)
    w = max(x,y*size[0]/size[1])
    box = frame(np.array(origin)+(np.array([x,y])-1)/2,w*1.16,size)
    tiles = [extract(source.source(key),box,size)]
    roi = np.zeros_like(domain)
    roi[crop] = selection
    mask = roi & view.valid
    peer_data = read(HERE/'orla'/(kind+'-peers.json'))
    assert peer_data['settings']==policy('orla',kind)
    group = codes('orla',kind,key,peer_data)
    assert np.array_equal(group!=255,view.valid)
    limit = peer_data['settings']['tolerance']
    results = dict(sheet=kind,view=key,region=region,tolerance=limit,valid=int(mask.sum()),
                   omitted=int((roi&~view.valid).sum()),box=box,methods={})
    errors = []
    for trial in ('reserve','hull'):
        path,report,_,_ = records('orla',kind,trial)
        assert sha(path)==report['glb']
        card = report['views'][key]['regions'][region]
        data = card['depth']
        assert card['sourceMissing']==results['omitted'] and data['tolerance']==limit
        geom = source.fixture.geometry(path)[0]
        tiles.append(Clay(geom).draw(view.camera,box,size))
        hit,_,z = view.render(*geom)
        err = residual(view,hit,z)
        assert (mask&(abs(err)<=limit)).sum()==data['agreeing']
        results['methods'][trial] = dict(asset=sha(path),within=data['within'],agreeing=data['agreeing'])
        errors.append(err)
    gain,lost,near,far,missing = compare(*errors,mask,limit)
    assert not missing.any()
    for i,category in enumerate(('all',*CATEGORIES)):
        members = mask if not i else mask&(group==i-1)
        n = int(members.sum())
        stats = dict(valid=n)
        results[category] = stats
        for label_,change in zip(('gained','lost','near','far'),(gain,lost,near,far),strict=True):
            use = members & change
            stats[label_] = dict(pixels=int(use.sum()),**patches(use))
        if (members&lost).any():
            # Largest excess against the common tolerance in this population.
            y0,x0 = np.unravel_index(np.argmax(np.where(members&lost,abs(errors[1]),-np.inf)),mask.shape)
            goal = float(view.z[y0,x0])
            sample = dict(x=x0,y=y0,group=CATEGORIES[group[y0,x0]],source=goal,
                          reserve=goal+float(errors[0][y0,x0]),hull=goal+float(errors[1][y0,x0]))
            stats['witness'] = sample
    assert sum(results[c]['lost']['pixels'] for c in CATEGORIES)==int(lost.sum())
    for selected in (mask,mask&(group==1)):
        color = np.full((*mask.shape,3),BG,np.uint8)
        color[roi] = (51,61,68)
        color[selected] = (121,136,140)
        color[selected&gain] = MINT
        color[selected&near] = FIRE
        color[selected&far] = SKY
        color[roi&~view.valid] = GOLD
        tiles.append(extract(Image.fromarray(color),box,size))
    return tiles,results


def main():
    w,h,gap = 385,296,13
    im = page(72+5*w+4*gap,1138,'Orla    /    acceptance by region',
              'Local losses after a profile correction',
              'Both exports cover the same previously measured samples. Colour marks pixels crossing the frozen depth tolerance between the two fits.')
    for j,title in enumerate(('Source','Before   /   coverage fit','After   /   paired profiles',
                              'All measured pixels','Independent support')):
        label(im,(36+(w+gap)*j+w/2,165),title,21,MINT,'bold','ma')
    output = []
    for i,(kind,cam,roi,title) in enumerate(SAMPLES):
        tiles,data = example(kind,cam,roi,(w,h))
        output.append(data)
        y = 201+411*i
        for j,tile in enumerate(tiles):
            im.paste(tile,(36+j*(w+gap),y))
        bottom = y+h+15
        label(im,(36,bottom),title,23,TEXT,'bold')
        for j,m in enumerate(('reserve','hull'),1):
            d = data['methods'][m]
            label(im,(36+(w+gap)*j+w/2,bottom),f"{d['within']*100:.2f}%  within tolerance",21,TEXT,'bold','ma')
        label(im,(36,bottom+34),f"{data['valid']:,} measured   ·   {data['omitted']:,} unavailable",19,DIM)
        for j,k in enumerate(('all','supported'),3):
            d = data[k]
            pos = 36+j*(w+gap)+w/2
            label(im,(pos,bottom),f"{d['lost']['pixels']:,} lost   ·   {d['gained']['pixels']:,} gained",21,TEXT,'bold','ma')
            label(im,(pos,bottom+34),f"on {d['valid']:,} fixed pixels",19,DIM,'normal','ma')
        print(kind,cam,roi,data['all']['lost'],data['supported']['lost'],flush=True)
    legend = [(FIRE,'Now too near'),(SKY,'Now too far'),(MINT,'Now within tolerance'),
              ((121,136,140),'Unchanged status'),((51,61,68),'Outside support'),(GOLD,'Unavailable')]
    draw = ImageDraw.Draw(im)
    for j,(color,title) in enumerate(legend):
        x,y = 36+j*340,1047
        draw.rectangle((x,y,x+20,y+20),fill=color)
        label(im,(x+32,y-1),title,20,TEXT,'bold')
    label(im,(36,1090),'Support requires at least one corroborating view and no contradictory view. Every measured pixel counts in the full test. The windows are fixed on the initial scaffold.',19,DIM)
    export(im,HERE/'orla/changes.jpg')
    save(HERE/'orla/changes.json',dict(program=sha(HERE/'change_plate.py'),examples=output))


if __name__=='__main__':
    main()
