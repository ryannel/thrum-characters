"""One physical cross-section through both injected signals, before and after GLB export."""
from common import HERE,CACHE,read,sha,np,save
from render import Source,BG,MINT,TEXT,DIM,GOLD,SKY,FIRE,ImageDraw,page,label,export
from compare import check_export
from intervention import FEATURES,intervention
from band_views import records,MODELS
from edit_variants import edited_path
from clay.registration import metric_view
import sys


def curves(name,kind):
    s = Source(name,kind)
    changes,diag,panels,reg = intervention(s.path,s.cal)
    main = MODELS[kind]
    report = read(HERE/name/'intervention'/(kind+'-extra.json'))
    assert diag==report['perturbations']
    key = 'front'
    slot = reg['views'][key]
    view = metric_view(key,panels[key],slot)
    assert np.allclose(view.camera.R,np.eye(3))
    span = s.fixture.span
    assert FEATURES['raised'][1]==FEATURES['recessed'][1]
    row = int(np.rint(view.camera.project([0.,FEATURES['raised'][1]*span,0])[1]))
    x = (np.arange(view.z.shape[1])-view.camera.offset[0])/view.camera.scale
    ok = (abs(x)<=.72*span)&view.valid[row]
    def render(path):
        i,_,z = view.render(*s.fixture.geometry(path)[0])
        assert (i[row,ok]>=0).all()
        return z[row,ok]
    input_change = changes[key]*slot['calibration']['scale']
    plot = dict(xMm=x[ok],view=key,row=row,camera=view.camera.record(),
                curves={'Requested':input_change[row,ok]},models={})
    for code,legend in [('legacy' if s.close else 'directOff','Study 75' if s.close else 'Depth off'),
                        ('checked','Ten'),('visibility','Visibility'),('chords','Directional')]:
        case = (read(HERE/name/'intervention/legacy.json') if code=='legacy' else report['versions'][code])
        if code in ('legacy','directOff','checked'):
            k = main+'-checked' if code=='checked' else code
            before,after = check_export(name,k),edited_path(name,k)
        else:
            before = records(name,main,code)[0]
            after = CACHE/name/'edits'/kind/code/'clay.glb'
        assert (sha(before),sha(after))==(case['base'],case['edited'])
        plot['models'][legend] = [case['base'],case['edited']]
        plot['curves'][legend] = render(after)-render(before)
    assert np.max(np.diff(plot['xMm']))<1.01/view.camera.scale
    return plot


def draw(kind):
    data = {n:curves(n,kind) for n in ('orla','arun')}
    save(HERE/('response-'+kind+'.json'),data)
    a = 'Saved maps, portrait camera' if kind=='saved' else 'Replacement maps, sheet front'
    img = page(1560,968,a,'How much of a depth edit survives export?',
        'A fixed row through the two forehead patches. Each line shows the change in first-hit depth after reloading the same rig with the edit.')
    d = ImageDraw.Draw(img)
    hues = (TEXT,FIRE,SKY,MINT,GOLD)
    for i,(tag,col) in enumerate(zip(data['orla']['curves'],hues,strict=True)):
        x = 340+i*215
        if i==4:
            for j in (0,19):
                d.line((x+j,182,x+j+11,182),col,4)
        else:
            d.line((x,182,x+29,182),col,4)
        label(img,(x+39,170),tag,19,col,'bold')
    for i,(n,r) in enumerate(data.items()):
        y = 247+340*i
        def X(x):
            return 320+(x+45)/90*1140
        def Y(z):
            return y+(3.5-z)*45
        label(img,(40,y+6),n.title(),34,TEXT,'serif')
        label(img,(40,y+57),f'Row {r["row"]}   ·   depth in mm',18,DIM)
        for val in range(-2,4):
            d.line((X(-45),Y(val),X(45),Y(val)),DIM if not val else (54,69,76),2 if not val else 1)
            label(img,(X(-45)-12,Y(val)),str(val),17,DIM,'mono','rm')
        for u in (-40,-30,-20,-10,0,10,20,30,40):
            d.line((X(u),Y(-2.5),X(u),Y(-2.5)+5),DIM)
            label(img,(X(u),Y(-2.5)+12),str(u),16,DIM,'mono','ma')
        for x in (-.38*62.5,.38*62.5):
            d.line((X(x),Y(3.5),X(x),Y(-2.5)),(82,98,97))
        for k,(samples,color) in enumerate(zip(r['curves'].values(),hues,strict=True)):
            assert samples.min()>-2.5 and samples.max()<3.5
            line = [(X(x),Y(v)) for x,v in zip(r['xMm'],samples,strict=True)]
            if k==4:
                for j in range(0,len(line)-1,4):
                    d.line(line[j:j+3],color,4)
            else:
                d.line(line,color,[6,4,6,4][k])
    label(img,(890,917),'Horizontal position from the frontal camera origin, model mm',18,DIM,anchor='ma')
    label(img,(40,917),'Positive is nearer.',18,DIM)
    export(img,HERE/('response-'+kind+'.jpg'))


if __name__=='__main__':
    for job in sys.argv[1:]:
        draw(job)
