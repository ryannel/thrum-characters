"""Reproducible print plates. See render.py for projection and material."""
import argparse
from render import (HERE,CACHE,BG,DIM,TEXT,MINT,GOLD,SKY,FIRE,LOSS,Image,ImageDraw,
                    label,export,page,Source,fit,frame,extract,read,np,check_export)
from clay.verify import Rig
from scipy.ndimage import gaussian_filter1d
from trace import X,Y,sections,profile
from failure import depths


def note(im,x,y,s,width,color=DIM):
    label(im,(x+width/2,y),s,19,color,'bold','ma')


def percent(row):
    return f"{100*row['within']:.1f}%"


def caption(im,y):
    width = im.width-72
    draw = ImageDraw.Draw(im)
    keys = [(SKY,'Farther'),((235,233,215),'Near zero'),(FIRE,'Closer'),(LOSS,'No comparison'),(GOLD,'No source')]
    for i,(ink,s) in enumerate(keys):
        x = 36+i*width//5
        draw.rounded_rectangle((x,y,x+22,y+22),radius=3,fill=ink)
        label(im,(x+33,y),s,18,TEXT,'bold')
    label(im,(36,y+36),'Colours saturate at ±3 tolerances. Magenta counts as failure, including lost neighbours in relief tests. Nearer depth is lighter.',18,DIM)


def matrix(source,mode):
    name = source.name
    saved = source.target=='saved'
    w,h,gap = (338,368,10) if mode=='range' else (382,412,10)
    if mode=='range':
        cols = ['Measured depth','Rendered depth','Signed error','Local relief error','Fine relief error']
        title = 'Depth and relief on the exported surface'
        sub = 'Absolute, 6 mm and 1.5 mm bands     /     Limits of 2.896, 0.800 and 0.482 mm     /     Percent within each limit'
    else:
        cols = ['Measured depth' if source.old else 'Reference','Baseline 75','Four views','Ten views']
        if not saved:
            cols[1] = 'Depth off'
        title = 'Four independent views'
        sub = ('Same legacy targets for every column. ' if saved else 'Same new targets for every column. ')
        sub += ('Geometry-only sheet. No pigment shown.' if source.old else
                'Plain clay from the imported skin and eye inserts. Identical cameras and lighting.')
    rows = source.main
    W = 72+len(cols)*(w+gap)-gap
    H = 208+len(rows)*(h+68)+(93 if mode=='range' else 16)
    im = page(W,H,name+'    /    '+('Saved observations' if saved else 'One portrait')+
              '    /    Eye clearance checked on study 78 exports',title,sub)
    method = 'ten-checked' if saved else 'direct-checked'
    group = (['legacy','four-checked','ten-checked'] if saved else
             ['directOff-checked','directFour-checked','direct-checked'])
    for i,head in enumerate(cols):
        note(im,36+i*(w+gap),164,head,w,MINT)
    for j,key in enumerate(rows):
        y = 199+j*(h+68)
        size = (w,h)
        box = fit(source.shape(key),size)
        def put(i,bmp,caption,*,native=True,ink=DIM):
            x = 36+i*(w+gap)
            im.paste(extract(bmp,box,size) if native else bmp,(x,y))
            note(im,x,y+h+12,caption,w,ink)
        if mode=='range':
            row = source.report(method,key)
            put(0,source.depth(key),source.view_title(key),ink=TEXT)
            put(1,source.depth(key,method),f"Hits  {100*row['depth']['coverage']:.2f}%")
            for i,k in enumerate(('depth','local','fine')):
                put(2+i,source.error(key,method,k),percent(row[k]))
        else:
            put(0,source.source(key),source.view_title(key),ink=TEXT)
            for i,k in enumerate(group):
                stat = source.report(k,key)['depth']
                med = 'missing' if stat['median'] is None else f"{stat['median']:.2f} mm"
                put(1+i,source.clay(key,k,box,size),f"{med}   ·   {percent(stat)} within",native=False)
    if mode=='range':
        caption(im,H-90)
    else:
        label(im,(36,H-45),'Median absolute depth error and share within 2.896 mm. Missing hits fail. The fixed neck cut exposes the unclosed edge of the scan.',18,DIM)
    export(im,HERE/name/f'{source.target}-{mode}.jpg')


def comparison(name):
    s = Source(name)
    w,h = 416,500
    gap = 10
    labels = ['Original','Baseline 75','Depth off','Four views','Ten views']
    methods = ('legacy','off','four','ten')
    W = 72+len(labels)*(w+gap)-gap
    H = 200+2*(h+44)+30
    im = page(W,H,name+'    /    Matched clay lighting    /    Before the eye clearance correction','Where the form changes',
              'All four exports on the original camera and a second measured angle. The lower reference is '+('depth only because the sheet failed colour review.' if s.old else 'the registered oblique cell.'))
    for i,key in enumerate(['front','left45']):
        size = (w,h)
        # Uniform print framing by the head scale. The full field is used for testing.
        view = s.camera(key)
        center = view.project(np.array([0.,-13.,-68.]))[:2]
        box = frame(center,view.scale*207,size)
        y = 194+i*(h+48)
        for j,k in enumerate(['source',*methods]):
            x = 36+j*(w+gap)
            if not i:
                note(im,x,y-35,labels[j],w,MINT)
            if k=='source':
                tile = extract(s.source(key),box,size)
                bottom = 'Portrait' if not i else 'Depth only' if s.old else 'Turnaround'
            else:
                tile = s.clay(key,k,box,size)
                row = s.report(k,key)['depth']
                bottom = f"{row['median']:.2f} mm   ·   {percent(row)} within"
            im.paste(tile,(x,y))
            note(im,x,y+h+10,bottom,w)
    label(im,(36,H-30),'Median absolute error on all source rays. The crop is for inspection only. Every fit uses the same reference on each row.',17,DIM)
    export(im,HERE/name/'comparison.jpg')


def details(s,method='ten-checked'):
    """Macro panels. The obliques and poles are deliberately included."""
    saved = s.target=='saved'
    cols = ('Reference','Baseline 75','Ten views','Signed error','Fine relief error')
    if not saved:
        cols = ('Reference','Four views','Ten views','Signed error','Fine relief error')
    regions = [
        ('front','Bridge, tip and wings',['bridge','tip','wings','nostrils'],1.34),
        ('front','Eyelids',['lidB'],1.35),
        ('front','Lips',['lips'],1.26),
        ('left','Ear',['earB'],1.25),
        ('below','Jaw and nostrils',['underside','nostrils'],1.19),
        ('above','Crown',['crown'],1.08)]
    w,h,gap = 360,237,10
    W,H = 72+len(cols)*(w+gap)-gap,208+len(regions)*(h+55)+84
    im = page(W,H,s.name+'    /    '+('Saved observations' if saved else 'One portrait')+'    /    Eye clearance checked on study 78 exports',
        'Local relief at the measured positions',
        'Framing comes from the same pre-fit surface. '+
        ('Only the original portrait is shown in colour. Remaining references are depth.' if s.old else
         'The bottom two rows expose the underside and scalp, including the edge of the neck.'))
    for i,head in enumerate(cols):
        note(im,36+i*(w+gap),155,head,w,MINT)
    size = (w,h)
    for j,(key,title,sites,zoom) in enumerate(regions):
        y = 216+j*(h+55)
        if title=='Ear':
            u = s.report(method,key)['regions']
            sites = [max(('earA','earB'),key=lambda k:u[k]['interior'])]
        box = s.closeup(key,size,sites,zoom)
        label(im,(36,y-29),title+'    /    '+s.view_title(key),19,TEXT,'bold')
        for i,k in enumerate(['source','legacy' if saved else 'directFour-checked',method,'depth','fine']):
            if k=='source':
                tile = extract(s.source(key),box,size)
            elif k in ('depth','fine'):
                tile = extract(s.error(key,method,k),box,size)
            else:
                tile = s.clay(key,k,box,size,aa=3)
            im.paste(tile,(36+i*(w+gap),y))
    caption(im,H-86)
    export(im,HERE/s.name/f'{s.target}-detail.jpg')


def section(name):
    """The numerical ruler is evaluated only after each GLB has been written."""
    from trace import HEIGHTS,BOUNDS
    original = read(HERE/name/'section.json')
    stages = original['stages']
    xx = np.array(original['xMm'])
    for k in ('off','four','ten','direct'):
        z = depths(*Rig(check_export(name,k)).parts['Skin'])
        line = gaussian_filter1d(z[140:150,abs(X)<21].mean(0),3.)
        a = line-np.linspace(line[0],line[-1],len(line))
        rows = sections(z)
        stages[k] = dict(section=rows[2],widths=profile(rows),reliefMm=a)
        assert np.isclose(rows[2]['width'],read(HERE/name/'fits'/(k+'.json'))['sections']['GLB'][2]['width'])
    im = page(1710,1080,name+'    /    transverse diagnostic','A section 19 mm below the pupils',
        'Pupils 62.5 mm apart. The samples span ±21 mm, averaged over ten adjacent rows. Every column uses the same discrete ruler.')
    pen = ImageDraw.Draw(im)
    keys = ['front','atlasFront','legacy','ten']
    colors = [(133,181,255),(182,154,228),(248,173,110),MINT]
    heads = ['Portrait','Sheet front','Baseline 75','Ten views']
    for i,(k,ink,s) in enumerate(zip(keys,colors,heads)):
        x = 56+408*i
        pen.line((x,179,x+46,179),fill=ink,width=5)
        label(im,(x+62,165),s+f"   {stages[k]['section']['width']:.1f} mm",23,ink,'bold')
    for j in range(2):
        x0,y0 = 96+j*828,266
        w,h = 732,354
        transform = lambda x,y: (x0+(x+21)/42*w,y0+h-(y+(.10 if j else 3.))/(1.15 if j else 35.)*h)
        for x in (-20,-10,0,10,20):
            a = transform(x,0)[0]
            pen.line((a,y0,a,y0+h),fill=(49,65,71),width=1)
            label(im,(a,y0+h+8),str(x),18,DIM,'mono','ma')
        for y in ([0.,.25,.5,.75,1.] if j else [0,5,10,15,20,25,30]):
            b = transform(0,y)[1]
            important = j and y==.5
            pen.line((x0,b,x0+w,b),fill=(137,152,150) if important else (49,65,71),width=2 if important else 1)
            label(im,(x0-12,b),(str(round(100*y))+'%' if j else str(y)),17,TEXT if important else DIM,'mono','rm')
        label(im,(x0,y0-45),'Share of peak relief' if j else 'Height over the chord in mm',23,TEXT,'bold')
        for k,ink in zip(keys,colors):
            line = np.asarray(stages[k]['reliefMm'])
            if j:
                line = line/line.max()
                keep = np.flatnonzero(line>.5)
                for index in keep[[0,-1]]:
                    a,b = transform(xx[index],.5)
                    pen.ellipse((a-5,b-5,a+5,b+5),fill=ink)
            pen.line([transform(x,y) for x,y in zip(xx,line)],fill=ink,width=4,joint='curve')
        label(im,(x0+w/2,658),'Lateral distance in mm',18,DIM,'normal','ma')
    label(im,(36,707),'Width at half relief across seven sections',26,TEXT,'serif')
    columns = [('Below pupils',HEIGHTS,None),('Half chord',BOUNDS,None),
               ('Portrait',stages['front']['widths'],colors[0]),('Sheet',stages['atlasFront']['widths'],colors[1]),
               ('Landmarks',stages['landmarks']['widths'],DIM),('Baseline',stages['legacy']['widths'],colors[2]),
               ('Depth off',stages['off']['widths'],DIM),('Four',stages['four']['widths'],DIM),
               ('Ten',stages['ten']['widths'],colors[3]),('New sheet¹',stages['direct']['widths'],DIM)]
    pen.rectangle((36,844,1672,872),fill=(38,62,64))
    for j,(s,vals,ink) in enumerate(columns):
        x = 119+j*163
        label(im,(x,757),s,19,ink or TEXT,'bold','ma')
        for i,value in enumerate(vals):
            label(im,(x,790+29*i),str(value) if not ink else f'{value:.1f}',20,ink or TEXT,'mono','ma')
    label(im,(36,1019),'Model-scale estimates in mm. The dots mark the outermost 0.2 mm samples above half the peak. ¹One portrait and the replacement sheet only.',19,DIM)
    export(im,HERE/name/'section.jpg')


def orbit(source,method,*,save_as=None):
    """Ten pairs in the supplied order, with recovered angle labels."""
    size = 346,365
    w,h = size
    W = 72+5*w+4*10
    H = 202+2*(h*2+86)
    im = page(W,H,source.name+'    /    '+('Saved plate' if source.target=='saved' else 'Replacement plate')+'    /    Eye clearance checked',
        'Ten recovered cameras',
        'Each pair shows '+('depth only from the restricted atlas' if source.old else 'a source cell')+
        ' above the same import. Angles are estimated azimuth and elevation, rounded to the nearest degree.')
    for i,key in enumerate(source.ring):
        x = 36+i%5*(w+10)
        y = 201+(i//5)*(h*2+86)
        title = 'Front' if not i else source.view_title(key)
        note(im,x,y-37,title,w,MINT)
        box = fit(source.shape(key),size)
        im.paste(extract(source.source(key),box,size),(x,y))
        im.paste(source.clay(key,method,box,size),(x,y+h))
        pose = source.reg['views'][key]['pose']
        note(im,x,y+h*2+12,f"{-pose[3]:.0f}°   /   {pose[4]:+.0f}°".replace('-0°','0°'),w)
    label(im,(36,H-45),'The rigid cameras do not correct a change in posture. Look for shifts in the eyes, neck, ears and jaw between each pair.',19,DIM)
    export(im,HERE/source.name/(save_as or f'{source.target}-orbit.jpg'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('people',nargs='+')
    parser.add_argument('--make',nargs='+',choices=['section','comparison','clay','range','detail','orbit'],
                        default=['section','comparison','clay','range','detail','orbit'])
    parser.add_argument('--target',choices=['saved','direct'])
    a = parser.parse_args()
    for person in a.people:
        if 'section' in a.make:
            section(person)
        if 'comparison' in a.make:
            comparison(person)
        for target in ([a.target] if a.target else ['saved','direct']):
            source = Source(person,target)
            method = 'ten-checked' if target=='saved' else 'direct-checked'
            for mode in ('clay','range'):
                if mode in a.make:
                    matrix(source,mode)
            if 'detail' in a.make:
                details(source,method)
            if 'orbit' in a.make:
                orbit(source,method)
