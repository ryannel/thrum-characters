"""Compare the stored first hits, known inputs and independent range edits."""
from common import HERE,CACHE,ROOT,read,sha,np
from chord_report import cases,csvs,transfer
from report import num,pct,table
from reserve_fit import verify,SEAL,path
from compare import check_export
from chord_fit import path as previous
from render import Source,Clay,page,label,frame,extract,export,ImageDraw,TEXT,DIM,MINT,SKY,FIRE,GOLD
from retention_probe import samples
from turnaround.fields import measurement
from clay.verify import Rig


def plate(r):
    s = Source('orla','saved')
    station = read(HERE/'orla/ridge.json')
    cols = np.asarray(station['columns'])
    x,y = int(cols[2]),station['y']
    cam = s.camera('right')
    m = measurement(s.native,'right',s.raw,normals=True)
    im = page(1680,1032,'Orla    /    right camera    /    recovered clay',
              'How much of the ridge survives?',
              'The five dots mark one 12 mm chord. Positive height brings the centre sample nearer than the straight line through the ends.')
    draw = ImageDraw.Draw(im)
    methods = [('Measured',None,MINT),('Checked',check_export('orla','ten-checked'),FIRE),
               ('Directional',previous('orla','saved'),GOLD),('Coverage correction',path('orla','saved'),SKY)]
    size = 394,342
    box = frame([x,y+cam.scale*9],cam.scale*72,size)
    xs = np.asarray(station['profileColumns'])
    assert np.all(m.valid[y,xs])
    curves = []
    for i,(name,file,color) in enumerate(methods):
        x0,y0 = 34+407*i,202
        if file is None:
            tile = extract(s.source('right'),box,size)
            height = -station['byDepth']
            zz = m.z[y,xs]
        else:
            mesh = s.fixture.geometry(file)[0]
            tile = Clay(mesh).draw(cam,box,size,aa=2)
            v,t = Rig(file).parts['Skin']
            result = samples(m,v,s.fixture.cut,cols,y)
            height = result['height']
            h,_,z = m.render(*mesh)
            assert np.all(h[y,xs]>=0)
            zz = z[y,xs]
            ref = [r['baseline'],r['probes']['guarded']['tapered'],r['probes']['reserve']['export']][i-1]
            assert height==ref['height']
        curves.append((zz,color))
        im.paste(tile,(x0,y0))
        label(im,(x0,y0-37),name,size=24,style='bold',ink=color)
        label(im,(x0,y0+size[1]+13),f'Height {height:+.3f} mm',size=20,style='mono')
        yy = y0+size[1]*(y+.5-box[1])/box[3]
        for xx in x0+size[0]*(cols+.5-box[0])/box[2]:
            draw.ellipse([xx-3,yy-3,xx+3,yy+3],fill=(20,30,36),outline=color,width=2)
    a,b,p,q = 111,1622,657,915
    label(im,(34,602),'Depth towards the camera, mm',size=23,style='bold')
    def cx(u):
        return a+(b-a)*(u-xs[0])/(xs[-1]-xs[0])
    def cy(w):
        return q+(p-q)*(w-54.)/20.
    for value in (54,59,64,69,74):
        yy = cy(value)
        draw.line((a,yy,b,yy),fill=(59,74,79),width=1)
        label(im,(a-15,yy),str(value),anchor='rm',size=18,ink=DIM,style='mono')
    for mm in range(-15,16,3):
        xx = cx(x+mm*cam.scale)
        draw.line((xx,p,xx,q),fill=(59,74,79),width=1)
        label(im,(xx,q+15),str(mm),anchor='ma',size=18,ink=DIM,style='mono')
    for series,c in curves:
        yy = cy(series)
        assert yy.min()>=p and yy.max()<=q
        draw.line(list(zip(cx(xs),yy)),fill=c,width=3,joint='curve')
        for col in cols:
            u,w = cx(col),yy[col-xs[0]]
            draw.ellipse((u-4,w-4,u+4,w+4),fill=c)
    label(im,((a+b)/2,977),'Distance from the middle sample, mm',anchor='ma',size=20,ink=DIM)
    export(im,HERE/'orla/retention.jpg')


def pilots(lines):
    src = HERE/'orla/retention.json'
    r = read(src)
    assert r['design']==sha(SEAL) and r['row']==sha(HERE/'orla/ridge.json')
    plate(r)
    lines += ['## What restoring lost rays changes','',
        'On [Orla’s temple](directional.md), the checked export projects 2.389 mm above the chord. '
        'The depth and integrated normals put it within 0.16 mm of flat. The directional update lowers the '
        'projection, then the original coverage step undoes part of the change. It tapers the proposed '
        'motion around every restored triangle. A remote correction can suppress a useful update here.','',
        '![Same row in the colour reference, parent and two exported corrections](orla/retention.jpg)','',
        'Keep the earlier hits at float storage precision. Lock the three vertices of a supporting '
        'triangle wherever an earlier valid ray becomes empty. Solve for a smooth correction to the proposal '
        'using the energy of (M + s²L)ᵀ M⁻¹ (M + s²L), with lumped mass M, cotangent stiffness L and the '
        'original broad relief radius s = 6 mm. Add locks and render again until every old ray still hits. '
        'The constraints apply to coverage. Whether the right part of the surface is visible is a separate test.','',
        'The selected experiment also reserves one fine tolerance inside the absolute interval. A sample '
        'already within 2.896 mm gets a soft target at its old depth, pulled at most 0.482 mm towards the '
        'measurement if it would otherwise be near the limit. The source, valid mask and evaluation bounds '
        'stay fixed. This restraint on motion still has a cost on known data.','',
        '### Isolated trials on the saved Orla inputs','',
        'Heights and widths are model mm. The three intermediate heights precede any coverage restoration. '
        '“Taper” is the old directional export. “Restored” uses the new correction. “Initial loss” counts native '
        'rays that the proposal no longer hits. Every restored skin recovered all of them. The diagnostic '
        'changes below use the original eye inserts and are in percentage points relative to the checked ten-view '
        'fit. Only the selected method went through all export checks on all four sets.']
    rows = []
    methods = dict(cage='Early',coupled='Late',guarded='Guarded',metric='Measured weights',
                   reserve='Selected',votes='Selected plus votes')
    for trial,caption in methods.items():
        rec = r['probes'][trial]
        before = ' → '.join(num(step['height'],3) for step in rec['steps']) or num(rec['proposed']['height'],3)
        lost = [sum(i['lost'].values()) for i in rec['history']]
        assert not lost[-1] and rec['safety']['ok']
        rows.append([caption,before,num(rec.get('tapered',{}).get('height'),3),
                     num(rec['restored']['height'],3),f'{lost[0]:,}',num(rec['widths'][2],1),
                     *[f"{rec['changes'][k]['depth']:+.3f}" for k in ('atlasFront','left','rear','right','front')]])
    table(lines,['Trial','Before','Taper','Restored','Initial loss','Width','Front Δ','Left Δ','Back Δ',
                 'Right Δ','Portrait Δ'],rows,2)
    lines += ['The early proposal reduces the ridge most and loses over four points on the left. '
        'Measured weights combine the source-derived normal length, pixel-scale silhouette pressure '
        'and lower restraint on mismatching normals. They widen the bridge. Adding native visibility votes '
        'to the selected trial helps the sheet front and worsens the close portrait. These trials informed '
        'selection on Orla. Both people had already been studied.','',
        '[Original pilot log](checks/retention-pilots.txt) · [Consolidated replay](checks/retention-probe.txt) · '
        '[Step data](orla/retention.json) · [Frozen settings](reserve-design.json)','']


def clean(lines):
    lines += ['## Can this prevent exact recovery?','',
        'Yes. Holding the starting shape as the permanent reference for the soft restraint biases a clean '
        'solution. The [controlled replay](reserve_control.py) uses the same 2,756 free MakeHuman sites, '
        'facet normals and [independently measured precision](control/free-precision.json) as the earlier tests. '
        'Four views enter the fit. The fifth is withheld. Each cell counts valid interior rays after GLB readback.']
    records = {m:read(HERE/'control'/('reserve-'+m+'.json')) for m in ['fixed','moving','coverage']}
    rows = []
    for m,rec in records.items():
        assert rec['unchanged']==0. and rec['policy']==sha(SEAL)
        assert rec['precision']==sha(HERE/'control/free-precision.json')
        assert rec['start']==records['fixed']['start'] and rec['normals']==records['fixed']['normals']
        assert rec['passed']==(m!='fixed') and rec['maximumCorrectionMm']==0
        assert rec['sha256']==sha(CACHE/('reserve-control-'+m+'.glb'))
    for key in ('front','left','rear','right','held'):
        row = records['fixed']['start'][key]['depth']
        rows.append([key,num(row['tolerance'],7),f"{row['valid']:,}",f"{row['agreeing']:,}",
                     *[f"{rec['exported'][key]['depth']['agreeing']:,}" for rec in records.values()]])
    table(lines,['View','Limit mm','Valid','At start','Fixed','Moving','Coverage only'],rows)
    lines += ['“Moving” updates the restraint from the current iterate at every step. “Coverage only” omits '
        'the restraint and keeps the directional inequalities. Both recover every ray, including the withheld '
        'view. Every method leaves a correct input unchanged. The final coverage correction moved no vertex '
        'on these clean problems. The [unit tests](checks/retention-tests.txt) separately exercise active '
        'restoration, a disconnected component and a change of world units. The photographic trial uses '
        'the fixed version and cannot claim this exact recovery.','',
        '[Fixed](control/reserve-fixed.json) · [Moving](control/reserve-moving.json) · '
        '[Coverage only](control/reserve-coverage.json) · [Actual outputs](checks/reserve-control.txt)','']


def edits(lines):
    lines += ['## Paired response to range alone','',
        'Repeat the [two edits](response.md) through the full correction. Each entry is the fitted '
        'gain in the camera used for measurement. Higher values below one mean less attenuation. '
        'The last two columns use the corrected fit and measure change outside the patches and '
        'how many previously common depth rays change visibility.']
    rows = []
    roster = read(HERE/'checks/validated-exports.json')
    for name in ('orla','arun'):
        for kind in ('saved','direct'):
            root = HERE/name/'intervention'
            ref = root/(kind+'-extra.json')
            before = read(ref)
            rec = read(root/(kind+'-reserve.json'))
            assert sha(ref)==rec['source'] and rec['edit']==before['perturbations']
            assert rec['policy']==sha(SEAL) and rec['program']==sha(HERE/'reserve_response.py')
            new = rec['measurement']
            for file,key in [(path(name,kind),'base'),(CACHE/name/'edits'/kind/'reserve/clay.glb','edited')]:
                assert roster[str(file.relative_to(ROOT))]==sha(file)==new[key]
            for k in ('front','atlasFront') if kind=='saved' else ('front',):
                tag = 'portrait' if kind=='saved' and k=='front' else 'sheet'
                data = [before['versions'][key][k] for key in ('checked','chords')]+[new[k]]
                rows.append([f'[{name.title()}]({name}/intervention/{kind}-reserve.json)',kind,tag,
                  *[num(d[f]['coefficient'],3) for f in ('raised','recessed') for d in data],
                  num(new[k]['remoteP95Mm'],4),new[k]['changedVisibility']])
    table(lines,['Person','Input','View','Rise','Directional','Corrected','Recess','Directional','Corrected',
                 'Remote P95 mm','Hit changes'],rows,3)
    lines += ['[Edit log](checks/reserve-edits.txt) · [GLB validation](checks/glb-reserve.txt) · '
              '[Motion and coverage](checks/reserve.txt) · [Native support](checks/reserve-groups.txt)','']


def main():
    verify()
    runs = list(cases('reserve'))
    csvs(runs,'retention','reserve')
    lines = ['# Preserving coverage without restoring the whole neighbourhood','',
             '[Study](README.md) · [Every camera](retention.csv) · [All measured regions](retention-regions.csv) · '
             '[Correction](../../pipeline/depth/retention.py) · [Replay](reproduction.md)','',
             'The correction improves both relief tests on every main camera. Two of the 16 absolute depth '
             'scores decline. The real fits still fail the four independent gates. This is a separate study '
             'candidate. It leaves the original checked exports and the ordinary command unchanged.','']
    pilots(lines)
    clean(lines)
    edits(lines)
    transfer(lines,runs,'reserve')
    (HERE/'retention.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
