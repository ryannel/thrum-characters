"""Link review coordinates and native references to their exact export."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'78-depth'))
from publish_step import WEB, update
from front import inputs, CACHE, read, save, np, Image
from depth.rays import digest


def attach(s,views,card,record):
    key=record['view']
    raw=s.raw['views'][key]
    if record['export']!=card['key'] or record['source']!=raw['pack']:
        raise ValueError('Review belongs to a different export or source')
    for name,lens in ((key,record['camera']),('front',record['portrait'])):
        for axis in ('R','scale','offset','center','inverse_distance','aspect'):
            if ((axis in lens)!=(axis in views[name]) or
                    (axis in lens and not np.array_equal(views[name][axis],lens[axis]))):
                raise ValueError('Review belongs to a different camera')
    stats=record['rays']
    data=dict(view=key,focus=stats['focus'],covered=stats['covered'],domain=stats['domain'],
                        missed=stats['missed']['pixels'],spill=stats['spill']['pixels'],
                        depth=stats['depth'],normal=stats['normal'],surface=stats['surface'],
                        seams=stats.get('seams'),joins=stats.get('joins'),creases=stats.get('creases'),stretch=stats.get('stretch'))
    for gauge in ('detail','layers','baseDisk','quiet'):
        if gauge in stats:data[gauge]=stats[gauge]
    card.setdefault('inspections',{})[key]=data
    if key=='left45':card['review']=data
    lo,hi=np.asarray(stats['displayRangeMm'],dtype=np.float64)
    with np.load(CACHE/s.name/(key+'-decoded.npz')) as decoded:
        if decoded['pack']!=record['source']:raise ValueError('Depth file changed')
        measured=decoded['raw']
    with np.load(s.native/(key+'.npz')) as file:
        normal,valid=file['normal'],file['valid']&file['domain']
    if digest(normal)!=raw['normal']:raise ValueError('Normal map changed')
    depth=np.uint8(np.where(valid,np.clip((measured-lo)*218/(hi-lo)+24,24,242),14))
    for label,image in (('normal',normal),('depth',depth)):
        path=WEB/(key+'-'+label+'.png')
        if s.target=='single':
            if not np.array_equal(np.array(Image.open(path)),image):
                raise ValueError('Frozen viewer reference differs from reviewed '+label)
            continue
        temp=path.with_suffix('.next.png')
        Image.fromarray(image).save(temp)
        temp.replace(path)
    views[key].update(depth=[lo,hi],native=True)


if __name__=='__main__':
    s=inputs(sys.argv[1])
    record=read(CACHE/(sys.argv[2]+'-report.json'))
    doc=read(WEB/'steps.json')
    views=read(WEB/'views.json')
    attach(s,views,doc['steps'][-1],record)
    for name,value in [('views',views),('steps',doc)]:
        save(WEB/'next.json',value)
        (WEB/'next.json').replace(WEB/(name+'.json'))
    update('','',current=doc['current'],active=doc['active'])

