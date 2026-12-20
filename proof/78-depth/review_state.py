"""Current selection and measured status of each compared build."""
from common import HERE,read,sha
from map_view import attach


def setup(data):
    routes=attach(data)
    for name,item in data.items():
        folder=HERE/name
        for kind,g in item['targets'].items():
            base='ten' if kind=='saved' else 'direct'
            g.update(current=base+'-mutual',description='Joint descent',status={})
            for label,path,entry in (
                (g['current'],folder/'mutual'/(kind+'-outlines.json'),'mutual'),
                (base+'-checked',folder/(kind+'-outlines.json'),base+'-checked'),
                (base+'-hull',folder/'hull'/(kind+'-outlines.json'),'hull'),
                ('legacy',folder/(kind+'-outlines.json'),'legacy')):
                if label not in g['methods']:
                    continue
                result=read(path)['methods'][entry]
                assert result['glb']==item['builds'][label]['sha256']
                line=[result['views'][k]['profile']['line19']['forwardMm'] for k in ('left','right')]
                note='Bridge projection at 19 mm · Left {:+.2f} mm · Right {:+.2f} mm'.format(*line)
                g['status'][label]=note+' · Positive is too far forward'
            assert g['current'] in g['methods']
    return routes
