"""Small local regression checks for the direct study, with no paid calls."""
import json
import struct
from capture import HERE, ROOT, SIDES, sha, verify
from PIL import Image, ImageChops

def check():
    isolation=json.loads((HERE/'isolation.json').read_text())
    validation=json.loads((HERE/'validation.json').read_text())
    assert len(isolation['models'])==len(validation)
    hashes=set()
    for name,item in isolation['models'].items():
        folder=HERE/name
        d=ROOT/'sources'/name
        verify(d)
        record=json.loads((folder/'report.json').read_text())
        assert record['preview'] is True and record['depthConfidence']>0
        assert record['meshSha256']==item['sha256']==sha(folder/'head.glb')
        hashes.add(item['sha256'])
        with (folder/'head.glb').open('rb') as f:
            magic,version,total,length,kind=struct.unpack('<4sIII4s',f.read(20))
            assert (magic,version,kind)==(b'glTF',2,b'JSON')
            assert total==(folder/'head.glb').stat().st_size
            data=json.loads(f.read(length))
        assert not any('uri' in row for key in ('images','buffers') for row in data[key])
        assert {m['name'] for m in data['meshes']}=={'Face','Features','Hair'}
        valid=validation[f'proof/67-direct/{name}/head.glb']
        assert valid['numErrors']==valid['numWarnings']==0
        with Image.open(d/'hair/views.png') as sheet:
            for i,k in enumerate(('face',*SIDES)):
                y,x=divmod(i,2)
                tile=sheet.crop((2048*x,2048*y,2048*(x+1),2048*(y+1)))
                with Image.open(d/f'hair/{k}.png') as png:
                    assert ImageChops.difference(tile.convert('RGB'),png.convert('RGB')).getbbox() is None
                for field in ('depthRmsMm','normalRmsMm'):
                    assert record['hair'][k][field]>0
        print(name,'OK · sources, hair tiles, fields, embedded GLB and validation')
    assert len(hashes)==len(isolation['models'])

if __name__=='__main__':
    check()
