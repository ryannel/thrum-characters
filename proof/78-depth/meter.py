"""Reproduce the successful unlit exposure preparation with no paid requests."""
from PIL import Image
from common import HERE,ROOT,CACHE,read,sha,np
from turnaround.conditioning import conditioned
from turnaround.capture import prompt
from experiment import SOURCES


if __name__=='__main__':
    for name in SOURCES:
        prior = HERE.parent/'76-coverage/balanced'/name
        record = read(prior/'sheet.json')
        source = ROOT/'sources'/name
        cache = CACHE/name/'exposure-verified'
        image = conditioned(source/'front.png',cache,create=True,meter_mask=source/'mask.png')
        old = prior/'balanced.png'
        assert record['inputs']=={old.name:sha(old)}
        assert prompt('sheet',unlit=True)==record['prompt']
        assert np.array_equal(np.asarray(Image.open(image)),np.asarray(Image.open(old)))
        assert sha(old)==sha(image)
        print(name,'portrait',sha(source/'front.png'),'labels',sha(source/'mask.png'),
              'exposure and unlit request verified',sha(old))
        print('Actual prior colour flags',[(j+1,c['light']['flags']) for j,c in
              enumerate(read(prior/'review.json')['cells']) if c['light']['flags']])
