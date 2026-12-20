"""One paid result per field, without automatic retries."""
import base64, io, json, os, sys
from pathlib import Path
import requests
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'pipeline'))
from banana import MODEL, secret, sha, publish, available
from extract import DEPTH, NORMAL

SOURCE = HERE.parent / '68-ten-view/flat/orla/sheet.jpg'
APPROVED = '67a0a243eab9c8722bd5311744bba2dafc1dfcbc6c18b7e0719a9b0f906c48b0'

def run():
    review = json.loads(SOURCE.with_name('review.json').read_text())
    if sha(SOURCE) != APPROVED or review['sha256'] != APPROVED or len(review['cells']) != 10:
        raise ValueError('Unexpected input')
    key = secret('GEMINI_API_KEY')
    for field, instruction in [('depth', DEPTH + ' Treat every head centre as equally distant at 0.8 metres. Pure white background.'),
                               ('normal', NORMAL + ' Pure black background.')]:
        out = HERE / 'orla' / (field + '.png')
        if out.exists():
            meta = json.loads(out.with_suffix('.json').read_text())
            if meta['inputs'] != {SOURCE.name: APPROVED} or sha(out) != meta['sha256']:
                raise ValueError('Unexpected cached result')
            continue
        if not key or os.getenv('THRUM_OFFLINE') == '1':
            raise RuntimeError('No paid access')
        available()
        prompt = instruction + """
Process the entire supplied 5-column by 2-row atlas of TEN separate views of the same head and neck. Return ONE 8K atlas with the exact same pixel geometry. Keep every view in place, including the two pitched views. Each cell has its own camera. Match every outline, scale, crop, spacing, pose and facial feature location exactly. No rearranging, re-centering, borders, legend, labels or text. Only the requested map."""
        body = {'model': MODEL, 'input': [{'type':'image', 'mime_type':'image/jpeg',
                'data':base64.b64encode(SOURCE.read_bytes()).decode()}, {'type':'text','text':prompt}],
                'generation_config':{'thinking_level':'high'}, 'store':False,
                'response_format':{'type':'image','mime_type':'image/png','image_size':'8K','aspect_ratio':'21:9'}}
        out.parent.mkdir(exist_ok=True)
        print('Requesting', field, flush=True)
        r = requests.post('https://generativelanguage.googleapis.com/v1beta/interactions', json=body,
                          headers={'x-goog-api-key':key,'Api-Revision':'2026-05-20'},
                          timeout=(25,750), allow_redirects=False)
        if r.status_code != 200:
            raise RuntimeError(str(r.status_code) + ' ' + r.text[:300].replace(key,'[redacted]'))
        data = r.json()
        imgs = [p for s in data['steps'] if s['type']=='model_output'
                for p in s.get('content',[]) if p['type']=='image']
        if len(imgs) != 1:
            raise ValueError('Unexpected response count', len(imgs))
        raw = base64.b64decode(imgs[0]['data'])
        im = Image.open(io.BytesIO(raw))
        publish(out, im, {'model':MODEL,'prompt':prompt,'config':body['response_format'],
                'inputs':{SOURCE.name:APPROVED},'usage':data.get('usage'),'format':im.format}, raw)
        if im.format != 'PNG' or im.size != tuple(review['size']):
            raise ValueError('Check response dimensions and format')

if __name__ == '__main__' and sys.argv[1:] == ['orla','--two-paid-maps']:
    run()
