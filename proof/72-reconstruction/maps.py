"""Verify a reviewed turnaround and request its two registered fields once."""
import argparse
import base64
import io
import json
import os

import requests
from PIL import Image

from record import HERE, generic_sheet, roster, sha
from trial import references
from banana import MODEL, available, publish, secret
from extract import DEPTH, NORMAL

ALIGN = """
Process the entire supplied 5-column by 2-row atlas of TEN separate views of the same head and neck. Return ONE 8K atlas with the exact same pixel geometry. Keep every view in place, including the two pitched views. Each cell has its own camera. Match every outline, scale, crop, spacing, pose and facial feature location exactly. No rearranging, re-centering, borders, legend, labels or text. Only the requested map."""
PROMPTS = {
    'depth': DEPTH + ' Treat every head centre as equally distant at 0.8 metres. Pure white background.' + ALIGN,
    'normal': NORMAL + ' Pure black background.' + ALIGN,
}
FORMAT = dict(type='image', mime_type='image/png', image_size='8K', aspect_ratio='21:9')


def verify(name, approved):
    dest = HERE / name
    src = next(p for p in (dest / 'sheet.jpg', dest / 'sheet.png') if p.exists())
    receipt, review, angles = (json.loads((dest / f'{k}.json').read_text())
                               for k in ('sheet', 'review', 'angles'))
    refs = {p.name: sha(p) for p in references(name, generic_sheet())}
    if not (approved == sha(src) == receipt['sha256'] == review['sha256'] == angles['sheet']
            and receipt['inputs'] == angles['inputs'] == refs
            and receipt['prompt'] == (HERE / 'prompt.txt').read_text().strip()):
        raise ValueError('Different source or review')
    if (len(review['cells']) != 10 or any(c['heads'] != 1 for c in review['cells'])
            or len(angles['cells']) != 10):
        raise ValueError('Check panel separation before requesting geometry')
    with Image.open(src) as im:
        if list(im.size) != review['size']:
            raise ValueError('Unexpected dimensions')
        return src, Image.MIME[im.format], im.size


def run(name, approved, paid=False):
    src, mime, size = verify(name, approved)
    extract_fields(name, approved, src, mime, size, paid)


def extract_fields(name, approved, src, mime, size, paid=False, *, once=False):
    """Request fields for one already reviewed, hash-locked source."""
    for field, prompt in PROMPTS.items():
        out = src.parent / (field + '.png')
        details = dict(model=MODEL, prompt=prompt, config=FORMAT, inputs={src.name: approved})
        if out.exists():
            saved = json.loads(out.with_suffix('.json').read_text())
            if (saved['sha256'] != sha(out) or any(saved[k] != v for k, v in details.items())
                    or saved['format'] != 'PNG' or tuple(saved['size']) != size):
                raise ValueError('Cached field does not match the reviewed atlas')
            print('Checked', name, field, saved['sha256'])
            continue
        print(name, field, 'one 8K output from', approved, flush=True)
        if not paid:
            continue
        if os.getenv('THRUM_OFFLINE') == '1':
            raise RuntimeError('Offline')
        available()
        key = secret('GEMINI_API_KEY')
        if not key:
            raise RuntimeError('Missing Gemini credentials')
        raw = src.read_bytes()
        from hashlib import sha256
        if sha256(raw).hexdigest() != approved:
            raise ValueError('Sheet changed before submission')
        body = dict(model=MODEL, store=False, response_format=FORMAT,
                    generation_config=dict(thinking_level='high'),
                    input=[dict(type='image', mime_type=mime, data=base64.b64encode(raw).decode()),
                           dict(type='text', text=prompt)])
        if once:
            with (src.parent/(field+'-submission.json')).open('x') as log:
                json.dump(details, log, indent=2)
        response = requests.post('https://generativelanguage.googleapis.com/v1beta/interactions',
                                 json=body, timeout=(25, 750), allow_redirects=False,
                                 headers={'x-goog-api-key': key, 'Api-Revision': '2026-05-20'})
        if response.status_code != 200:
            raise RuntimeError(str(response.status_code) + ' ' + response.text[:300].replace(key, '[redacted]'))
        data = response.json()
        images = [p for s in data['steps'] if s['type'] == 'model_output'
                  for p in s.get('content', []) if p['type'] == 'image']
        if len(images) != 1:
            raise ValueError('Unexpected response count', len(images))
        raw = base64.b64decode(images[0]['data'])
        with Image.open(io.BytesIO(raw)) as im:
            publish(out, im, dict(details, usage=data.get('usage'), format=im.format), raw)
            if im.format != 'PNG' or im.size != size:
                raise ValueError('Map dimensions or format differ')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('sheet_sha256')
    parser.add_argument('--two-paid-maps', action='store_true')
    args = parser.parse_args()
    run(roster([args.name])[0], args.sheet_sha256, args.two_paid_maps)
