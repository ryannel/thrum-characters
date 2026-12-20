"""Two pilots followed by three paired seeds. Each request sends just one portrait."""
from pathlib import Path
import sys
import argparse
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'78-depth'))
from common import ROOT,read,sha,save
from turnaround import capture,admit
from capture import charge

BANK=ROOT/'.cache/turntable79'
PEOPLE=('orla','arun')
SEEDS=(137,2801,4919,8179)
PROMPT=ROOT/'templates/head-turntable.txt'
PRIOR=HERE.parent/'78-depth/attempts.json'


def folder(name,seed,hybrid=False):
    return BANK/('hybrid' if hybrid else '')/name/str(seed)


def run(name,seed,paid=False,hybrid=False):
    bank=folder(name,seed,hybrid)
    prompt=PROMPT.with_name('head-turntable-hybrid.txt') if hybrid else PROMPT
    portrait=ROOT/'sources'/name/'front.png'
    expected=read(ROOT/'.cache/depth78/captures/orbit'/name/'sheet-submission.json')['inputs']['front.png']
    old=read(PRIOR)
    assert seed in SEEDS and name in PEOPLE and sha(portrait)==expected
    if old['unknownCharges'] or old['estimatedUSD']+1+2*len(PEOPLE)*len(SEEDS)>=old['allowance']:
        raise ValueError('Check remaining allowance')
    if paid:
        for other in PEOPLE[:PEOPLE.index(name)] if seed==SEEDS[0] else PEOPLE:
            pilot=read(folder(other,SEEDS[0],hybrid)/'sheet-submission.json')
            assert pilot['prompt']==prompt.read_text().strip() and (folder(other,SEEDS[0],hybrid)/'review.json').exists()
    config=dict(capture.CONFIG,seed=seed)
    with patch.dict(capture.TEMPLATES,sheet=prompt.stem),patch.object(capture,'CONFIG',config):
        try:
            src=capture.submit('sheet',portrait,bank,paid=paid,expected=expected)
            if src:
                receipt=capture.check(src,'sheet',portrait)
                assert receipt['config']==config
                admit.review(bank,portrait,read(portrait.parent/'recipe.json'))
        finally:
            f=bank/'sheet-submission.json'
            if f.exists():
                result=read(bank/'sheet-outcome.json')
                doc=dict(request=read(f),outcome=result,estimatedUSD=charge(result.get('usage')),
                         priorLedger=sha(PRIOR),promptFile=sha(prompt),billingChanged=False)
                save(HERE/bank.relative_to(BANK)/'receipt.json',doc)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name',choices=PEOPLE)
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('--paid',action='store_true')
    cli.add_argument('--hybrid',action='store_true')
    run(**vars(cli.parse_args()))
