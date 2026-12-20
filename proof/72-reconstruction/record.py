"""Reproduce the two-input swap with unlit colour. One paid sheet at most."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '71-cameras'))
from trial import generic_sheet, request, sheet_review, audit, roster, sha


def run(name, paid=False):
    dest = HERE / name
    guide = generic_sheet()
    prompt = (HERE / 'prompt.txt').read_text().strip()
    path = request(name, dest, prompt, paid, guide)
    if path:
        print('Colour SHA-256', sha(path), flush=True)
        sheet_review()(name, folder=dest, guide=guide)
        audit(name, dest, dest / 'angles.json', guide)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--one-paid-sheet', action='store_true')
    args = parser.parse_args()
    run(roster([args.name])[0], args.one_paid_sheet)
