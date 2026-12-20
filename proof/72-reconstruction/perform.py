"""Offline performance, material and portable export stages for a ten-view fit."""
import argparse
from prepare import CACHE, HERE, ROOT, roster
from clay import assemble


def run(name,stage,variant=None):
    source=ROOT/'sources'/name
    work=CACHE/name
    if variant and not variant.replace('-','').isalnum():
        raise ValueError('Use a single study name')
    root=work/variant if variant else work
    sculpt=root if variant else work/'sculpt'
    dest=root/'actor'
    if stage in ('all','geometry'):
        assemble.prepare(source,dest,sculpt)
    if stage in ('all','texture'):
        from clay.texture import bake
        bake(dest,sculpt,work/'input',HERE/name)
    if stage in ('all','export'):
        assemble.export(source,dest,sculpt,root/'preview')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('all','geometry','texture','export'))
    parser.add_argument('names',nargs='+')
    parser.add_argument('--variant',help='Use a separate named fit and output directory')
    args=parser.parse_args()
    for name in roster(args.names):
        run(name,args.stage,args.variant)
