"""Preserve the exact coupled and visibility experiments across CLI integration.

The two study scripts only change imports and where they find the original
source. Verify this explicitly, then load the historical head adapter in
the clay package so relative imports resolve normally. No change of files,
modules or paths in the running product is required.
"""
from importlib.util import module_from_spec,spec_from_file_location
from common import ROOT,HERE

FOLDER = HERE/'revisions'


def original(path):
    if path == ROOT/'pipeline/clay/balance.py':
        return FOLDER/'balance.py'
    if path not in (HERE/'visibility.py',HERE/'paired_balance.py'):
        return path
    old = FOLDER/path.name
    expected = old.read_bytes().replace(b'from clay import balance,score',
        b'from clay import score\nfrom revisions import balance, original')
    expected = expected.replace(b'sha(ROOT/file) for file in files',
                                b'sha(original(ROOT/file)) for file in files')
    expected = expected.replace(b'sha(p) for p in files',b'sha(original(p)) for p in files')
    if path.read_bytes()!=expected:
        raise ValueError('Study replay driver differs from its stored revision')
    return old


def load():
    spec = spec_from_file_location('clay.study78_balance',FOLDER/'balance.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


balance = load()
