"""Run the registered study 90 correction against the reloaded sculpt."""

import sys
from fields import CACHE
from relief_map import bake

if __name__ == "__main__":
    for n in sys.argv[1:]:
        bake(n, sculpt=CACHE / n)
