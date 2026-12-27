"""Build a row of shops, upper floors, road and optional enterable lots offline."""

import argparse
from .cli import arguments, execute


def main():
    parser = arguments(argparse.ArgumentParser(description=__doc__))
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
