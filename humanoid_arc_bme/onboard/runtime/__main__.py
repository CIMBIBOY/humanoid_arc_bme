import sys

from .cli import main

if __name__ == "__main__":          # the footprint guard starts a child process: it must never start a second server
    sys.exit(main())
