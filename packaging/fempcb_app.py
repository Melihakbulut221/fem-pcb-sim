"""Entry point of the standalone executable.  Started without arguments
(a double click) it opens the browser interface."""
import sys

from fempcb.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:] or ["gui"]
    raise SystemExit(main(argv))
