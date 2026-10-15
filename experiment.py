"""HUDYAT Trainer: Test 1 / Test 2 from the command line (the app's buttons run the same code).
Usage: python experiment.py --help
"""

import sys

from trainer.cli import main

if __name__ == "__main__":
    sys.exit(main("experiment"))
