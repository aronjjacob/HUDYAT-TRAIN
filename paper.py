"""HUDYAT Trainer: figures and tables for the paper from the command line (the app's button runs the same code).
Usage: python paper.py --category greetings
"""

import sys

from trainer.cli import main

if __name__ == "__main__":
    sys.exit(main("paper"))
