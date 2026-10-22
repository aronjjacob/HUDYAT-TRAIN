"""HUDYAT Trainer: export for the HUDYAT app from the command line (the app's button runs the same code).
Usage: python export_model.py --category greetings | --category all
"""

import sys

from trainer.cli import main

if __name__ == "__main__":
    sys.exit(main("export"))
