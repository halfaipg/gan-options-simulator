#!/usr/bin/env python3
"""Run the option market simulation pipeline. See ``python run.py --help``."""

from src.main import main, parse_args

if __name__ == "__main__":
    main(parse_args())
