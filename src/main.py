"""
Sales Analysis & Prediction System - src Runner
Enables running the pipeline directly from inside the src/ folder.
"""
import os
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import main

if __name__ == "__main__":
    main.main()
