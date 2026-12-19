"""
Sales Analysis & Prediction Platform - src launcher
"""
import os
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import uvicorn

if __name__ == "__main__":
    banner = """
=============================================================
   SALES ANALYTICS & AI FORECASTING PLATFORM (ACTIVE)        
=============================================================
  > Interactive Web Dashboard : http://127.0.0.1:8000
  > Interactive API Docs      : http://127.0.0.1:8000/docs
=============================================================
"""
    print(banner)
    reload_flag = "--reload" in sys.argv
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=reload_flag)
