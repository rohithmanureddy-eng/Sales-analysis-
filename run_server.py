"""
Sales Analysis & Prediction Platform - Application Launcher

Starts the FastAPI backend and serves the interactive dashboard.
Usage:
    python run_server.py
"""

import sys
import os
import uvicorn

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if __name__ == "__main__":
    banner = """
=============================================================
   SALES ANALYTICS & AI FORECASTING PLATFORM (ACTIVE)        
=============================================================
  > Interactive Web Dashboard : http://127.0.0.1:8000
  > Interactive API Docs      : http://127.0.0.1:8000/docs
  > Alternative API ReDoc     : http://127.0.0.1:8000/redoc
=============================================================
"""
    print(banner)
    reload_flag = "--reload" in sys.argv
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=reload_flag)
