"""
Sales Analysis & Prediction System - Master Pipeline Orchestrator

Usage:
    python main.py                 # Run entire end-to-end pipeline
    python main.py --all           # Run entire pipeline
    python main.py --clean         # Run data cleaning
    python main.py --analyze       # Run sales KPI analysis
    python main.py --visualize     # Generate and save all 15 charts
    python main.py --train         # Train and save ML model
    python main.py --evaluate      # Evaluate models & save metrics
    python main.py --test          # Test model inference
    python main.py --show-plots    # Display charts interactively
"""

import sys
import os
import time
import argparse
import subprocess

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SRC_DIR = os.path.join(PROJECT_ROOT, "src")


def print_banner():
    banner = """
=============================================================
           SALES ANALYSIS & PREDICTION PIPELINE              
=============================================================
"""
    print(banner)


def run_stage(stage_name, script_name, extra_args=None, env=None):
    script_path = os.path.join(SRC_DIR, script_name)
    if not os.path.isfile(script_path):
        print(f"[ERROR] Script not found: {script_path}")
        return False

    cmd = [sys.executable, script_path]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n>>> Running: {stage_name} ({script_name})...")
    start_time = time.time()
    
    current_env = os.environ.copy()
    if env:
        current_env.update(env)

    try:
        result = subprocess.run(cmd, env=current_env, check=True)
        elapsed = time.time() - start_time
        print(f"[SUCCESS] {stage_name} completed in {elapsed:.2f}s")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"[FAILED] {stage_name} failed with return code {e.returncode} after {elapsed:.2f}s")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Master Orchestrator for Sales Analysis & Prediction System"
    )
    parser.add_argument("--all", action="store_true", help="Run the entire pipeline (default)")
    parser.add_argument("--clean", action="store_true", help="Run data cleaning")
    parser.add_argument("--analyze", action="store_true", help="Run sales KPI analysis")
    parser.add_argument("--visualize", action="store_true", help="Generate all visual charts")
    parser.add_argument("--train", action="store_true", help="Train prediction model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate model performance")
    parser.add_argument("--test", action="store_true", help="Test model inference")
    parser.add_argument("--advanced-train", action="store_true", help="Run advanced model benchmarking (GB, RF, Ensemble)")
    parser.add_argument("--serve", action="store_true", help="Launch interactive web dashboard and API server")
    parser.add_argument("--show-plots", action="store_true", help="Display interactive plots")

    args = parser.parse_args()

    if args.serve:
        print_banner()
        print(">>> Launching FastAPI Backend & Dashboard at http://127.0.0.1:8000 ...")
        server_script = os.path.join(PROJECT_ROOT, "run_server.py")
        subprocess.run([sys.executable, server_script])
        return

    # Determine if any specific stage was requested
    specific_flags = [args.clean, args.analyze, args.visualize, args.train, args.advanced_train, args.evaluate, args.test]
    run_all = args.all or not any(specific_flags)

    print_banner()
    total_start = time.time()

    extra_plot_args = ["--show"] if args.show_plots else []
    plot_env = {"SHOW_PLOTS": "1"} if args.show_plots else {"SHOW_PLOTS": "0"}

    stages = []

    if run_all or args.clean:
        stages.append(("Stage 1: Data Cleaning", "data_cleaning.py", None, None))

    if run_all or args.analyze:
        stages.append(("Stage 2: Sales Analysis & Reporting", "sales_analysis.py", None, None))

    if run_all or args.visualize:
        stages.append(("Stage 3: Visual Analytics (15 Charts)", "sales_visualization.py", extra_plot_args, plot_env))

    if run_all or args.train:
        stages.append(("Stage 4: Sales Model Training (Baseline)", "sales_prediction.py", None, None))

    if run_all or args.advanced_train:
        stages.append(("Stage 4B: Advanced Multi-Model Benchmarking", "advanced_model_training.py", None, None))

    if run_all or args.evaluate:
        stages.append(("Stage 5A: Model Evaluation Metrics", "model_evaluation.py", None, None))
        stages.append(("Stage 5B: Save Evaluation Reports", "save_evaluation.py", None, None))
        stages.append(("Stage 5C: Model Comparison Chart", "model_comparison.py", extra_plot_args, plot_env))

    if run_all or args.test:
        stages.append(("Stage 6: Model Inference Test", "test_saved_model.py", None, None))

    success_count = 0
    for name, script, extra_args, env in stages:
        ok = run_stage(name, script, extra_args, env)
        if ok:
            success_count += 1
        else:
            print(f"\n[ABORT] Pipeline halted due to error in {name}")
            sys.exit(1)

    total_time = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE: {success_count}/{len(stages)} stages passed in {total_time:.2f} seconds.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
