# Generated with AI assistance (Claude, Anthropic)
"""Train all models for selected districts and save them as .pkl files for the dashboard.

Usage:  python train.py
"""
import os
import time

import joblib

from pipeline import load_wide, train_district

DISTRICTS = ["Colombo", "Gampaha", "Kalutara", "Kandy", "Kurunegala", "Jaffna"]

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    wide = load_wide()
    for d in DISTRICTS:
        t = time.time()
        print(f"\n=== {d} ===")
        bundle = train_district(wide, d)
        joblib.dump(bundle, f"models/{d}.pkl", compress=3)
        size = os.path.getsize(f"models/{d}.pkl") / 1e6
        print(f"  saved models/{d}.pkl ({size:.1f} MB, {time.time() - t:.0f}s)")
