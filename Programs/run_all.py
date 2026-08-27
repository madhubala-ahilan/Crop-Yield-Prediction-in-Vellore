# run_all.py — Vellore Crop Yield Prediction

import subprocess, sys, os, time

def check_and_install():
    """Install required packages if not present."""
    packages = []
    try: import xgboost
    except ImportError: packages.append('xgboost')
    try: import lightgbm
    except ImportError: packages.append('lightgbm')
    if packages:
        print(f"Installing: {', '.join(packages)}...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet'] + packages)

check_and_install()

steps = [
    ("ML Models (RF+ET+GB+HGB+XGB+LGB+Stacking)", [sys.executable, "Programs/train_ml.py"]),
    ("DL Models (LSTM-Attention+CNN-LSTM+GRU)", [sys.executable, "Programs/train_lstm.py"]),
    ("XAI Analysis (SHAP+LIME+Stability)", [sys.executable, "Programs/xai_explainer.py"]),
]

print("\nVellore Crop Yield Prediction Pipeline")
print("="*50)

total_t0 = time.time()
for i, (label, cmd) in enumerate(steps, 1):
    print(f"\nStep {i}/3: {label}")
    t0 = time.time()
    r  = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    elapsed = time.time() - t0
    status = "Complete" if r.returncode==0 else "Failed"
    print(f"{status} in {elapsed:.0f}s")

total_time = time.time() - total_t0
print(f"\n{'='*50}")
print(f"Pipeline Complete in {total_time:.0f}s")
print(f"Launch: streamlit run Programs/app.py")
print("="*50)
