"""Train every model in the report, one after another. Finished runs are skipped.

python run_experiments.py models     baseline CNN, MobileNetV2, EfficientNetB0
python run_experiments.py tuning     other settings for EfficientNetB0
python run_experiments.py ablation   the chosen recipe with one part removed
python run_experiments.py sources    training on one dataset only
python run_experiments.py seeds      the final recipe with two more seeds
"""
import subprocess
import sys

from src.config import MODEL_DIR

# Chosen on validation images. MobileNetV2 (macro F1 0.573) and EfficientNetB0 (0.569) were
# nearly equal and no tuning run was better, so the smaller and faster network is used.
FINAL = ["--model", "mobilenet"]

EXPERIMENTS = {
    "models": {
        "cnn": ["--model", "cnn", "--epochs", "25"],
        "mobilenet": ["--model", "mobilenet"],
        "efficientnet": ["--model", "efficientnet"],
    },
    "tuning": {
        "tune_rate_high": ["--model", "efficientnet", "--finetune-rate", "3e-4"],
        "tune_rate_low": ["--model", "efficientnet", "--finetune-rate", "3e-5"],
        "tune_dropout": ["--model", "efficientnet", "--dropout", "0.2"],
    },
    "ablation": {
        "no_weights": FINAL + ["--weighting", "none"],
        "no_augment": FINAL + ["--no-augment"],
        "no_finetune": FINAL + ["--no-finetune"],
    },
    "sources": {
        "only_milk": FINAL + ["--sources", "milk"],
        "only_derm": FINAL + ["--sources", "derm"],
    },
    "seeds": {
        "seed_1": FINAL + ["--seed", "1"],
        "seed_2": FINAL + ["--seed", "2"],
    },
}

if __name__ == "__main__":
    for group in sys.argv[1:] or EXPERIMENTS:
        for name, options in EXPERIMENTS[group].items():
            if (MODEL_DIR / name / "settings.json").exists():
                print(name, "is already trained")
                continue
            print("Training", name, flush=True)
            subprocess.run([sys.executable, "-m", "src.train", "--name", name] + options, check=True)
