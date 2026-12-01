"""Check project dependencies and report the active PyTorch/CUDA environment."""
from __future__ import annotations

import importlib
import argparse
import sys


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    modules = ("yaml", "numpy", "PIL", "pycocotools", "cv2", "ultralytics")
    failures = []
    for module in modules:
        try:
            imported = importlib.import_module(module)
            print(f"{module}: {getattr(imported, '__version__', 'available')}")
        except ImportError as error:
            failures.append(module)
            print(f"{module}: MISSING ({error})")
    try:
        import torch
    except ImportError as error:
        failures.append("torch")
        print(f"torch: MISSING ({error})")
    else:
        print(f"torch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Python: {sys.version.split()[0]}")
    if failures:
        raise SystemExit(f"Install the missing packages using the README's CPU/GPU instructions: {failures}")


if __name__ == "__main__":
    main()
