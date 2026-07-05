from __future__ import annotations

import sys


def main() -> None:
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version.split()[0]}")

    try:
        import torch
    except ImportError:
        raise SystemExit("torch is not installed in this Python environment.")

    if not hasattr(torch, "__version__"):
        torch_location = getattr(torch, "__file__", "unknown location")
        raise SystemExit(
            f"Imported torch from {torch_location}, but it does not look like a valid PyTorch install. "
            "Activate the Python 3.12 .venv and rerun: .\\.venv\\Scripts\\activate"
        )

    try:
        import torchvision
        torchvision_version = torchvision.__version__
    except ImportError:
        torchvision_version = "not installed"

    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision_version}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.version.cuda: {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("CUDA device count: 0")
        print("GPU name: not available")
        print("Total GPU memory: not available")
        print("Currently allocated CUDA memory: 0.00 GB")
        print("Currently reserved CUDA memory: 0.00 GB")
        if "+cpu" in torch.__version__:
            print("Warning: torch build is +cpu, so GPU acceleration is not being used.")
        return

    device_count = torch.cuda.device_count()
    current_device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(current_device)
    total_memory_gb = properties.total_memory / (1024**3)
    allocated_gb = torch.cuda.memory_allocated(current_device) / (1024**3)
    reserved_gb = torch.cuda.memory_reserved(current_device) / (1024**3)

    print(f"CUDA device count: {device_count}")
    print(f"GPU name: {properties.name}")
    print(f"Total GPU memory: {total_memory_gb:.2f} GB")
    print(f"Currently allocated CUDA memory: {allocated_gb:.2f} GB")
    print(f"Currently reserved CUDA memory: {reserved_gb:.2f} GB")


if __name__ == "__main__":
    main()
