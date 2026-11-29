"""Record dependency versions and optionally inspect required runtime APIs."""

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path


PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "datasets",
    "numpy",
    "Pillow",
    "PyYAML",
    "qwen-vl-utils",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-check", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output already exists; choose a new report path")
    if args.require_cuda and not args.runtime_check:
        parser.error("--require-cuda requires --runtime-check")

    versions = {}
    missing = []
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
            missing.append(package)

    report = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
        "missing_packages": missing,
        "runtime_check_requested": args.runtime_check,
        "runtime_errors": [],
        "integration_tested": False,
    }

    if args.runtime_check:
        try:
            import torch
            from transformers import (
                AutoProcessor,
                GenerationConfig,
                Qwen3VLForConditionalGeneration,
            )
            from peft import LoraConfig, PeftModel, get_peft_model

            # Imports above verify that the required symbols exist.
            report["required_model_and_peft_symbols"] = "available"
            report["torch_cuda_build"] = torch.version.cuda
            report["cuda_available"] = torch.cuda.is_available()

            if torch.cuda.is_available():
                report["gpu"] = torch.cuda.get_device_name(0)
                report["bf16_supported"] = torch.cuda.is_bf16_supported()
                if args.require_cuda and not report["bf16_supported"]:
                    report["runtime_errors"].append("BF16 unsupported")
            elif args.require_cuda:
                report["runtime_errors"].append("CUDA unavailable")

        except Exception as error:
            report["runtime_errors"].append(repr(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if missing or report["runtime_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
