"""Load Qwen3-VL with language-only LoRA adapters.

Heavy dependencies are imported only when loading the model.
"""

import argparse
import json
from pathlib import Path


LORA_LAYERS = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}


def read_config(path):
    import yaml

    with Path(path).open() as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config


def find_lora_targets(model):
    """Select full module names inside the language decoder only."""
    import torch

    targets = []
    layers = {}

    for name, module in model.named_modules():
        qualified = "." + name
        if ".language_model.layers." not in qualified:
            continue
        if not isinstance(module, torch.nn.Linear):
            continue

        leaf = name.rsplit(".", 1)[-1]
        if leaf not in LORA_LAYERS:
            continue

        layer_id = qualified.split(".language_model.layers.", 1)[1].split(".")[0]
        layers.setdefault(layer_id, set()).add(leaf)
        targets.append(name)

    if not targets:
        raise RuntimeError(
            "No language-only LoRA targets found. Inspect the installed "
            "Transformers model layout before changing the selector."
        )

    for layer_id, found in layers.items():
        if found != LORA_LAYERS:
            raise RuntimeError(
                "Incomplete LoRA target coverage in decoder layer {}: {}".format(
                    layer_id, sorted(found)
                )
            )

    expected_layers = model.config.text_config.num_hidden_layers
    if len(layers) != expected_layers:
        raise RuntimeError(
            "Found {} decoder layers; expected {}".format(
                len(layers), expected_layers
            )
        )
    return sorted(targets)


def inspect_trainable(model):
    total = 0
    trainable = 0
    names = []

    for name, parameter in model.named_parameters():
        total += parameter.numel()
        if not parameter.requires_grad:
            continue

        if "lora_" not in name or ".language_model.layers." not in ("." + name):
            raise RuntimeError("Unexpected trainable parameter: " + name)

        trainable += parameter.numel()
        names.append(name)

    if not names:
        raise RuntimeError("No trainable adapter parameters")

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percent": 100.0 * trainable / total,
        "trainable_parameter_names": names,
    }


def load_model(config, adapter_path=None, local_files_only=True):
    """Return model, processor, and an auditable parameter report.

    adapter_path resumes adapter weights only. Optimizer/RNG/sampler restoration
    belongs to the training checkpoint implementation.
    """
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Model loading requires a GPU compute job")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires BF16 support")

    model_cfg = config["model"]
    lora_cfg = config["lora"]

    if model_cfg["dtype"] != "bfloat16":
        raise ValueError("Only the agreed BF16 setup is implemented")
    if model_cfg.get("quantization") is not None:
        raise ValueError("Quantized loading is not implemented")
    if float(lora_cfg["dropout"]) != 0.0:
        raise ValueError("Initial probability checks require LoRA dropout zero")
    if lora_cfg["target_scope"] != "language_model_attention_and_mlp":
        raise ValueError("Unsupported LoRA target scope")
    if not (
        lora_cfg["freeze_vision_encoder"]
        and lora_cfg["freeze_multimodal_connector"]
    ):
        raise ValueError("This loader requires frozen visual components")

    processor = AutoProcessor.from_pretrained(
        model_cfg["name"],
        revision=model_cfg["processor_revision"],
        local_files_only=local_files_only,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_cfg["name"],
        revision=model_cfg["revision"],
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    )
    model.requires_grad_(False)

    targets = find_lora_targets(model)
    configured_targets = lora_cfg.get("resolved_target_modules")
    if configured_targets is not None and sorted(configured_targets) != targets:
        raise ValueError("Configured LoRA targets disagree with model layout")

    if adapter_path:
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=True,
        )
        active = model.peft_config["default"]
        if active.r != int(lora_cfg["rank"]):
            raise ValueError("Saved adapter rank differs from configuration")
        if active.lora_alpha != int(lora_cfg["alpha"]):
            raise ValueError("Saved adapter alpha differs from configuration")
        if active.lora_dropout != 0.0:
            raise ValueError("Saved adapter dropout must be zero")
        verify_adapter_coverage(model, targets)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=int(lora_cfg["rank"]),
                lora_alpha=int(lora_cfg["alpha"]),
                lora_dropout=0.0,
                bias="none",
                target_modules=targets,
            ),
        )

    if config["optimization"]["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    model.config.use_cache = False
    model.to("cuda")
    model.train()

    report = inspect_trainable(model)
    report.update({
        "model": model_cfg["name"],
        "revision": model_cfg["revision"],
        "resolved_target_modules": targets,
        "adapter_path": str(adapter_path) if adapter_path else None,
    })
    return model, processor, report



def verify_adapter_coverage(model, expected_targets):
    """Check actual adapter locations, independent of saved suffix compaction."""
    actual = set()
    prefix = "base_model.model."

    for name, module in model.named_modules():
        adapters = getattr(module, "lora_A", {})
        if "default" not in adapters:
            continue
        if not name.startswith(prefix):
            raise ValueError("Unexpected adapter module prefix: " + name)
        actual.add(name[len(prefix):])

    expected = set(expected_targets)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "Loaded adapter coverage mismatch. Missing: {}; extra: {}".format(
                missing[:8], extra[:8]
            )
        )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    if args.report.exists():
        parser.error("Report already exists; choose a new path")

    config = read_config(args.config)
    model, processor, report = load_model(
        config,
        adapter_path=args.adapter,
        local_files_only=not args.allow_download,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")

    print("Trainable parameters:", report["trainable_parameters"])
    print("Trainable percent:", round(report["trainable_percent"], 4))
    print("Resolved LoRA modules:", len(report["resolved_target_modules"]))
    print("Report:", args.report)


if __name__ == "__main__":
    main()
