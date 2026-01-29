"""Quick script to inspect DINOv3 model architecture and find correct LoRA target module names."""

import modal

app = modal.App("inspect-dinov3")

hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install("transformers>=4.56.0", "huggingface_hub")
)


@app.function(image=image, gpu="T4", timeout=300, secrets=[hf_secret])
def inspect_dinov3():
    import torch
    from transformers import AutoModel
    import os
    from huggingface_hub import login

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    model_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    print(f"Loading {model_name}...")

    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)

    print("\n" + "=" * 80)
    print("MODEL STRUCTURE - All named modules with Linear layers:")
    print("=" * 80)

    linear_modules = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            linear_modules.append((name, module.in_features, module.out_features))

    # Print all Linear layer names
    for name, in_f, out_f in linear_modules:
        print(f"  {name}: Linear({in_f}, {out_f})")

    print("\n" + "=" * 80)
    print("ATTENTION-RELATED LINEAR LAYERS (for LoRA):")
    print("=" * 80)

    attention_layers = [m for m in linear_modules if any(k in m[0].lower() for k in ['attention', 'attn', 'qkv', 'proj'])]
    for name, in_f, out_f in attention_layers:
        print(f"  {name}: Linear({in_f}, {out_f})")

    print("\n" + "=" * 80)
    print("UNIQUE MODULE NAME PATTERNS:")
    print("=" * 80)

    # Extract unique patterns
    patterns = set()
    for name, _, _ in linear_modules:
        parts = name.split('.')
        for part in parts:
            if any(c.isalpha() for c in part):
                patterns.add(part)

    print("  " + ", ".join(sorted(patterns)))

    # Get first few layer names to see the structure
    print("\n" + "=" * 80)
    print("SUGGESTED LORA TARGET MODULES:")
    print("=" * 80)

    # Find qkv-related names
    qkv_names = set()
    for name, _, _ in linear_modules:
        if 'attention' in name.lower() or 'attn' in name.lower():
            # Get the last component (actual layer name)
            last_part = name.split('.')[-1]
            qkv_names.add(last_part)

    print(f"  Attention layer names found: {qkv_names}")

    return list(qkv_names)


@app.local_entrypoint()
def main():
    result = inspect_dinov3.remote()
    print(f"\nResult: {result}")
