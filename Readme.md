Nemotron-Nano vLLM Infrastructure (L4 Optimized)
This repository provides a production-ready orchestration layer for deploying the NVIDIA Nemotron-Nano-9B-v2 hybrid model on restricted VRAM environments, specifically the NVIDIA L4 (24GB).

🚀 The Challenge
The Nemotron-Nano-9B-v2 is a hybrid Transformer-Mamba-2 model. While it supports 128k context, the infrastructure requirements are non-linear. Standard vLLM initialization on a single 24GB card often results in RuntimeError: Engine core initialization failed due to:

V1 Handshake Deadlocks: Socket timeouts in the new vLLM multi-process engine.

VRAM Exhaustion: Attempting to pre-allocate 131k context on a card that only has ~5GB of free space after weight loading.

🛠 Infrastructure Architecture
1. Engine De-escalation (V0 Stability)
We explicitly disable the vLLM V1 engine (VLLM_USE_V1=0).

Reason: In notebook and containerized environments, the V1 SyncMPClient fails its IPC handshake during the complex memory-mapping of hybrid weights.

Solution: Forcing the V0 In-process engine eliminates the socket requirement and provides a stable boot sequence.

2. VRAM Budgeting (The 24GB Logic)
We implement a strict memory budget to ensure 100% uptime:

Model Weights: ~18.2 GB (FP16).

Mamba-2 States: ~1.5 GB.

Optimized Context: Capped at 32,768 tokens (requires ~3.2 GB KV Cache).

Total Footprint: ~22.9 GB, leaving a safe ~1.1 GB buffer for activation peaks.

3. Precision Strategy
To maintain the accuracy of the Recurrent SSM (Mamba) layers, we force mamba_ssm_cache_dtype="float32". Using lower precision for the SSM states leads to divergence in long-context conversational AI.

📦 Quick Start
Python

# Ensure environment is set BEFORE imports
import os
os.environ["VLLM_USE_V1"] = "0"

from vllm import LLM

llm = LLM(
    model="nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    max_model_len=32768,
    gpu_memory_utilization=0.8,
    mamba_ssm_cache_dtype="float32",
    enforce_eager=True
)
🧠 Infrastructure "Meme"
The Hype: 128k Context on a 9B model! 🚀

The Reality: 24GB VRAM. 🔋

The Senior Fix: 32k Context + Stable V0 Engine = 100% Reliability. 😎
