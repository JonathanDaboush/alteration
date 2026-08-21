from typing import  Literal
import torch
from accelerate import Accelerator

#looks if using cuda and if it supports bf16, if not then it will use fp16, if not then it will use fp32
device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda" and torch.cuda.is_bf16_supported():
    
    compute_dtype = torch.bfloat16
    mixed_precision: Literal["bf16", "fp16", "no"] = "bf16"
elif device == "cuda":
    
    compute_dtype = torch.float16
    mixed_precision = "fp16"
else:
   
    compute_dtype = torch.float32
    mixed_precision = "no"

#accelarator is used to handle mixed precision and device placement
accelerator = Accelerator(
    mixed_precision=mixed_precision,
    gradient_accumulation_steps=4,
)

device = accelerator.device 
# global variables that will be used in the pipeline
# Size of the hidden representation in the model
HIDDEN_DIM: int = 1024

# --- Fusion Transformer size ------------------------------------------
# Number of Transformer layers in the fusion module
NUM_LAYERS: int = 8

# Number of attention heads per Transformer layer
NUM_HEADS: int = 16

# Multiplier for the inner feed-forward dimension (FFN dim = HIDDEN_DIM * FFN_MULT)
FFN_MULT: int = 4

# Dropout probability applied in the Transformer (attention, FFN, etc.)
DROPOUT: float = 0.1

# Base learning rate for the optimizer
LEARNING_RATE: float = 1e-4

# L2 weight decay coefficient for regularization
WEIGHT_DECAY: float = 0.01

# Maximum gradient norm for gradient clipping (stabilizes training)
MAX_GRAD_NORM: float = 1.0

# Decay factor for Exponential Moving Average (EMA) of model weights
EMA_DECAY: float = 0.999

# Number of warmup steps before EMA starts tracking weights
EMA_WARMUP_STEPS: int = 2000

# Weight for the direct latent loss term in the total objective
DIRECT_LATENT_WEIGHT: float = 0.1

# Training objective: "flow_matching" or "epsilon_diffusion"
OBJECTIVE: Literal["flow_matching", "epsilon_diffusion"] = "flow_matching"

# Number of timesteps used during training for the diffusion/flow process
NUM_TRAIN_TIMESTEPS: int = 1000

# Number of denoising steps used at inference time
INFERENCE_STEPS: int = 30

# Rank of LoRA adapters (low-rank update dimension)
LORA_RANK: int = 16

# LoRA alpha scaling factor (often used as lora_alpha / lora_rank)
LORA_ALPHA: int = 32

# Whether to enable gradient checkpointing to save memory (slower, less VRAM)
GRADIENT_CHECKPOINTING: bool = False

# Whether to compile the model (e.g., with torch.compile) for speedups
COMPILE_MODEL: bool = False