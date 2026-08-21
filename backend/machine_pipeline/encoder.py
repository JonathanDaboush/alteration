from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as Config


# ============================================================================
# RMSNorm
# ============================================================================
#
# INPUT:
#   x -> [..., hidden_dim]
#
# OUTPUT:
#   x -> [..., hidden_dim]
#
# PURPOSE:
#   Normalizes the magnitude of each vector without subtracting its mean,
#   then applies a learned per-channel scale.
#
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        input_dtype = x.dtype

        x = x.float()

        variance = x.pow(2).mean(
            dim=-1,
            keepdim=True,
        )

        x = x * torch.rsqrt(
            variance + self.eps
        )

        return self.weight * x.to(input_dtype)


# ============================================================================
# LoRA Linear
# ============================================================================
#
# INPUT:
#   x -> [..., in_dim]
#
# OUTPUT:
#   y -> [..., out_dim]
#
# PURPOSE:
#   Freezes the original Linear layer and learns a low-rank update:
#
#       y = base(x) + (alpha / rank) * B(A(x))
#
# ============================================================================

class LoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = Config.LORA_RANK,
        alpha: int = Config.LORA_ALPHA,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.base_layer = base_layer

        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

        self.rank = rank
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(
            base_layer.in_features,
            rank,
            bias=False,
        )

        self.lora_B = nn.Linear(
            rank,
            base_layer.out_features,
            bias=False,
        )

        nn.init.zeros_(
            self.lora_B.weight
        )

        self.dropout = (
            nn.Dropout(dropout)
            if dropout > 0
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        base_output = self.base_layer(x)

        lora_output = self.lora_B(
            self.lora_A(
                self.dropout(x)
            )
        )

        return (
            base_output
            + self.scaling * lora_output
        )


# ============================================================================
# LoRA Injection
# ============================================================================
#
# INPUT:
#   module -> model containing Linear layers
#
# OUTPUT:
#   int -> number of Linear layers replaced
#
# PURPOSE:
#   Replaces selected pretrained Linear layers with LoRA adapters.
#
# ============================================================================

def inject_lora(
    module: nn.Module,
    target_substrings: tuple[str, ...] = (
        "to_q",
        "to_k",
        "to_v",
        "to_out",
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "out_proj",
    ),
    rank: int = Config.LORA_RANK,
    alpha: int = Config.LORA_ALPHA,
) -> int:

    replacements = []

    for parent_name, parent_module in module.named_modules():

        for child_name, child_module in parent_module.named_children():

            if (
                isinstance(child_module, nn.Linear)
                and any(
                    substring in child_name
                    for substring in target_substrings
                )
            ):
                replacements.append(
                    (
                        parent_name,
                        parent_module,
                        child_name,
                        child_module,
                    )
                )

    for (
        _,
        parent_module,
        child_name,
        child_module,
    ) in replacements:

        setattr(
            parent_module,
            child_name,
            LoRALinear(
                child_module,
                rank=rank,
                alpha=alpha,
            ),
        )

    return len(replacements)


# ============================================================================
# Modality Projections
# ============================================================================
#
# INPUT:
#   text_hidden  -> [B, T_text, text_dim]
#   image_hidden -> [B, T_image, image_dim] or None
#   audio_hidden -> [B, T_audio, audio_dim] or None
#
# OUTPUT:
#   text  -> [B, T_text, hidden_dim]
#   image -> [B, T_image, hidden_dim] or None
#   audio -> [B, T_audio, hidden_dim] or None
#
# PURPOSE:
#   Converts every modality into the same hidden dimension so the Fusion
#   Transformer can process all modalities in one shared representation space.
#
# ============================================================================

class ModalityProjections(nn.Module):
    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        audio_dim: int,
        common_dim: int = Config.HIDDEN_DIM,
    ):
        super().__init__()

        self.text_proj = nn.Linear(
            text_dim,
            common_dim,
        )

        self.image_proj = nn.Linear(
            image_dim,
            common_dim,
        )

        self.audio_proj = nn.Linear(
            audio_dim,
            common_dim,
        )

    def forward(
        self,
        text_hidden: torch.Tensor,
        image_hidden: Optional[torch.Tensor] = None,
        audio_hidden: Optional[torch.Tensor] = None,
    ):

        text = self.text_proj(
            text_hidden
        )

        image = (
            self.image_proj(image_hidden)
            if image_hidden is not None
            else None
        )

        audio = (
            self.audio_proj(audio_hidden)
            if audio_hidden is not None
            else None
        )

        return text, image, audio


# ============================================================================
# Modality + Positional Embeddings
# ============================================================================
#
# INPUT:
#   x -> [B, seq_len, hidden_dim]
#   modality_id -> TEXT_ID, IMAGE_ID, or AUDIO_ID
#
# OUTPUT:
#   x -> [B, seq_len, hidden_dim]
#
# PURPOSE:
#   Adds two types of identity to every token:
#
#   modality identity:
#       tells the Transformer whether the token came from text, image, or
#       audio.
#
#   positional identity:
#       tells the Transformer where the token occurs within its modality.
#
# ============================================================================

class ModalityEmbeddings(nn.Module):
    TEXT_ID = 0
    IMAGE_ID = 1
    AUDIO_ID = 2

    def __init__(
        self,
        hidden_dim: int = Config.HIDDEN_DIM,
        max_seq_len: int = 4096,
    ):
        super().__init__()

        self.modality_embedding = nn.Embedding(
            3,
            hidden_dim,
        )

        self.text_pos = nn.Embedding(
            max_seq_len,
            hidden_dim,
        )

        self.image_pos = nn.Embedding(
            max_seq_len,
            hidden_dim,
        )

        self.audio_pos = nn.Embedding(
            max_seq_len,
            hidden_dim,
        )

    def add(
        self,
        x: torch.Tensor,
        modality_id: int,
    ) -> torch.Tensor:

        seq_len = x.shape[1]

        position_ids = torch.arange(
            seq_len,
            device=x.device,
        )

        modality_vector = (
            self.modality_embedding.weight[
                modality_id
            ]
        )

        if modality_id == self.TEXT_ID:
            position_vectors = self.text_pos(
                position_ids
            )

        elif modality_id == self.IMAGE_ID:
            position_vectors = self.image_pos(
                position_ids
            )

        elif modality_id == self.AUDIO_ID:
            position_vectors = self.audio_pos(
                position_ids
            )

        else:
            raise ValueError(
                f"Unknown modality_id: {modality_id}"
            )

        return (
            x
            + modality_vector
            + position_vectors
        )


# ============================================================================
# Multimodal Token Assembler
# ============================================================================
#
# INPUT:
#   text_tokens  -> [B, T_text, hidden_dim]
#   text_mask    -> [B, T_text]
#   image_tokens -> [B, T_image, hidden_dim] or None
#   image_mask   -> [B, T_image] or None
#   audio_tokens -> [B, T_audio, hidden_dim] or None
#   audio_mask   -> [B, T_audio] or None
#
# OUTPUT:
#   combined_tokens -> [B, T_total, hidden_dim]
#   combined_mask   -> [B, T_total]
#
# MASK:
#   True  = valid token
#   False = padding
#
# PURPOSE:
#   Adds modality and positional information, then concatenates all available
#   modality sequences into one Transformer sequence.
#
# ============================================================================

class MultimodalTokenAssembler(nn.Module):
    def __init__(
        self,
        hidden_dim: int = Config.HIDDEN_DIM,
    ):
        super().__init__()

        self.modality_embeddings = ModalityEmbeddings(
            hidden_dim
        )

    def forward(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        image_tokens: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
        audio_tokens: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ):

        tokens = []
        masks = []

        text_tokens = self.modality_embeddings.add(
            text_tokens,
            ModalityEmbeddings.TEXT_ID,
        )

        tokens.append(text_tokens)
        masks.append(
            text_mask.bool()
        )

        if image_tokens is not None:

            image_tokens = self.modality_embeddings.add(
                image_tokens,
                ModalityEmbeddings.IMAGE_ID,
            )

            tokens.append(image_tokens)

            if image_mask is None:
                image_mask = torch.ones(
                    image_tokens.shape[:2],
                    dtype=torch.bool,
                    device=image_tokens.device,
                )

            masks.append(
                image_mask.bool()
            )

        if audio_tokens is not None:

            audio_tokens = self.modality_embeddings.add(
                audio_tokens,
                ModalityEmbeddings.AUDIO_ID,
            )

            tokens.append(audio_tokens)

            if audio_mask is None:
                audio_mask = torch.ones(
                    audio_tokens.shape[:2],
                    dtype=torch.bool,
                    device=audio_tokens.device,
                )

            masks.append(
                audio_mask.bool()
            )

        combined_tokens = torch.cat(
            tokens,
            dim=1,
        )

        combined_mask = torch.cat(
            masks,
            dim=1,
        )

        return (
            combined_tokens,
            combined_mask,
        )


# ============================================================================
# SwiGLU Feed-Forward Network
# ============================================================================
#
# INPUT:
#   x -> [B, seq_len, hidden_dim]
#
# OUTPUT:
#   y -> [B, seq_len, hidden_dim]
#
# PURPOSE:
#   Expands the representation, uses a learned gate to control the value
#   representation, then projects the result back to hidden_dim.
#
# ============================================================================

class SwiGLUFeedForward(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        ffn_mult: int = Config.FFN_MULT,
        dropout: float = 0.0,
    ):
        super().__init__()

        raw_hidden = int(
            hidden_dim
            * ffn_mult
            * (2 / 3)
        )

        swiglu_hidden = (
            (raw_hidden + 7) // 8
        ) * 8

        self.gate_proj = nn.Linear(
            hidden_dim,
            swiglu_hidden,
            bias=False,
        )

        self.value_proj = nn.Linear(
            hidden_dim,
            swiglu_hidden,
            bias=False,
        )

        self.down_proj = nn.Linear(
            swiglu_hidden,
            hidden_dim,
            bias=False,
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        gate = F.silu(
            self.gate_proj(x)
        )

        value = self.value_proj(x)

        return self.dropout(
            self.down_proj(
                gate * value
            )
        )


# ============================================================================
# Multi-Head Self-Attention
# ============================================================================
#
# INPUT:
#   x -> [B, seq_len, hidden_dim]
#   key_padding_mask -> [B, seq_len]
#
# MASK:
#   True  = padding
#   False = valid
#
# OUTPUT:
#   y -> [B, seq_len, hidden_dim]
#
# PURPOSE:
#   Allows every valid token to attend to every other valid token.
#
#   This is the main mechanism through which text, image, and audio tokens
#   exchange information.
#
# ============================================================================

class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int = Config.HIDDEN_DIM,
        num_heads: int = Config.NUM_HEADS,
        dropout: float = Config.DROPOUT,
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError(
                "HIDDEN_DIM must be divisible by NUM_HEADS"
            )

        self.num_heads = num_heads
        self.head_dim = (
            hidden_dim // num_heads
        )

        self.dropout_p = dropout

        self.q_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.k_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.v_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.out_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.q_norm = RMSNorm(
            self.head_dim
        )

        self.k_norm = RMSNorm(
            self.head_dim
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ):

        batch, seq_len, hidden_dim = x.shape

        def split_heads(
            tensor: torch.Tensor,
        ) -> torch.Tensor:

            return (
                tensor
                .view(
                    batch,
                    seq_len,
                    self.num_heads,
                    self.head_dim,
                )
                .transpose(1, 2)
            )

        q = self.q_norm(
            split_heads(
                self.q_proj(x)
            )
        )

        k = self.k_norm(
            split_heads(
                self.k_proj(x)
            )
        )

        v = split_heads(
            self.v_proj(x)
        )

        attn_mask = None

        if key_padding_mask is not None:

            # key_padding_mask:
            #   True  = padding
            #   False = valid
            #
            # SDPA boolean mask:
            #   True  = attention allowed
            #   False = attention blocked

            attn_mask = (
                ~key_padding_mask
            )[:, None, None, :]

        attn_output = (
            F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=(
                    self.dropout_p
                    if self.training
                    else 0.0
                ),
            )
        )

        attn_output = (
            attn_output
            .transpose(1, 2)
            .reshape(
                batch,
                seq_len,
                hidden_dim,
            )
        )

        return self.out_proj(
            attn_output
        )


# ============================================================================
# Fusion Transformer Block
# ============================================================================
#
# INPUT:
#   x -> [B, seq_len, hidden_dim]
#   key_padding_mask -> [B, seq_len]
#
# OUTPUT:
#   x -> [B, seq_len, hidden_dim]
#
# PURPOSE:
#   Performs one complete round of multimodal reasoning:
#
#       RMSNorm
#           ↓
#       Self-Attention
#           ↓
#       Residual
#           ↓
#       RMSNorm
#           ↓
#       SwiGLU
#           ↓
#       Residual
#
# ============================================================================

class FusionTransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = Config.HIDDEN_DIM,
        num_heads: int = Config.NUM_HEADS,
        ffn_mult: int = Config.FFN_MULT,
        dropout: float = Config.DROPOUT,
    ):
        super().__init__()

        self.attn_norm = RMSNorm(
            hidden_dim
        )

        self.attn = MultiHeadSelfAttention(
            hidden_dim,
            num_heads,
            dropout,
        )

        self.ffn_norm = RMSNorm(
            hidden_dim
        )

        self.ffn = SwiGLUFeedForward(
            hidden_dim,
            ffn_mult,
            dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ):

        x = x + self.attn(
            self.attn_norm(x),
            key_padding_mask=key_padding_mask,
        )

        x = x + self.ffn(
            self.ffn_norm(x)
        )

        return x
