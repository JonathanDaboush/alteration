import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Optional

from . import config as Config

from .encoder import (
    RMSNorm,
    FusionTransformerBlock,
    ModalityProjections,
    MultimodalTokenAssembler,
)


# ============================================================================
# FUSION TRANSFORMER
# ============================================================================
#
# INPUT:
#   tokens: [batch, total_seq_len, hidden_dim]
#   attention_mask: [batch, total_seq_len]
#       True = valid token
#       False = padding
#
# OUTPUT:
#   hidden: [batch, total_seq_len, hidden_dim]
#
# PURPOSE:
#   Learns relationships between the text, image, and audio tokens through
#   repeated self-attention and feed-forward layers.
#
# ============================================================================

class FusionTransformer(nn.Module):
    def __init__(
        self,
        hidden_dim: int = Config.HIDDEN_DIM,
        num_layers: int = Config.NUM_LAYERS,
        num_heads: int = Config.NUM_HEADS,
        ffn_mult: int = Config.FFN_MULT,
        dropout: float = Config.DROPOUT,
        gradient_checkpointing: bool = Config.GRADIENT_CHECKPOINTING,
    ):
        super().__init__()

        self.blocks = nn.ModuleList(
            [
                FusionTransformerBlock(
                    hidden_dim,
                    num_heads,
                    ffn_mult,
                    dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = RMSNorm(hidden_dim)
        self.gradient_checkpointing = gradient_checkpointing

    def forward(
        self,
        tokens: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        # Convert True = valid into True = padding for the attention layer.
        key_padding_mask = None

        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()

        hidden = tokens

        # Repeatedly refine the multimodal representation.
        for block in self.blocks:

            if self.gradient_checkpointing and self.training:
                hidden = checkpoint(
                    block,
                    hidden,
                    key_padding_mask,
                    use_reentrant=False,
                )
            else:
                hidden = block(
                    hidden,
                    key_padding_mask,
                )

        return self.final_norm(hidden)


# ============================================================================
# CONDITIONING HEAD
# ============================================================================
#
# INPUT:
#   hidden: [batch, total_seq_len, hidden_dim]
#
# OUTPUT:
#   conditioning: [batch, total_seq_len, output_dim]
#
# PURPOSE:
#   Converts the fused multimodal representation into the sequence used to
#   condition the generative backbone.
#
# ============================================================================

class ConditioningHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int = Config.HIDDEN_DIM,
        output_dim: int = Config.HIDDEN_DIM,
    ):
        super().__init__()

        self.norm = RMSNorm(hidden_dim)
        self.proj = nn.Linear(
            hidden_dim,
            output_dim,
        )

    def forward(
        self,
        hidden: torch.Tensor,
    ) -> torch.Tensor:

        return self.proj(
            self.norm(hidden)
        )


# ============================================================================
# DIRECT LATENT HEAD
# ============================================================================
#
# INPUT:
#   hidden: [batch, total_seq_len, hidden_dim]
#   attention_mask: [batch, total_seq_len]
#       True = valid token
#       False = padding
#
# OUTPUT:
#   predicted_latent: [batch, latent_dim]
#
# PURPOSE:
#   Pools only the valid multimodal tokens into one vector and uses that
#   representation to predict the latent for the direct generation path.
#
#   Padding tokens are excluded from the pooling operation.
#
# ============================================================================

class DirectLatentHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int = Config.HIDDEN_DIM,
        latent_dim: int = Config.HIDDEN_DIM,
    ):
        super().__init__()

        self.norm = RMSNorm(hidden_dim)

        self.proj = nn.Linear(
            hidden_dim,
            latent_dim,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:

        # [batch, seq_len] -> [batch, seq_len, 1]
        mask = attention_mask.unsqueeze(-1).to(
            hidden.dtype
        )

        # Remove padding tokens from the representation.
        masked_hidden = hidden * mask

        # Count the valid tokens in each sequence.
        valid_tokens = mask.sum(
            dim=1
        ).clamp_min(1.0)

        # Masked mean:
        #
        # [batch, seq_len, hidden_dim]
        #              ↓
        #       sum valid tokens
        #              ↓
        #       divide by valid count
        #              ↓
        # [batch, hidden_dim]
        pooled = (
            masked_hidden.sum(dim=1)
            / valid_tokens
        )

        return self.proj(
            self.norm(pooled)
        )


# ============================================================================
# MULTIMODAL ENCODER
# ============================================================================
#
# INPUT:
#   text_hidden: [batch, text_tokens, text_dim]
#   text_mask: [batch, text_tokens]
#
#   image_hidden: [batch, image_tokens, image_dim] or None
#   image_mask: [batch, image_tokens] or None
#
#   audio_hidden: [batch, audio_tokens, audio_dim] or None
#   audio_mask: [batch, audio_tokens] or None
#
# OUTPUT:
#   hidden_states:
#       [batch, total_seq_len, hidden_dim]
#
#   conditioning:
#       [batch, total_seq_len, hidden_dim]
#
#   predicted_latent:
#       [batch, latent_dim]
#
#   attention_mask:
#       [batch, total_seq_len]
#
# PURPOSE:
#   Acts as the master multimodal encoder. It takes the representations
#   produced by the pretrained text, image, and audio encoders, projects them
#   into a shared space, adds modality and positional information, combines
#   them into one sequence, performs cross-modal reasoning, and produces the
#   representations required by the generator.
#
#   This is the single MultimodalEncoder used by both training and
#   generation: every consumer in training.py (training_step, direct_generate,
#   and the conditioning fed into flow_matching_generate /
#   epsilon_diffusion_generate) needs both conditioning and predicted_latent,
#   so this is the only definition of MultimodalEncoder in the codebase.
#
# ============================================================================

class MultimodalEncoder(nn.Module):
    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        audio_dim: int,
        hidden_dim: int = Config.HIDDEN_DIM,
        num_layers: int = Config.NUM_LAYERS,
        num_heads: int = Config.NUM_HEADS,
        ffn_mult: int = Config.FFN_MULT,
        dropout: float = Config.DROPOUT,
        gradient_checkpointing: bool = Config.GRADIENT_CHECKPOINTING,
    ):
        super().__init__()

        # Projects each modality into the shared hidden dimension.
        self.projections = ModalityProjections(
            text_dim,
            image_dim,
            audio_dim,
            hidden_dim,
        )

        # Adds modality/position information and assembles one token sequence.
        self.assembler = MultimodalTokenAssembler(
            hidden_dim
        )

        # Learns relationships between all modalities.
        self.fusion = FusionTransformer(
            hidden_dim,
            num_layers,
            num_heads,
            ffn_mult,
            dropout,
            gradient_checkpointing,
        )

        # Produces the sequence used to condition the generator.
        self.conditioning_head = ConditioningHead(
            hidden_dim,
            hidden_dim,
        )

        # Produces the direct latent prediction.
        self.direct_latent_head = DirectLatentHead(
            hidden_dim,
            hidden_dim,
        )

    def forward(
        self,
        text_hidden: torch.Tensor,
        text_mask: torch.Tensor,
        image_hidden: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
        audio_hidden: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ):
        # Project all available modalities into the shared hidden dimension.
        text, image, audio = self.projections(
            text_hidden,
            image_hidden,
            audio_hidden,
        )

        # Add modality/position information and assemble one sequence.
        tokens, attention_mask = self.assembler(
            text_tokens=text,
            text_mask=text_mask,
            image_tokens=image,
            image_mask=image_mask,
            audio_tokens=audio,
            audio_mask=audio_mask,
        )

        # Perform cross-modal reasoning through self-attention.
        hidden = self.fusion(
            tokens,
            attention_mask,
        )

        # Preserve every token for the generative model's conditioning.
        conditioning = self.conditioning_head(
            hidden
        )

        # Pool only valid tokens for the direct latent path.
        predicted_latent = self.direct_latent_head(
            hidden,
            attention_mask,
        )

        return {
            "hidden_states": hidden,
            "conditioning": conditioning,
            "predicted_latent": predicted_latent,
            "attention_mask": attention_mask,
        }


# ============================================================================
# EMA
# ============================================================================
#
# INPUT:
#   model: the actively trained model
#
# OUTPUT:
#   shadow: a smoothed copy of the model weights
#
# PURPOSE:
#   Maintains an exponentially smoothed version of the model parameters.
#   The EMA weights can be applied to the model for inference or checkpointing.
#
# ============================================================================

class EMA:
    def __init__(
        self,
        model: nn.Module,
        decay: float = Config.EMA_DECAY,
    ):
        self.decay = decay
        self.num_updates = 0

        self.shadow = {
            name: value.clone().detach()
            for name, value in model.state_dict().items()
        }

    def _current_decay(self) -> float:
        # Gradually increase the effective decay during early training.
        return min(
            self.decay,
            (1 + self.num_updates)
            / (10 + self.num_updates),
        )

    @torch.no_grad()
    def update(
        self,
        model: nn.Module,
    ):
        decay = self._current_decay()

        for name, current_value in model.state_dict().items():

            if current_value.dtype.is_floating_point:
                self.shadow[name].mul_(decay).add_(
                    current_value,
                    alpha=1.0 - decay,
                )
            else:
                self.shadow[name] = current_value.clone()

        self.num_updates += 1

    def apply_to(
        self,
        model: nn.Module,
    ):
        # Replace the model's current weights with the smoothed EMA weights.
        model.load_state_dict(
            self.shadow,
            strict=False,
        )
