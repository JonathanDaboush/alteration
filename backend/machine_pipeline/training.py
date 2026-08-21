import math
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors.torch import save_file as safetensors_save
    from safetensors.torch import load_file as safetensors_load
except ImportError:
    from torch import save as safetensors_save
    from torch import load as safetensors_load

from .transformer import EMA

# ============================================================================
# sample_flow_timesteps
# ============================================================================
#
# INPUT:
#   batch_size: int
#   device: torch.device
#   mean, std: floats — parameters of the underlying Normal distribution
#
# OUTPUT:
#   t: [batch_size] — continuous values in (0, 1)
#
# PURPOSE:
#   Sample the interpolation coefficient t used by flow matching. Rather
#   than sampling t uniformly, t = sigmoid(u) with u ~ Normal(mean, std)
#   concentrates samples around t=0.5, the medium-noise region where the
#   model has the most useful denoising work to do (SD3's logit-normal
#   timestep sampling).
#
# ============================================================================

def sample_flow_timesteps(batch_size: int, device: torch.device, mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    u = torch.randn(batch_size, device=device) * std + mean
    return torch.sigmoid(u)


# ============================================================================
# flow_matching_training_step
# ============================================================================
#
# INPUT:
#   velocity_model: nn.Module — predicts velocity given (noisy_latent, t, conditioning)
#   clean_latent: [batch, ...latent_shape...] — target latent (e.g. VAE encoding)
#   conditioning: [batch, cond_seq_len, hidden_dim] — per-token conditioning
#       sequence consumed via cross-attention
#
# OUTPUT:
#   dict with:
#       loss: scalar
#       predicted_velocity, target_velocity, noisy_latent, t
#
# PURPOSE:
#   One training step of rectified-flow matching (as used by SD3/FLUX).
#   Builds a straight-line interpolation between noise and the clean
#   target, and trains the model to predict the constant velocity of that
#   line. The straight-line target is simpler to fit than the curved paths
#   implied by classical diffusion, which is why flow matching converges
#   faster and samples in far fewer steps.
#
# ============================================================================

def flow_matching_training_step(
    velocity_model: nn.Module,
    clean_latent: torch.Tensor,
    conditioning: torch.Tensor,
):
    batch_size = clean_latent.shape[0]

    noise = torch.randn_like(clean_latent)
    t = sample_flow_timesteps(batch_size, clean_latent.device)

    # Broadcast t against the latent's remaining dims, e.g.
    # [batch] -> [batch, 1, 1, 1] for an image latent [batch, C, H, W].
    t_broadcast = t.view(batch_size, *([1] * (clean_latent.dim() - 1)))

    # Straight-line path: t=0 -> clean_latent, t=1 -> noise.
    noisy_latent = (1 - t_broadcast) * clean_latent + t_broadcast * noise

    # Target is the line's constant velocity — independent of t.
    target_velocity = noise - clean_latent

    predicted_velocity = velocity_model(noisy_latent, t, encoder_hidden_states=conditioning)
    loss = F.mse_loss(predicted_velocity, target_velocity)

    return {
        "loss": loss,
        "predicted_velocity": predicted_velocity,
        "target_velocity": target_velocity,
        "noisy_latent": noisy_latent,
        "t": t,
    }


# ============================================================================
# flow_matching_generate
# ============================================================================
#
# INPUT:
#   velocity_model: nn.Module
#   shape: tuple — shape of the latent to generate
#   conditioning: [batch, cond_seq_len, hidden_dim]
#   device: torch.device
#   num_inference_steps: int
#
# OUTPUT:
#   latent: [*shape] — the generated (clean) latent
#
# PURPOSE:
#   Sample by solving the flow-matching ODE from t=1 (pure noise) down to
#   t=0 (clean latent) with explicit Euler steps. Because the training
#   path is a straight line, the true velocity field is close to constant
#   along each segment, so Euler stepping works well with few steps
#   (production systems built on this objective typically sample in
#   4-30 steps rather than diffusion's traditional 50-1000).
#
# ============================================================================

@torch.no_grad()
def flow_matching_generate(
    velocity_model: nn.Module,
    shape: tuple[int, ...],
    conditioning: torch.Tensor,
    device: torch.device,
    num_inference_steps: int,
):
    latent = torch.randn(shape, device=device)  # t=1: pure noise
    timesteps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device)

    for i in range(num_inference_steps):
        t_current, t_next = timesteps[i], timesteps[i + 1]
        dt = t_next - t_current  # negative, t is decreasing

        t_batch = t_current.expand(shape[0])
        predicted_velocity = velocity_model(latent, t_batch, encoder_hidden_states=conditioning)

        # Euler step: x_{t+dt} = x_t + dt * velocity
        latent = latent + dt * predicted_velocity

    return latent


# ============================================================================
# direct_latent_training_step
# ============================================================================
#
# INPUT:
#   predicted_latent: [batch, hidden_dim] — from a DirectLatentHead
#   target_latent: [batch, hidden_dim]
#
# OUTPUT:
#   loss: scalar
#
# PURPOSE:
#   Auxiliary one-shot objective: directly regress the pooled target
#   latent with no iterative refinement, noise, or timesteps.
#
# ============================================================================

def direct_latent_training_step(predicted_latent: torch.Tensor, target_latent: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(predicted_latent, target_latent)


# ============================================================================
# combined_loss
# ============================================================================
#
# INPUT:
#   generative_loss: scalar — flow-matching or epsilon-diffusion loss
#   direct_loss: scalar — direct-latent auxiliary loss
#   direct_weight: float — downweighting factor for the auxiliary term
#
# OUTPUT:
#   total loss: scalar
#
# PURPOSE:
#   Combine the dominant generative objective with the downweighted
#   auxiliary direct-latent objective into a single scalar to backprop.
#
# ============================================================================

def combined_loss(
    generative_loss: torch.Tensor,
    direct_loss: torch.Tensor,
    direct_weight: float,
) -> torch.Tensor:
    return generative_loss + direct_weight * direct_loss


# ============================================================================
# epsilon_diffusion_training_step  (legacy — for pretrained epsilon-prediction backbones)
# ============================================================================
#
# INPUT:
#   diffusion_model: nn.Module — predicts noise given (noisy_latent, timestep, conditioning)
#   scheduler: diffusers-style noise scheduler
#   clean_latent: [batch, ...latent_shape...]
#   conditioning: [batch, cond_seq_len, hidden_dim]
#   timestep: [batch] — discrete integer noise-level index
#
# OUTPUT:
#   dict with:
#       loss: scalar
#       predicted_noise, target_noise, noisy_latent
#
# PURPOSE:
#   Classical DDPM-style objective: predict the noise added to a clean
#   latent at a given discrete timestep. Kept for fine-tuning pretrained
#   backbones (e.g. SD 1.x/2.x/XL) that were trained this way — an
#   epsilon-prediction model cannot be fine-tuned with a flow-matching
#   loss, since the training target has a different mathematical meaning.
#
# ============================================================================

def epsilon_diffusion_training_step(
    diffusion_model: nn.Module,
    scheduler: Any,
    clean_latent: torch.Tensor,
    conditioning: torch.Tensor,
    timestep: torch.Tensor,
):
    noise = torch.randn_like(clean_latent)

    # Scheduler defines the exact noise schedule (variance-preserving,
    # variance-exploding, etc.); low timestep -> mostly clean, high -> mostly noise.
    noisy_latent = scheduler.add_noise(clean_latent, noise, timestep)

    output = diffusion_model(noisy_latent, timestep, encoder_hidden_states=conditioning)
    predicted_noise = output.sample

    loss = F.mse_loss(predicted_noise, noise)

    return {
        "loss": loss,
        "predicted_noise": predicted_noise,
        "target_noise": noise,
        "noisy_latent": noisy_latent,
    }


# ============================================================================
# sample_diffusion_timesteps
# ============================================================================
#
# INPUT:
#   batch_size: int
#   scheduler: diffusers-style noise scheduler
#   device: torch.device
#
# OUTPUT:
#   timestep: [batch_size] — long tensor of discrete timestep indices
#
# PURPOSE:
#   Uniformly sample a training timestep per example so the model learns
#   to denoise across the entire noise schedule, not just one slice of it.
#
# ============================================================================

def sample_diffusion_timesteps(batch_size: int, scheduler: Any, device: torch.device) -> torch.Tensor:
    return torch.randint(
        low=0,
        high=scheduler.config.num_train_timesteps,
        size=(batch_size,),
        device=device,
    ).long()


# ============================================================================
# epsilon_diffusion_generate  (legacy)
# ============================================================================
#
# INPUT:
#   diffusion_model: nn.Module
#   scheduler: diffusers-style noise scheduler
#   shape: tuple — shape of the latent to generate
#   conditioning: [batch, cond_seq_len, hidden_dim]
#   device: torch.device
#   num_inference_steps: int
#
# OUTPUT:
#   latent: [*shape] — the generated (clean) latent
#
# PURPOSE:
#   Classical iterative denoising: repeatedly predict noise and let the
#   scheduler step to a less-noisy latent. `set_timesteps(N)` maps the N
#   requested inference steps onto however many steps the model was
#   trained across — training and inference step counts are decoupled.
#
# ============================================================================

@torch.no_grad()
def epsilon_diffusion_generate(
    diffusion_model: nn.Module,
    scheduler,
    shape: tuple,
    conditioning: torch.Tensor,
    device,
    num_inference_steps: int,
):
    latent = torch.randn(shape, device=device)
    scheduler.set_timesteps(num_inference_steps, device=device)

    for timestep in scheduler.timesteps:
        output = diffusion_model(latent, timestep, encoder_hidden_states=conditioning)
        predicted_noise = output.sample
        latent = scheduler.step(predicted_noise, timestep, latent).prev_sample

    return latent


# ============================================================================
# direct_generate
# ============================================================================
#
# INPUT:
#   model: MultimodalEncoder
#   text_hidden: [batch, T_text, text_dim]
#   text_mask: [batch, T_text] or None — defaults to all-valid if omitted,
#       since MultimodalEncoder.forward requires a text_mask
#   image_hidden: [batch, T_image, image_dim] or None
#   image_mask: [batch, T_image] or None
#   audio_hidden: [batch, T_audio, audio_dim] or None
#   audio_mask: [batch, T_audio] or None
#
# OUTPUT:
#   predicted_latent: [batch, hidden_dim]
#
# PURPOSE:
#   One-shot generation with no iterative solver: run the multimodal
#   encoder forward and return its direct-latent head output directly.
#
# ============================================================================

@torch.no_grad()
def direct_generate(
    model: nn.Module,
    text_hidden: torch.Tensor,
    text_mask: Optional[torch.Tensor] = None,
    image_hidden: Optional[torch.Tensor] = None,
    image_mask: Optional[torch.Tensor] = None,
    audio_hidden: Optional[torch.Tensor] = None,
    audio_mask: Optional[torch.Tensor] = None,
):
    if text_mask is None:
        text_mask = torch.ones(
            text_hidden.shape[:2],
            dtype=torch.bool,
            device=text_hidden.device,
        )

    outputs = model(
        text_hidden=text_hidden,
        text_mask=text_mask,
        image_hidden=image_hidden,
        image_mask=image_mask,
        audio_hidden=audio_hidden,
        audio_mask=audio_mask,
    )
    return outputs["predicted_latent"]


# ============================================================================
# find_nonfinite_gradients / check_model_parameters / diagnose_model
# ============================================================================
#
# INPUT:
#   model: nn.Module
#
# OUTPUT:
#   find_nonfinite_gradients -> list[str] of parameter names with NaN/Inf grads
#   check_model_parameters   -> list[str] of parameter names with NaN/Inf values
#   diagnose_model           -> dict summary, also prints a report
#
# PURPOSE:
#   Localize a NaN loss to either the gradients (unstable backward pass)
#   or the parameters themselves (corrupted checkpoint, or a prior
#   unclipped update that already pushed a weight to inf) before touching
#   any hyperparameters.
#
# ============================================================================

def find_nonfinite_gradients(model: nn.Module) -> list[str]:
    bad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all():
            bad.append(name)
    return bad


def check_model_parameters(model: nn.Module) -> list[str]:
    bad = []
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            bad.append(name)
    return bad


def diagnose_model(model: nn.Module) -> dict:
    print("\n========== MODEL DIAGNOSTICS ==========")

    bad_parameters = check_model_parameters(model)
    if bad_parameters:
        print("\nWARNING: Non-finite parameters found:")
        for name in bad_parameters:
            print("  ", name)
    else:
        print("\nAll parameters are finite.")

    return {"non_finite_parameters": bad_parameters}


# ============================================================================
# training_step
# ============================================================================
#
# INPUT:
#   model: MultimodalEncoder
#   generative_model: nn.Module — velocity model (flow matching) or
#       diffusion model (epsilon diffusion), selected by config.OBJECTIVE
#   batch: dict with text_hidden, text_mask? (defaults to all-valid),
#       image_hidden?, image_mask?, audio_hidden?, audio_mask?,
#       clean_latent, target_direct_latent
#   config: Config — supplies OBJECTIVE, DIRECT_LATENT_WEIGHT
#   scheduler: diffusers-style noise scheduler — required only when
#       config.OBJECTIVE == "epsilon_diffusion"
#
# OUTPUT:
#   dict with:
#       loss, generative_loss (detached), direct_loss (detached), outputs
#
# PURPOSE:
#   One forward pass + loss computation for a single batch. Runs the
#   multimodal encoder once to get conditioning + the direct-latent
#   prediction, then trains the generative objective (flow matching or
#   epsilon diffusion) and the auxiliary direct-latent objective jointly.
#   Backward/optimizer steps happen in the training loop, so this stays
#   reusable for validation-loss computation as well.
#
# ============================================================================

def training_step(
    model: nn.Module,
    generative_model: nn.Module,
    batch: dict,
    config,
    scheduler=None,
):
    text_hidden = batch["text_hidden"]
    image_hidden = batch.get("image_hidden")
    audio_hidden = batch.get("audio_hidden")
    clean_latent = batch["clean_latent"]
    target_direct_latent = batch["target_direct_latent"]

    # text_mask is required by MultimodalEncoder.forward (unlike image/audio
    # masks, it has no default there) — if the batch doesn't supply one,
    # treat every text token as valid rather than crash.
    text_mask = batch.get("text_mask")
    if text_mask is None:
        text_mask = torch.ones(
            text_hidden.shape[:2],
            dtype=torch.bool,
            device=text_hidden.device,
        )
    image_mask = batch.get("image_mask")
    audio_mask = batch.get("audio_mask")

    outputs = model(
        text_hidden=text_hidden,
        text_mask=text_mask,
        image_hidden=image_hidden,
        image_mask=image_mask,
        audio_hidden=audio_hidden,
        audio_mask=audio_mask,
    )
    conditioning = outputs["conditioning"]
    predicted_direct_latent = outputs["predicted_latent"]

    if config.OBJECTIVE == "flow_matching":
        generative_result = flow_matching_training_step(
            velocity_model=generative_model,
            clean_latent=clean_latent,
            conditioning=conditioning,
        )
    else:
        assert scheduler is not None, "epsilon_diffusion objective requires a scheduler"
        timestep = sample_diffusion_timesteps(clean_latent.shape[0], scheduler, clean_latent.device)
        generative_result = epsilon_diffusion_training_step(
            diffusion_model=generative_model,
            scheduler=scheduler,
            clean_latent=clean_latent,
            conditioning=conditioning,
            timestep=timestep,
        )

    generative_loss = generative_result["loss"]

    direct_loss = direct_latent_training_step(
        predicted_latent=predicted_direct_latent,
        target_latent=target_direct_latent,
    )

    loss = combined_loss(
        generative_loss=generative_loss,
        direct_loss=direct_loss,
        direct_weight=config.DIRECT_LATENT_WEIGHT,
    )

    return {
        "loss": loss,
        "generative_loss": generative_loss.detach(),
        "direct_loss": direct_loss.detach(),
        "outputs": outputs,
    }


# ============================================================================
# train
# ============================================================================
#
# INPUT:
#   model: MultimodalEncoder
#   generative_model: nn.Module
#   optimizer: torch.optim.Optimizer
#   lr_scheduler: torch.optim.lr_scheduler
#   dataloader: torch.utils.data.DataLoader
#   num_epochs: int
#   accelerator: accelerate.Accelerator
#   config: Config
#   scheduler: diffusers-style noise scheduler — only for epsilon_diffusion
#
# OUTPUT:
#   (model, ema): the trained model and its EMA tracker
#
# PURPOSE:
#   Full training loop: forward -> loss -> backward, with gradient
#   accumulation, gradient clipping, optimizer/scheduler steps, and an EMA
#   update. `accelerator.accumulate(model)` + `accelerator.sync_gradients`
#   ensure clipping/optimizer-step/EMA-update only fire on the micro-batch
#   where a real parameter update actually occurs.
#
# ============================================================================

def train(
    model: nn.Module,
    generative_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    dataloader,
    num_epochs: int,
    accelerator,
    config,
    scheduler=None,
):
    if config.COMPILE_MODEL:
        model = torch.compile(model)
        generative_model = torch.compile(generative_model)

    model, generative_model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        model, generative_model, optimizer, dataloader, lr_scheduler
    )

    ema = EMA(model, decay=config.EMA_DECAY)
    global_step = 0

    for epoch in range(num_epochs):
        model.train()

        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(model):
                result = training_step(
                    model=model,
                    generative_model=generative_model,
                    batch=batch,
                    config=config,
                    scheduler=scheduler,
                )
                loss = result["loss"]

                accelerator.backward(loss)

                # Clip only once gradients are fully accumulated — clipping
                # partially-accumulated gradients uses the wrong scale.
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                if accelerator.sync_gradients:
                    unwrapped_model = accelerator.unwrap_model(model)
                    ema.update(unwrapped_model)
                    global_step += 1

            if accelerator.is_main_process:
                print(
                    f"epoch={epoch} step={step} global_step={global_step} "
                    f"loss={loss.item():.6f} "
                    f"generative={result['generative_loss'].item():.6f} "
                    f"direct={result['direct_loss'].item():.6f}"
                )

    return model, ema


# ============================================================================
# config_to_dict
# ============================================================================
#
# INPUT:
#   config: either a dataclass instance, or a plain module/namespace of
#       UPPER_CASE constants (as with `import config as Config` elsewhere
#       in this codebase)
#
# OUTPUT:
#   dict — a plain, JSON/torch.save-friendly snapshot of the config values
#
# PURPOSE:
#   `dataclasses.asdict()` only accepts dataclass instances — it raises on
#   a plain module, which is how config is actually used elsewhere in this
#   codebase (`import config as Config`, `Config.HIDDEN_DIM`, ...). This
#   normalizes either shape into a plain dict so save_checkpoint works
#   regardless of which one is passed in.
#
# ============================================================================

def config_to_dict(config) -> dict:
    if is_dataclass(config) and not isinstance(config, type):
        return asdict(config)

    # Plain module or namespace: capture only the UPPER_CASE constants,
    # skipping imports, dunders, and helper functions.
    return {
        name: value
        for name, value in vars(config).items()
        if name.isupper()
    }


# ============================================================================
# save_checkpoint
# ============================================================================
#
# INPUT:
#   model: MultimodalEncoder
#   optimizer: torch.optim.Optimizer
#   lr_scheduler: torch.optim.lr_scheduler
#   ema: EMA
#   step: int
#   config: Config
#   path: str — base path, extensions are appended
#   accelerator: accelerate.Accelerator
#
# OUTPUT:
#   Writes three files:
#       {path}.safetensors            — model weights (tensors only)
#       {path}.ema.safetensors        — EMA shadow weights (tensors only)
#       {path}.training_state.pt      — optimizer/scheduler state, step, config
#
# PURPOSE:
#   Split the checkpoint so weights-only consumers (inference, publishing)
#   never need to touch a pickle file. safetensors is memory-mappable and
#   loadable without executing arbitrary code; the training-state file
#   carries everything safetensors' flat tensor schema can't represent.
#
# ============================================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    ema,
    step: int,
    config,
    path: str,
    accelerator,
):
    if not accelerator.is_main_process:
        return

    unwrapped_model = accelerator.unwrap_model(model)

    weights_path = f"{path}.safetensors"
    ema_path = f"{path}.ema.safetensors"
    state_path = f"{path}.training_state.pt"

    # safetensors requires contiguous tensors; not always guaranteed after
    # reshape/transpose chains.
    model_state = {k: v.contiguous() for k, v in unwrapped_model.state_dict().items()}
    safetensors_save(model_state, weights_path)

    ema_state = {k: v.contiguous() for k, v in ema.shadow.items()}
    safetensors_save(ema_state, ema_path)

    training_state = {
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": lr_scheduler.state_dict(),
        "ema_num_updates": ema.num_updates,
        "step": step,
        "config": config_to_dict(config),
    }
    torch.save(training_state, state_path)

    print(f"Saved checkpoint:\n  {weights_path}\n  {ema_path}\n  {state_path}")


# ============================================================================
# load_checkpoint
# ============================================================================
#
# INPUT:
#   model: MultimodalEncoder
#   optimizer: torch.optim.Optimizer
#   lr_scheduler: torch.optim.lr_scheduler
#   ema: EMA
#   path: str — base path matching a prior save_checkpoint call
#
# OUTPUT:
#   step: int — the training step the checkpoint was saved at
#   (model, optimizer, lr_scheduler, ema are updated in place)
#
# PURPOSE:
#   Restore a checkpoint written by save_checkpoint. Only the training
#   state file goes through torch.load/unpickling — the weights files are
#   safe to load from an untrusted source without further vetting; the
#   training-state file is not.
#
# ============================================================================

def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    ema,
    path: str,
) -> int:
    weights_path = f"{path}.safetensors"
    ema_path = f"{path}.ema.safetensors"
    state_path = f"{path}.training_state.pt"

    model.load_state_dict(safetensors_load(weights_path))
    ema.shadow = safetensors_load(ema_path)

    training_state = torch.load(state_path, map_location="cpu")
    optimizer.load_state_dict(training_state["optimizer_state_dict"])
    lr_scheduler.load_state_dict(training_state["scheduler_state_dict"])
    ema.num_updates = training_state["ema_num_updates"]

    return training_state["step"]


# ============================================================================
# cosine_with_warmup
# ============================================================================
#
# INPUT:
#   optimizer: torch.optim.Optimizer
#   warmup_steps: int
#   total_steps: int
#   min_lr_ratio: float — floor for the decayed LR, as a fraction of base LR
#
# OUTPUT:
#   torch.optim.lr_scheduler.LambdaLR
#
# PURPOSE:
#   Linear warmup (0 -> base LR) followed by cosine decay down to
#   min_lr_ratio * base_lr. Warmup avoids a large, destabilizing step
#   while the model is at random init and Adam's moment estimates haven't
#   stabilized; cosine decay converges to a better final loss than a
#   constant LR or hard step decay.
#
# ============================================================================

def cosine_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)

        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================================
# create_optimizer
# ============================================================================
#
# INPUT:
#   model: nn.Module
#   config: Config — supplies WEIGHT_DECAY, LEARNING_RATE
#   device: torch.device
#
# OUTPUT:
#   torch.optim.AdamW
#
# PURPOSE:
#   AdamW with decoupled weight decay applied only to weight matrices
#   (ndim > 1) — decaying norm/bias/1-D parameters (nominally centered at
#   1.0 for norm scales, not 0.0) has no regularization benefit and can
#   hurt training. Uses the fused CUDA kernel when available for a
#   behavior-neutral speedup.
#
# ============================================================================

def create_optimizer(model: nn.Module, config, device) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1:
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)

    param_groups = [
        {"params": decay_params, "weight_decay": config.WEIGHT_DECAY},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    use_fused = device.type == "cuda" if hasattr(device, "type") else (device == "cuda")

    return torch.optim.AdamW(
        param_groups,
        lr=config.LEARNING_RATE,
        fused=use_fused,
    )
