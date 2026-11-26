"""ResNet18 continuous regression model for content-adaptive watermarking alpha prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

logger = logging.getLogger(__name__)

RESNET18_CACHE_FILENAME = "resnet18-f37072fd.pth"


def resolve_local_resnet18_weights_path() -> Optional[Path]:
    """Return path to locally cached ImageNet-1K ResNet18 weights if present."""
    hub_dir = Path(torch.hub.get_dir())
    candidate = hub_dir / "checkpoints" / RESNET18_CACHE_FILENAME
    if candidate.exists():
        return candidate
    return None


def load_explicit_resnet18_pretrained_weights(
    allow_download: bool = False,
) -> Tuple[Dict[str, torch.Tensor], str]:
    """Explicitly load ImageNet-1K ResNet18 weights without silent downloads.

    Documents explicitly that the initial weights were trained on natural images
    (ImageNet-1K) prior to fine-tuning on medical fundus images.
    """
    local_path = resolve_local_resnet18_weights_path()
    if local_path is not None:
        state_dict = torch.load(local_path, map_location="cpu", weights_only=True)
        msg = (
            f"ImageNet-1K pretrained ResNet18 weights (trained on natural images) "
            f"loaded explicitly from local cache: {local_path}"
        )
        logger.info(msg)
        return state_dict, msg

    if not allow_download:
        expected = Path(torch.hub.get_dir()) / "checkpoints" / RESNET18_CACHE_FILENAME
        raise FileNotFoundError(
            f"Pretrained ResNet18 weights not found at {expected}. "
            "Silent downloading is disabled (allow_download=False). "
            "Provide cached weights or pass allow_download=True explicitly."
        )

    weights = ResNet18_Weights.IMAGENET1K_V1
    state_dict = weights.get_state_dict(progress=True, check_hash=True)
    msg = (
        "ImageNet-1K pretrained ResNet18 weights (trained on natural images) "
        "explicitly downloaded via allow_download=True."
    )
    logger.info(msg)
    return state_dict, msg


class ResNet18AlphaRegressor(nn.Module):
    """Pretrained ResNet18 adapted for bounded continuous scalar alpha regression."""

    def __init__(
        self,
        in_channels: int = 3,
        alpha_min: float = 0.03,
        alpha_max: float = 0.10,
        hidden_dim: int = 128,
        dropout: float = 0.40,
        pretrained: bool = True,
        allow_download: bool = False,
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError(f"Supported in_channels are 1 or 3, got {in_channels}")
        if alpha_min <= 0.0 or alpha_max <= alpha_min:
            raise ValueError(f"Invalid alpha bounds: [{alpha_min}, {alpha_max}]")

        self.in_channels = int(in_channels)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.pretrained = bool(pretrained)
        self.pretrained_source = (
            "ImageNet-1K (natural images)" if pretrained else "random_init"
        )
        self.initialization_note = "Random initialization (no pretrained weights)"

        # Build backbone with weights=None so we control weight loading explicitly
        backbone = resnet18(weights=None)
        if pretrained:
            state_dict, init_msg = load_explicit_resnet18_pretrained_weights(
                allow_download=allow_download
            )
            backbone.load_state_dict(state_dict)
            self.initialization_note = init_msg

        # Adapt first conv layer if dataset channel count differs from 3-channel RGB
        if self.in_channels == 1:
            orig_conv1 = backbone.conv1
            new_conv1 = nn.Conv2d(
                1,
                orig_conv1.out_channels,
                kernel_size=orig_conv1.kernel_size,
                stride=orig_conv1.stride,
                padding=orig_conv1.padding,
                bias=orig_conv1.bias is not None,
            )
            with torch.no_grad():
                new_conv1.weight.copy_(orig_conv1.weight.mean(dim=1, keepdim=True))
            backbone.conv1 = new_conv1

        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        # Replace classification head with continuous scalar regression head
        self.regression_head = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(feature_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout * 0.5),
            nn.Linear(self.hidden_dim, 1),
        )

    def freeze_backbone(self) -> None:
        """Freeze convolutional backbone weights for warmup head training."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.regression_head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self, unfreeze_all: bool = True) -> None:
        """Unfreeze backbone layers for end-to-end medical image fine-tuning."""
        for name, param in self.backbone.named_parameters():
            if unfreeze_all or name.startswith("layer4"):
                param.requires_grad = True
            else:
                param.requires_grad = False
        for param in self.regression_head.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict bounded scalar alpha in (alpha_min, alpha_max) for each image."""
        features = self.backbone(x)
        raw_logit = self.regression_head(features).squeeze(-1)
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(
            raw_logit
        )
        return alpha

    def get_config(self) -> Dict[str, Any]:
        """Return serializable architecture and initialization metadata."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "architecture": "ResNet18AlphaRegressor",
            "in_channels": self.in_channels,
            "alpha_min": self.alpha_min,
            "alpha_max": self.alpha_max,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "pretrained": self.pretrained,
            "pretrained_source": self.pretrained_source,
            "initialization_note": self.initialization_note,
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
        }


def save_resnet18_checkpoint(
    model: ResNet18AlphaRegressor,
    checkpoint_path: Path | str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save ResNet18 model weights and full configuration metadata."""
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.get_config(),
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_resnet18_checkpoint(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
) -> Tuple[ResNet18AlphaRegressor, Dict[str, Any]]:
    """Load a trained ResNet18AlphaRegressor checkpoint without downloading weights."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"ResNet18 checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload["model_config"]
    model = ResNet18AlphaRegressor(
        in_channels=int(cfg["in_channels"]),
        alpha_min=float(cfg["alpha_min"]),
        alpha_max=float(cfg["alpha_max"]),
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
        pretrained=False,  # State dict comes directly from saved fine-tuned checkpoint
        allow_download=False,
    )
    model.pretrained = bool(cfg.get("pretrained", True))
    model.pretrained_source = str(
        cfg.get("pretrained_source", "ImageNet-1K (natural images)")
    )
    model.initialization_note = str(cfg.get("initialization_note", ""))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
