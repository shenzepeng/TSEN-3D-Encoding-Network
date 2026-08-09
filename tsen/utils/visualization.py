"""Grad-CAM visualization utilities."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    """Minimal Grad-CAM for TSEN.

    Example::

        cam = GradCAM(model, model.backbone.stages[-1][-1].conv2[0])
        heatmaps = cam(view_a, view_b)  # (B, H', W') in [0, 1]
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(
        self,
        view_a: torch.Tensor,
        view_b: Optional[torch.Tensor] = None,
        class_idx: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(view_a, view_b)
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
        return cam[:, 0].cpu().numpy()


def overlay_cam(image: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Overlay a CAM heatmap on an RGB image.

    Args:
        image: ``(H, W, 3)`` uint8 RGB array.
        cam: ``(H', W')`` float array in ``[0, 1]`` (resized to ``image``).
        alpha: blending weight of the heatmap.

    Returns:
        ``(H, W, 3)`` uint8 RGB array.
    """
    heat = cv2.resize(cam, (image.shape[1], image.shape[0]))
    heat = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (alpha * heat.astype(np.float32) + (1.0 - alpha) * image.astype(np.float32)).astype(np.uint8)
