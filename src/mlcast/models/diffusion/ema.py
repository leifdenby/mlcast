"""Exponential moving average helpers for diffusion weights."""

from typing import Any

import torch
import torch.nn as nn


class ExponentialMovingAverage:
    """Track an exponential moving average of trainable module parameters.

    Parameters
    ----------
    module : nn.Module
        Module whose parameters should be tracked.
    decay : float, optional
        EMA decay factor. Default is ``0.999``.
    """

    def __init__(self, module: nn.Module, decay: float = 0.999) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay ({decay}) must be in [0, 1).")
        self.module = module
        self.decay = decay
        self.shadow_params = [
            parameter.detach().clone() for parameter in module.parameters() if parameter.requires_grad
        ]
        self.backup_params: list[torch.Tensor] | None = None

    def update(self) -> None:
        """Update EMA shadow parameters from the current module parameters."""
        trainable_params = [parameter for parameter in self.module.parameters() if parameter.requires_grad]
        for i, (shadow_param, parameter) in enumerate(zip(self.shadow_params, trainable_params, strict=True)):
            if shadow_param.device != parameter.device:
                self.shadow_params[i] = shadow_param.to(parameter.device)
                shadow_param = self.shadow_params[i]
            shadow_param.mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)

    def _align_device(self) -> None:
        """Move shadow parameters to the current device of the module's parameters."""
        for i, shadow_param in enumerate(self.shadow_params):
            ref_param = next(self.module.parameters())
            if shadow_param.device != ref_param.device:
                self.shadow_params[i] = shadow_param.to(ref_param.device)

    def apply(self) -> None:
        """Swap EMA parameters into the tracked module."""
        self._align_device()
        trainable_params = [parameter for parameter in self.module.parameters() if parameter.requires_grad]
        self.backup_params = [parameter.detach().clone() for parameter in trainable_params]
        for parameter, shadow_param in zip(trainable_params, self.shadow_params, strict=True):
            parameter.data.copy_(shadow_param.data)

    def restore(self) -> None:
        """Restore module parameters saved before :meth:`apply`."""
        if self.backup_params is None:
            raise RuntimeError("EMA restore() called before apply().")
        trainable_params = [parameter for parameter in self.module.parameters() if parameter.requires_grad]
        for parameter, backup_param in zip(trainable_params, self.backup_params, strict=True):
            if backup_param.device != parameter.device:
                backup_param = backup_param.to(parameter.device)
            parameter.data.copy_(backup_param.data)
        self.backup_params = None

    def state_dict(self) -> dict[str, Any]:
        """Return the EMA state to store in a checkpoint.

        The shadow parameters are not part of the tracked module's own
        ``state_dict``, so they have to be saved separately (see
        ``LatentSpaceForecastingTaskModule.on_save_checkpoint``).

        Returns
        -------
        dict of str to Any
            ``decay`` and the ``shadow_params`` (moved to CPU), in the order of
            the module's trainable parameters.
        """
        return {
            "decay": self.decay,
            "shadow_params": [shadow_param.detach().cpu() for shadow_param in self.shadow_params],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the EMA state from a checkpoint.

        Parameters
        ----------
        state_dict : dict of str to Any
            State as returned by :meth:`state_dict`.

        Raises
        ------
        ValueError
            If the stored shadow parameters do not match the shapes of the
            module's trainable parameters.
        """
        trainable_params = [parameter for parameter in self.module.parameters() if parameter.requires_grad]
        shadow_params = state_dict["shadow_params"]
        stored_shapes = [tuple(shadow_param.shape) for shadow_param in shadow_params]
        module_shapes = [tuple(parameter.shape) for parameter in trainable_params]
        if stored_shapes != module_shapes:
            raise ValueError(
                "EMA state does not match the tracked module: the checkpoint has "
                f"{len(stored_shapes)} shadow parameters, the module {len(module_shapes)} trainable parameters, "
                "or their shapes differ."
            )
        self.decay = state_dict["decay"]
        self.shadow_params = [
            shadow_param.detach().clone().to(device=parameter.device, dtype=parameter.dtype)
            for shadow_param, parameter in zip(shadow_params, trainable_params, strict=True)
        ]
