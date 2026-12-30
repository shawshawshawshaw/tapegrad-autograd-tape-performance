"""tapegrad: reverse-mode automatic differentiation on a metered array device.

``docs/CONTRACT.md`` describes what the framework computes and what that may cost.
"""

from tapegrad.tensor import Tensor  # noqa: I001  (first: it loads the ops and the engine)
from tapegrad.checkpoint import checkpoint
from tapegrad.engine import grad
from tapegrad.graph import GradError, HookHandle, enable_grad, is_recording, no_grad
from tapegrad.nn import Embedding, Linear, Module, RNNCell, Sequential, cross_entropy, mse_loss
from tapegrad.ops import concat
from tapegrad.optim import SGD, Adam, clip_grad_norm_

__all__ = [
    "SGD",
    "Adam",
    "Embedding",
    "GradError",
    "HookHandle",
    "Linear",
    "Module",
    "RNNCell",
    "Sequential",
    "Tensor",
    "checkpoint",
    "clip_grad_norm_",
    "concat",
    "cross_entropy",
    "enable_grad",
    "grad",
    "is_recording",
    "mse_loss",
    "no_grad",
]
