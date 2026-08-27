"""nabla -- a reverse-mode autodiff engine and neural network library in NumPy.

    >>> import nabla
    >>> x = nabla.Tensor([[1.0, 2.0]], requires_grad=True)
    >>> y = (x * x).sum()
    >>> y.backward()
    >>> x.grad
    array([[2., 4.]])
"""

from . import data, functional, nn, optim, utils
from .tensor import DEFAULT_DTYPE, Tensor, is_grad_enabled, no_grad, tensor
from .utils import gradcheck, set_seed

__version__ = "1.0.0"
__author__ = "Roohan Tariq"
__all__ = [
    "Tensor", "tensor", "no_grad", "is_grad_enabled", "DEFAULT_DTYPE",
    "nn", "optim", "functional", "data", "utils",
    "gradcheck", "set_seed", "__version__", "__author__",
]
