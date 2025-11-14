import math
import triton
import triton.language as tl
import torch
from .._utils import calculate_settings


@triton.jit
def _gnf_kernel(x, y, cst,  n_elements, BLOCK_SIZE : tl.constexpr,):
    block_idx = tl.program_id(0)
    offsets = block_idx*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x_row = tl.load(x + offsets, mask = mask, other = 0).to(tl.float32)

    y_row = 0.5 * x_row * ( 1  + tl.tanh(cst * (x_row + 0.044715 * (x_row*x_row*x_row) )))

    # Store h
    tl.store(y + offsets, y_row, mask = mask)



def gelu_new_forward_kernel(x):
    batch, seq_len, xd = x.shape
    n_elements = x.numel()
    y = torch.empty((batch, seq_len, xd), dtype = x.dtype, device = "cuda")
    cst = math.sqrt(2.0 / math.pi)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    _gnf_kernel[grid](x, y, cst,  n_elements, BLOCK_SIZE = 1024,)
    return y


@triton.jit
def _gnb_kernel(x, dy, dx, cst, n_elements, BLOCK_SIZE: tl.constexpr):
    block_idx = tl.program_id(0)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x_row = tl.load(x + offsets, mask=mask, other=0).to(tl.float32)
    dy_row = tl.load(dy + offsets, mask=mask, other=0).to(tl.float32)

    u = cst * (x_row + 0.044715 * (x_row * x_row * x_row))
    tanh_u = tl.tanh(u)
    dgelu_dx = 0.5 * ((1 + tanh_u) + x_row * (1 - tanh_u ** 2) * cst * (1 + 0.134145 * x_row * x_row))

    dx_row = dy_row * dgelu_dx

    # Store the gradient in dx
    tl.store(dx + offsets, dx_row, mask=mask)



def gelu_new_backward_kernel(dy, x):
    batch, seq_len, xd = x.shape
    n_elements = x.numel()
    dx = torch.empty_like(x)  # Gradient tensor should be the same shape and type as the input
    cst = math.sqrt(2.0 / math.pi)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    # Launch the backward kernel
    _gnb_kernel[grid](x, dy, dx, cst, n_elements, BLOCK_SIZE=1024)
    return dx, x