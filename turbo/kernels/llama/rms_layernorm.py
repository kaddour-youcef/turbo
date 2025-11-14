import triton
import triton.language as tl
import torch
from .._utils import calculate_settings


@triton.jit
def _rms_L_fwdp(
    Y, Y_stride,    # y output
    X, X_stride,    # pointer for input
    W, W_stride,    # pointer for weights
    r, r_stride,    # pointer for rstd inverse of variance 
    n_cols, eps,        # n cols and upsilone 
    BLOCK_SIZE : tl.constexpr
):
    """
        New RMS Layernorm kernel
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    Y += row * Y_stride
    X += row * X_stride
    r += row * W_stride

    x = tl.load(X + cols, mask = mask, other = 0).to(tl.float32)
    w = tl.load(W + cols, mask = mask, other = 0)#.to(tl.float32)

    row_var = tl.sum(x * x, axis = 0) / n_cols
    inv_var = 1.0 / tl.sqrt(row_var + eps)
    tl.store(r, inv_var)
    normed = x * inv_var
    normed = normed.to(w.dtype) # Exact copy from HF
    output = normed * w
    tl.store(Y + cols, output, mask = mask)



@triton.jit
def _rms_L_bwdp(
    dY, dY_stride, # gradient de y
    X,   X_stride,  # input x 
    W,   W_stride, # prt for weights
    r,   r_stride, # pointer or the rstd (inv variance)
    dW, dW_stride,  
    N, eps,
    BLOCK_SIZE : tl.constexpr,
):
    """
        New RMS Layernorm kernel for the backward pass
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    dY += row * dY_stride
    X  += row *  X_stride
    r  += row *  r_stride

    dy = tl.load(dY + cols, mask = mask, other = 0).to(tl.float32)
    x  = tl.load(X  + cols, mask = mask, other = 0).to(tl.float32)
    w  = tl.load(W  + cols, mask = mask, other = 0).to(tl.float32)

    # Get saved row variance
    rstd = tl.load(r).to(tl.float32)
    x_norm = x * rstd

    dyw = dy * w
    rowsum_dY_normed = tl.sum(dyw * x_norm, axis = 0)
    output = rstd/N * (N*dyw - x_norm * rowsum_dY_normed)
    tl.store(dY + cols, output, mask = mask)


class Turbo_RMS_Layernorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, eps):
        shape = X.shape
        dim = shape[-1]
        X = X.view(-1, dim)
        M, N = X.shape
        BLOCK_SIZE, num_warps = calculate_settings(N)

        Y = torch.empty((M, N), dtype = X.dtype, device = "cuda")
        r = torch.empty(M, dtype = torch.float32, device = "cuda")

        _rms_L_fwdp[(M,)](
            Y, Y.stride(0),
            X, X.stride(0),
            W, W.stride(0),
            r, r.stride(0),
            N, eps,
            BLOCK_SIZE = BLOCK_SIZE,
            num_warps  = num_warps,
        )
        ctx.eps = eps
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps  = num_warps
        ctx.save_for_backward(X, W, r)
        return Y.view(*shape)
    

    @staticmethod
    def backward(ctx, dY):
        shape = dY.shape
        dim = shape[-1]
        dY = dY.view(-1, dim)
        X, W, r = ctx.saved_tensors
        M, N = dY.shape
        dW = X

        _rms_L_bwdp[(M,)](
            dY, dY.stride(0),
            X,  X .stride(0),
            W,  W .stride(0),
            r,  r .stride(0),
            dW, dW.stride(0),
            N, ctx.eps,
            BLOCK_SIZE = ctx.BLOCK_SIZE,
            num_warps  = ctx.num_warps,
        )
        dX = dY.view(*shape)
        return dX, None, None
    



def Turbo_rms_layernorm(layernorm, X):
    W   = layernorm.weight
    eps = layernorm.variance_epsilon
    out = Turbo_RMS_Layernorm.apply(X, W, eps)
    return out

