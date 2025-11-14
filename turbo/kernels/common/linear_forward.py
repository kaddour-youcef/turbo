import torch
from .dequantize import Turbo_dequantization
from .lora_params import get_lora_parameters, turbo_gemv
from .matmul import Turbo_matmul, matmul_lora


def turbo_linear_forward(proj, X, temp_lora = None, out = None):

    W, W_quant, lora_A, lora_B, lora_S = get_lora_parameters(proj)
    bsz, q_len, in_dim = X.shape
    if q_len != 1: return matmul_lora(X, W, W_quant, lora_A, lora_B, lora_S)

    if W_quant is None:
        out = torch.matmul(X, W.t(), out = out)
    elif bsz == 1 and q_len == 1:
        out = turbo_gemv(X, W, W_quant, out = out)
    else:
        W = Turbo_dequantization(W.t(), W_quant)
        out = torch.matmul(X, W, out = out)
    

    # Add in LoRA weights
    if lora_A is not None:
        out_dim = out.shape[2]
        dtype = X.dtype

        if not hasattr(lora_A, "_turbo_lora"):
            lora_A._turbo_lora = lora_A.to(dtype)
            lora_B._turbo_lora = lora_B.to(dtype)
        
        
        if bsz == 1:
            out = out.view(out_dim)
            temp_lora = torch.mv(lora_A._turbo_lora, X.ravel(), out = temp_lora)
            out.addmv_(lora_B._turbo_lora, temp_lora, alpha = lora_S)
        else:
            out = out.view(bsz, out_dim)
            temp_lora = torch.mm(X.view(bsz, in_dim), lora_A._turbo_lora.t(), out = temp_lora)
            out.addmm_(temp_lora, lora_B._turbo_lora.t(), alpha = lora_S)
        
        out = out.view(bsz, 1, out_dim)
    

    return out

