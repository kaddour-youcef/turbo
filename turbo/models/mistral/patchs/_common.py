import torch
from ....kernels.common import turbo_linear_forward
torch_silu = torch.nn.functional.silu

def Turbo_rms_layernorm_inference(self, X):
    old_dtype = X.dtype
    XX = X.to(torch.float32)
    variance = XX.square().mean(-1, keepdim = True)
    variance += self.variance_epsilon
    XX *= variance.rsqrt_()
    X = XX.to(old_dtype) # Must preserve due to residual
    X *= self.weight
    return X


def Turbo_mlp_inference(self, X):

    bsz, _, hd = X.shape
    gate = turbo_linear_forward(self.gate_proj, X)
    up   = turbo_linear_forward(self.  up_proj, X)
    gate = torch_silu(gate, inplace = True)
    gate *= up
    down = turbo_linear_forward(self.down_proj, gate, out = up[:,:,:hd])
    return down
