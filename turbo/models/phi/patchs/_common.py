import torch
from ....kernels.common import turbo_linear_forward
import math

def new_gelu(input: torch.Tensor) -> torch.Tensor:
    return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))

# TODO Verify the function 
def Turbo_phi_layernorm_inference(self, X):
    old_dtype = X.dtype
    X_float = X.to(torch.float32)
    
    # Compute mean and variance over the feature dimensions
    mean = X_float.mean(-1, keepdim=True)
    variance = X_float.var(-1, keepdim=True, unbiased=False)
    variance += self.variance_epsilon

    # Normalize
    X_normalized = (X_float - mean) * variance.rsqrt()
    
    # Convert back to the original data type and apply scaling with weights
    X_normalized = X_normalized.to(old_dtype)
    X_normalized *= self.weight
    
    return X_normalized



def Turbo_phi_mlp_inference(self, X):

    bsz, _, hd = X.shape
    fc1 = turbo_linear_forward(self.fc1, X)
    activation_fn = new_gelu(fc1)
    fc2 = turbo_linear_forward(self.fc2, activation_fn, out = fc1[:,:,:hd])
    return fc2
