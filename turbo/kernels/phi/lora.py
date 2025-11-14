import torch

from .gelu_new import gelu_new_forward_kernel, gelu_new_backward_kernel


from ..common import Turbo_dequantization, get_lora_parameters, Turbo_matmul, matmul_lora


## Done 
class LoRA_PHI_MLP(torch.autograd.Function):
    """
    """
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, X : torch.Tensor,
                fc1_W, fc1_W_quant, fc1_A, fc1_B, fc1_S,
                fc2_W, fc2_W_quant, fc2_A, fc2_B, fc2_S,
                _forward_function, _backward_function,):

        f1 = matmul_lora(X, fc1_W, fc1_W_quant, fc1_A, fc1_B, fc1_S)

        act = _forward_function(f1)

        f2 = matmul_lora(act, fc2_W, fc2_W_quant, fc2_A, fc2_B, fc2_S)

        ctx.custom_saved_tensors = (
            fc1_W, fc1_W_quant, fc1_S,
            fc2_W, fc2_W_quant, fc2_S,
            _backward_function,

        )
        ctx.save_for_backward(fc1_A, fc1_B, fc2_A, fc2_B,
                              X, f1)
        return f2


    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dY : torch.Tensor):
        # get saved


        fc1_W, fc1_W_quant, fc1_S, fc2_W, fc2_W_quant, fc2_S,_backward_function, = ctx.custom_saved_tensors
        
        fc1_A, fc1_B, fc2_A, fc2_B, X, f1 = ctx.saved_tensors

        fc1_A, fc1_B, fc2_A, fc2_B = fc1_A.t(), fc1_B.t(), fc2_A.t(), fc2_B.t()


        batch, seq_len, hd = X.shape
        dY = dY.view(-1, dY.shape[-1])
        X  = X .view(-1, X .shape[-1])

        f1 = f1.view(-1, f1 .shape[-1])

        dtype = X.dtype

        DF2 = matmul_lora(dY, fc2_W.t(), fc2_W_quant, fc2_B, fc2_A, fc2_S)

        
        DW, f1 = _backward_function(DF2, f1)

        act, df = DW, f1


        # Down projection LoRA weights
        d_fc2_A = act.t() @ (dY @ fc2_B.t())
        d_fc2_B = (fc2_A.t() @ act.t()) @ dY
        d_fc2_A *= fc2_S
        d_fc2_B *= fc2_S

        # Up projection LoRA weights
        d_fc1_A   = X.t() @ (df @ fc1_B.t())
        d_fc1_B   = (fc1_A.t() @ X.t()) @ df
        d_fc1_A  *= fc1_S
        d_fc1_B  *= fc1_S


        fc1_W = Turbo_dequantization(fc1_W.t(), fc1_W_quant)
        dX = torch.matmul(df, fc1_W.t(), out = X)
        del fc1_W
        dX += df @ fc1_B.to(dtype).t() @ (fc1_S * fc1_A.to(dtype).t())

        return dX.view(batch, seq_len, hd), \
            None, None,   d_fc1_A.t(),   d_fc1_B.t(), None, \
            None, None, d_fc2_A.t(), d_fc2_B.t(), None, \
            None, None, # _backward and _forward
    


def apply_lora_phi_mlp(self, X):
    fc1_W, fc1_W_quant, fc1_A, fc1_B, fc1_S = get_lora_parameters(self.fc1)
    fc2_W,     fc2_W_quant,   fc2_A,   fc2_B,   fc2_S = get_lora_parameters(self.fc2)
    
    out = LoRA_PHI_MLP.apply(X,
                            fc1_W, fc1_W_quant, fc1_A, fc1_B, fc1_S,
                            fc2_W,     fc2_W_quant,   fc2_A,   fc2_B,   fc2_S,
                            gelu_new_forward_kernel, gelu_new_backward_kernel,) # activation function 
    return out




class LoRA_QKV(torch.autograd.Function):
    """
    ### LoRA weights
    Wq = Wq + Aq @ Bq
    Wk = Wk + Ak @ Bk
    Wv = Wv + Av @ Bv
    Q = X @ Wq = X @ Wq + X @ Aq @ Bq
    K = X @ Wk = X @ Wk + X @ Ak @ Bk
    V = X @ Wv = X @ Wv + X @ Av @ Bv

    ### Backpropagation chain rule
    See our blogpost for more details.

    dC/dWq = X.T @ D(Wq)
    dC/dWk = X.T @ D(Wk)
    dC/dWv = X.T @ D(Wv)
    We then sum them all find dC/dX

    ### Q projection LoRA weights
    dC/dAq =       X.T @ D(Wq) @ B.T
    dC/dBq = A.T @ X.T @ D(Wq)

    ### K projection LoRA weights
    dC/dAk =       X.T @ D(Wk) @ B.T
    dC/dBk = A.T @ X.T @ D(Wk)

    ### V projection LoRA weights
    dC/dAv =       X.T @ D(Wv) @ B.T
    dC/dBv = A.T @ X.T @ D(Wv)
    """
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, X : torch.Tensor,
                QW, QW_quant, QA, QB, QS,
                KW, KW_quant, KA, KB, KS,
                VW, VW_quant, VA, VB, VS,):
        dtype = X.dtype

        Q = matmul_lora(X, QW, QW_quant, QA, QB, QS)
        K = matmul_lora(X, KW, KW_quant, KA, KB, KS)
        V = matmul_lora(X, VW, VW_quant, VA, VB, VS)

        ctx.custom_saved_tensors = (
            QW, QW_quant, QS,
            KW, KW_quant, KS,
            VW, VW_quant, VS,
        )
        ctx.save_for_backward(X, QA, QB, KA, KB, VA, VB,)
        return Q, K, V
    

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dQ, dK, dV):


        QW, QW_quant, QS, KW, KW_quant, KS, VW, VW_quant, VS = \
            ctx.custom_saved_tensors
        
        X, QA, QB, KA, KB, VA, VB, = ctx.saved_tensors

        QA, QB, KA, KB, VA, VB = \
            QA.t(), QB.t(), KA.t(), KB.t(), VA.t(), VB.t()

        batch, seq_len, hd = X.shape
        dQ = dQ.view(-1, dQ.shape[-1])
        dK = dK.reshape(-1, dK.shape[-1]) # view doesn't work on K.T
        dV = dV.view(-1, dV.shape[-1])
        X  = X .view(-1, X .shape[-1])
        dtype = X.dtype

        ### Weight projection LoRA weights
        # See our blogpost for more details.

        # Q Projection
        d_QA = X.t() @ (dQ @ QB.t())
        d_QB = (QA.t() @ X.t()) @ dQ
        d_QA *= QS
        d_QB *= QS

        # K Projection
        d_KA = X.t() @ (dK @ KB.t())
        d_KB = (KA.t() @ X.t()) @ dK
        d_KA *= KS
        d_KB *= KS

        # V Projection
        d_VA = X.t() @ (dV @ VB.t())
        d_VB = (VA.t() @ X.t()) @ dV
        d_VA *= VS
        d_VB *= VS

        # Combine derivatives to find dX
        # dQ
        QW = Turbo_dequantization(QW.t(), QW_quant)
        dX = Turbo_matmul(dQ, QW.t(), kernel='torch', out = X)
        del QW
        dX += (dQ @ QB.to(dtype).t() @ (QS * QA.to(dtype).t()))

        # dK
        KW = Turbo_dequantization(KW.t(), KW_quant)
        dX += dK @ KW.t()
        del KW
        dX += dK @ KB.to(dtype).t() @ (KS * KA.to(dtype).t())

        # dV
        VW = Turbo_dequantization(VW.t(), VW_quant)
        dX += dV @ VW.t()
        del VW
        dX += dV @ VB.to(dtype).t() @ (VS * VA.to(dtype).t())

        # QW, QW_quant, QA, QB, QS,
        # KW, KW_quant, KA, KB, KS,
        # VW, VW_quant, VA, VB, VS,
        return dX.view(batch, seq_len, hd), \
            None, None, d_QA.t(), d_QB.t(), None, \
            None, None, d_KA.t(), d_KB.t(), None, \
            None, None, d_VA.t(), d_VB.t(), None
    



def apply_lora_phi_qkv(self, X):
    QW, QW_quant, QA, QB, QS = get_lora_parameters(self.q_proj)
    KW, KW_quant, KA, KB, KS = get_lora_parameters(self.k_proj)
    VW, VW_quant, VA, VB, VS = get_lora_parameters(self.v_proj)
    Q, K, V = LoRA_QKV.apply(X,
        QW, QW_quant, QA, QB, QS,
        KW, KW_quant, KA, KB, KS,
        VW, VW_quant, VA, VB, VS,
    )
    return Q, K, V



class LoRA_W(torch.autograd.Function):
    """
    ### LoRA weights
    Wq = Wq + Aq @ Bq
    Wk = Wk + Ak @ Bk
    Wv = Wv + Av @ Bv
    Q = X @ Wq = X @ Wq + X @ Aq @ Bq
    K = X @ Wk = X @ Wk + X @ Ak @ Bk
    V = X @ Wv = X @ Wv + X @ Av @ Bv

    ### Backpropagation chain rule
    dC/dWq = X.T @ D(Wq)
    dC/dWk = X.T @ D(Wk)
    dC/dWv = X.T @ D(Wv)

    ### Q projection LoRA weights
    dC/dAq =       X.T @ D(Wq) @ B.T
    dC/dBq = A.T @ X.T @ D(Wq)

    ### K projection LoRA weights
    dC/dAk =       X.T @ D(Wk) @ B.T
    dC/dBk = A.T @ X.T @ D(Wk)

    ### V projection LoRA weights
    dC/dAv =       X.T @ D(Wv) @ B.T
    dC/dBv = A.T @ X.T @ D(Wv)
    """
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, X : torch.Tensor,
                W, W_quant, A, B, S):
        dtype = X.dtype
        XW = matmul_lora(X, W, W_quant, A, B, S)
        ctx.custom_saved_tensors = (W, W_quant, S,)
        ctx.save_for_backward(A, B, X)
        return XW
    

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dY : torch.Tensor):
        W, W_quant, S = ctx.custom_saved_tensors
        A, B, X = ctx.saved_tensors

        A, B = A.t(), B.t()

        batch, seq_len, hd = X.shape
        dY = dY.reshape(-1, dY.shape[-1]) # Must be reshape
        X  = X .reshape(-1, X .shape[-1]) # Must be reshape
        dtype = X.dtype

        ### Weight projection LoRA weights
        # Weight projection
        d_A = X.t() @ (dY @ B.t())
        d_B = (A.t() @ X.t()) @ dY
        d_A *= S
        d_B *= S

        # Get derivative for dX
        W = Turbo_dequantization(W.t(), W_quant)
        dX = dY @ W.t()
        del W
        dX += dY @ B.to(dtype).t() @ (S * A.to(dtype).t())

        # W, W_quant, A, B, S
        return dX.view(batch, seq_len, hd), \
            None, None, d_A.t(), d_B.t(), None
    



def apply_lora_phi_o(self, X):
    OW, OW_quant, OA, OB, OS = get_lora_parameters(self.o_proj)
    O = LoRA_W.apply(X, OW, OW_quant, OA, OB, OS)
    return O

