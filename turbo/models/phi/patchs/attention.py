# utils 
from typing import Optional, Tuple, List, Union

#torch
import torch
from torch.nn.functional import scaled_dot_product_attention

from ....kernels.common import Turbo_matmul, turbo_linear_forward
# own
from ..._config import *

from ....kernels.llama import *

if FLASH_ATTENTION:
    from flash_attn import flash_attn_func

KV_CACHE_INCREMENT = 256 # KV Cache update size
torch_nn_functional_softmax = torch.nn.functional.softmax

from math import sqrt as math_sqrt

from ._common import *

def TurboLlamaAttention_forward_inference(
    self,
    hidden_states:  torch.Tensor,
    past_key_value: Optional[Tuple[torch.Tensor]],
    position_ids,
    do_prefill = False,
    attention_mask = None,
):
    Xn = hidden_states
    bsz, _, hd = hidden_states.size()
    K1, V1 = past_key_value
    dtype = Xn.dtype

    n_heads    = self.num_heads
    n_groups   = self.num_key_value_groups
    n_kv_heads = self.num_key_value_heads
    head_dim   = self.head_dim
    attention_size = n_heads*head_dim
    # assert(n_kv_heads * n_groups == n_heads)
    seq_len = K1.shape[-2]
    kv_seq_len = seq_len + 1

    # Prefill phase
    # if not hasattr(self, "paged_attention"):
    if do_prefill:
        self.paged_attention = torch.empty((KV_CACHE_INCREMENT+seq_len+1, 2, bsz, n_kv_heads, head_dim), dtype = dtype, device = "cuda")
        self.paged_attention_K = self.paged_attention[:,0]
        self.paged_attention_V = self.paged_attention[:,1]
        self.paged_attention_K[:seq_len] = K1.permute(2, 0, 1, 3)
        self.paged_attention_V[:seq_len] = V1.permute(2, 0, 1, 3)
        self.temp_QA = torch.empty((2, bsz, 1, attention_size), dtype = dtype, device = "cuda")
        self.temp_KV = torch.empty((2, bsz, 1, n_kv_heads*head_dim), dtype = dtype, device = "cuda")
        self.RH_Q = torch.empty((bsz, n_heads, 1, head_dim), dtype = dtype, device = "cuda")
        self.attention = torch.empty((bsz, n_heads, 1, KV_CACHE_INCREMENT+seq_len), dtype = dtype, device = "cuda")
        self.scalar = 1.0 / math_sqrt(self.head_dim)
        self.half_head_dim = head_dim // 2
    elif kv_seq_len >= self.paged_attention.shape[0]:
        self.paged_attention.resize_((self.paged_attention.shape[0]+KV_CACHE_INCREMENT, 2, bsz, n_kv_heads, head_dim))
        self.paged_attention_K = self.paged_attention[:,0]
        self.paged_attention_V = self.paged_attention[:,1]
        self.attention.resize_((bsz, n_heads, 1, self.attention.shape[-1]+KV_CACHE_INCREMENT))
    

    Qn = turbo_linear_forward(self.q_proj, Xn, out = self.temp_QA[0])
    Kn = turbo_linear_forward(self.k_proj, Xn, out = self.temp_KV[0])
    Vn = turbo_linear_forward(self.v_proj, Xn, out = self.temp_KV[1])
    Qn = Qn.view(bsz, 1, n_heads,    head_dim).transpose(1, 2)
    Kn = Kn.view(bsz, 1, n_kv_heads, head_dim).transpose(1, 2)
    Vn = Vn.view(bsz, 1, n_kv_heads, head_dim).transpose(1, 2)

    # cos, sin = self.rotary_emb(Vn, seq_len = kv_seq_len)
    # Qn, Kn = inplace_rope_embedding(Qn, Kn, cos, sin, position_ids)
    cos = self.rotary_emb.cos_cached[position_ids].unsqueeze(1)
    sin = self.rotary_emb.sin_cached[position_ids].unsqueeze(1)
    h = self.half_head_dim

    RH_Q = self.RH_Q
    RH_Q[:,:,:,:h] = Qn[:,:,:,h:]
    RH_Q[:,:,:,h:] = Qn[:,:,:,:h]
    torch.neg(RH_Q[:,:,:,:h], out = RH_Q[:,:,:,:h])
    Qn *= cos
    Qn.addcmul_(RH_Q, sin)

    RH_K = RH_Q[:,:n_kv_heads,:,:] # torch.empty((n_kv_heads, 1, head_dim), dtype = dtype, device = "cuda")
    RH_K[:,:,:,:h] = Kn[:,:,:,h:]
    RH_K[:,:,:,h:] = Kn[:,:,:,:h]
    torch.neg(RH_K[:,:,:,:h], out = RH_K[:,:,:,:h])
    Kn *= cos
    Kn.addcmul_(RH_K, sin)
    
    # New KV cache
    # Kn = torch.cat([K1, Kn], dim = 2)
    # Vn = torch.cat([V1, Vn], dim = 2)
    self.paged_attention_K[seq_len] = Kn.permute(2, 0, 1, 3)
    self.paged_attention_V[seq_len] = Vn.permute(2, 0, 1, 3)
    Kn = self.paged_attention_K[:kv_seq_len].permute(1, 2, 0, 3)
    Vn = self.paged_attention_V[:kv_seq_len].permute(1, 2, 0, 3)

    # Handle sliding windows
    sliding_window = getattr(self.config, "sliding_window", None)
    if sliding_window is not None and kv_seq_len > sliding_window:
        # From https://github.com/huggingface/transformers/blob/main/src/transformers/models/mistral/modeling_mistral.py#L193
        slicing_tokens = 1 - sliding_window
        Knn = Kn[:, :, slicing_tokens:, :]#.contiguous()
        Vnn = Vn[:, :, slicing_tokens:, :]#.contiguous()
    else:
        Knn, Vnn = Kn, Vn
    

    # Grouped query attention
    _, _, cached_len, _ = Knn.shape
    if n_groups != 1:
        Knn = Knn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, cached_len, head_dim)
        Vnn = Vnn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, cached_len, head_dim)
        Knn = Knn.reshape(bsz, n_heads, cached_len, head_dim)
        Vnn = Vnn.reshape(bsz, n_heads, cached_len, head_dim)
    
    # else:
    #     Knn, Vnn = Knn, Vnn
    # 

    # Attention
    if bsz == 1:
        A = Turbo_matmul(Qn, Knn.transpose(2, 3), kernel='torch', out = self.attention[:,:,:,:cached_len])
        A *= self.scalar
        # if attention_mask is not None: A += attention_mask # Must add attention_mask for batched
        A[:] = torch_nn_functional_softmax(A, dim = -1, dtype = torch.float32)#.to(A.dtype)   # TODO: Change to triton softmax
        A = Turbo_matmul(A, Vnn, kernel='torch', out = Qn)
    else:
        A = scaled_dot_product_attention(Qn, Knn, Vnn, attn_mask = attention_mask, is_causal = False)
    
    A = A.transpose(1, 2)
    A = A.reshape(bsz, 1, attention_size)
    A = turbo_linear_forward(self.o_proj, A, out = self.temp_QA[1][:,:,:self.hidden_size])
    return A, (Kn, Vn)





def TurboLlamaAttention_forward(
    self,
    hidden_states:        torch.Tensor,
    attn_bias:          Optional[xformers.attn_bias.BlockDiagonalCausalMask] = None,
    attention_mask:       Optional[torch.Tensor] = None,
    position_ids:         Optional[torch.LongTensor] = None,
    past_key_value:       Optional[Tuple[torch.Tensor]] = None,
    output_attentions:    bool = False,
    use_cache:            bool = False,
    padding_mask:         Optional[torch.LongTensor] = None,
    *args, **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    
    # recode the multihead attention layer with the new kernels
    

    # batch size, sequence length , token size 
    bsz, q_len, _ = hidden_states.size()


    # Clear inference
    if hasattr(self, "paged_attention"):
        del self.paged_attention_K
        del self.paged_attention_V
        del self.paged_attention
        del self.temp_QA
        del self.temp_KV
        del self.RH_Q
        del self.attention
    

    n_heads    = self.num_heads
    n_groups   = self.num_key_value_groups
    n_kv_heads = self.num_key_value_heads
    head_dim   = self.head_dim

    assert(n_kv_heads * n_groups == n_heads)


    # transform the hidden state into the Q,K,V matrices 
    Q, K, V = self.apply_qkv(self, hidden_states)
    
    Q = Q.view(bsz, q_len, n_heads,    head_dim).transpose(1, 2)
    K = K.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
    V = V.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)

    kv_seq_len = K.shape[-2]

    # --------------------------------------------
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]
    # --------------------------------------------


    # rope embeding only if position_ids !!
    # --------------------------------------------
    if position_ids is None:
        cos = self.rotary_emb.cos_cached
        sin = self.rotary_emb.sin_cached
        # Partial rotary embedding
        Q_r, Q_p = (
            Q[..., : self.rotary_emb.dim],
            K[..., self.rotary_emb.dim :],
        )
        K_r, Q_p = (
            Q[..., : self.rotary_emb.dim],
            K[..., self.rotary_emb.dim :],
        )
        Q_r, K_r = turbo_rope_embedding(Q_r, K_r, cos, sin)
    else:
        cos, sin = self.rotary_emb(V, seq_len = kv_seq_len)
        
        # Partial rotary embedding
        Q_r, Q_p = (
            Q[..., : self.rotary_emb.dim],
            K[..., self.rotary_emb.dim :],
        )
        K_r, K_p = (
            Q[..., : self.rotary_emb.dim],
            K[..., self.rotary_emb.dim :],
        )
        Q_r, K_r = inplace_rope_embedding(Q_r, K_r, cos, sin, position_ids)
    
    # --------------------------------------------

    # [batch_size, seq_length, num_heads, head_dim]
    Q = torch.cat((Q_r, Q_p), dim=-1)
    K = torch.cat((K_r, K_p), dim=-1)


    del Q_r, K_r, Q_p, K_p

    # +++++++++++++++++++++++++++++++++++++++++++++
    if past_key_value is not None:
        K = torch.cat([past_key_value[0], K], dim = 2)
        V = torch.cat([past_key_value[1], V], dim = 2)

    past_key_value = (K, V) if use_cache else None
    # +++++++++++++++++++++++++++++++++++++++++++++




    #//////////////////////////////////////////////////////
    # Attention module to use 
    if (not FLASH_ATTENTION and attention_mask is None):
        A = _no_flash(Q, K, V, n_groups, n_heads, bsz, kv_seq_len, n_kv_heads, head_dim, hidden_states, q_len, attn_bias)
    elif FLASH_ATTENTION and attention_mask is None:
        A = _compute_with_flash_attention(Q, K, V)
    else:
        A= _grouped_query(Q, K, V, n_groups, n_heads, attention_mask, bsz, n_kv_heads, kv_seq_len, head_dim )
    #//////////////////////////////////////////////////////
    
    #------------------------------------------------------
    attn_output = A.reshape(bsz, q_len, n_heads*head_dim)
    attn_output = self.apply_o(self, attn_output)
    attn_weights = None
    #------------------------------------------------------
    return attn_output, attn_weights, past_key_value

# TODO: See for .to(torch.float32) 

def _no_flash(Q, K, V, n_groups, n_heads, bsz, kv_seq_len, n_kv_heads, head_dim, hidden_states, q_len, attn_bias ):
    # Xformers memory efficient attention
    # Also has Flash Attention v2 dispatching
    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)
    # Group query attention
    if n_groups != 1:
        K = K  .view(bsz, kv_seq_len, n_kv_heads,1, head_dim)
        V = V  .view(bsz, kv_seq_len, n_kv_heads,1, head_dim)
        K = K.expand(bsz, kv_seq_len, n_kv_heads, n_groups, head_dim)
        V = V.expand(bsz, kv_seq_len, n_kv_heads, n_groups, head_dim)
        
        if hidden_states.requires_grad:
            K = K.reshape(bsz, kv_seq_len, n_heads, head_dim)
            V = V.reshape(bsz, kv_seq_len, n_heads, head_dim)
        else:
            Q = Q.view(bsz, q_len, n_kv_heads, n_groups, head_dim)

    A = xformers_attention(Q, K, V, attn_bias = attn_bias)
    A = A.view(bsz, q_len, n_heads, head_dim)
    
    return A

def _compute_with_flash_attention(Q, K, V):
    # calculate attention with flash attention v2 function
    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)
    A = flash_attn_func(Q, K, V, causal = True)
    return A

def _grouped_query(Q, K, V, n_groups, n_heads, attention_mask, bsz, n_kv_heads, kv_seq_len, head_dim ):
    # Grouped query attention
    if n_groups != 1:
        K = K[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_seq_len, head_dim)
        V = V[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_seq_len, head_dim)
        K = K.reshape(bsz, n_heads, kv_seq_len, head_dim)
        V = V.reshape(bsz, n_heads, kv_seq_len, head_dim)
    
    Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()
    A = scaled_dot_product_attention(Q.to(torch.float32) , K.to(torch.float32) , V, attn_mask = attention_mask, is_causal = False)
    A = A.transpose(1, 2)

