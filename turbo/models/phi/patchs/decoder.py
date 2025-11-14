# utils 
from typing import Optional, Tuple, List, Union

#torch
import torch

# own
from ..._config import *

from ....kernels.llama import *
from ....kernels.phi import *
from ._common import Turbo_phi_layernorm_inference, Turbo_phi_mlp_inference


def TurboPhiDecoderLayer_forward(
    self,
    hidden_states:        torch.Tensor,
    attn_bias:          Optional[xformers.attn_bias.BlockDiagonalCausalMask] = None,
    attention_mask:       Optional[torch.Tensor] = None,
    position_ids:         Optional[torch.LongTensor] = None,
    past_key_value:       Optional[Tuple[torch.Tensor]] = None,
    output_attentions:    Optional[bool] = False,
    use_cache:            Optional[bool] = False,
    padding_mask:         Optional[torch.LongTensor] = None,
    *args, **kwargs,
) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
    """
    Args:
        hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
        attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
            `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under
            returned tensors for more detail.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
            (see `past_key_values`).
        past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
    """

    # TODO : FINISH THE DROPOUT
    
    if use_cache: 
        residual = hidden_states
        hidden_states = Turbo_phi_layernorm_inference(self.input_layernorm, hidden_states) # Inference Mode # classical layer normalisation


        attn_outputs, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        
        attn_outputs = self.resid_dropout(attn_outputs)     # inference mode
        
        hidden_states = Turbo_phi_mlp_inference(hidden_states)          #inference mode
        
        feed_forward_hidden_states = self.resid_dropout(hidden_states)  #inference mode

        hidden_states = attn_outputs + feed_forward_hidden_states + residual

    else:

        residual = hidden_states
        hidden_states = Turbo_phi_layernorm(self.input_layernorm, hidden_states) # classical layer normalisation


        attn_outputs, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        
        attn_outputs = self.resid_dropout(attn_outputs)
        
        hidden_states = self.mlp(hidden_states)
        
        feed_forward_hidden_states = self.resid_dropout(hidden_states)

        hidden_states = attn_outputs + feed_forward_hidden_states + residual
    

    outputs = (hidden_states,)

    if output_attentions:
        outputs += (self_attn_weights,)

    if use_cache:
        outputs += (present_key_value,)

    return outputs