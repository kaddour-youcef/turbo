# utils 
from typing import Optional, Tuple, List, Union


# own
from ..._config import *

from ....kernels.llama import *

def TurboPeftModelForCausalLM_forward(
    self,
    input_ids=None,
    attn_bias=None,
    attention_mask=None,
    inputs_embeds=None,
    labels=None,
    output_attentions=None,
    output_hidden_states=None,
    return_dict=None,
    task_ids=None,
    **kwargs,
):
    return self.base_model(
        input_ids=input_ids,
        attn_bias=attn_bias,
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        labels=labels,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        **kwargs,
    )
