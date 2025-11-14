
# torch
import inspect
import re
import torch


#transformers 
from transformers.models.mistral.modeling_mistral import (
    logger,
    MistralAttention,
    MistralDecoderLayer,
    MistralModel,
    MistralForCausalLM,
)
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoConfig


# For Pytorch 2.1.1
try:
    from transformers.models.mistral.modeling_mistral import (
        MistralSdpaAttention,
        MistralFlashAttention2,
    )
except:
    MistralSdpaAttention   = MistralAttention
    MistralFlashAttention2 = MistralAttention



# PEFT
from peft import PeftModelForCausalLM

# own
from ..model_saver import *
from .._config import *
from ..base.model import TurboBaseModel
from .patchs import *
from ...kernels.llama import *
from .._tokenizer import *

def original_apply_qkv(self, X):
    Q = self.q_proj(X)
    K = self.k_proj(X)
    V = self.v_proj(X)
    return Q, K, V



def original_apply_o(self, X):
    O = self.o_proj(X)
    return O



class TurboMistralModel(TurboBaseModel):
    @staticmethod
    def pre_patch_model(patch_dict):
        for cls, method in patch_dict.items():
            cls.forward = method
        import transformers.models.mistral.modeling_mistral
        transformers.models.mistral.modeling_mistral.MistralRotaryEmbedding = TurboMistralRotaryEmbedding
        return
    
    
    @staticmethod
    def from_pretrained(
        model_name     = "corneille97/mistral-2-7b-4bits-turbo",
        max_seq_length = 4096,
        dtype          = None,
        load_in_4bit   = True,
        token          = None,
        device_map     = "sequential",
        rope_scaling   = None,
        fix_tokenizer  = True,
        model_patcher  = None,
        tokenizer_name = None,
        trust_remote_code = False,
        **kwargs,
    ): 
        if model_patcher is None: model_patcher = TurboMistralModel

        # Mistral does NOT support RoPE Scaling!
        if rope_scaling is not None:
            logger.warning_once("Turbo: Mistral models do not support RoPE scaling.")
        
        

        # logging ******************************************************************************************************************************
        get_stats('Mistral')
        # **************************************************************************************************************************************
                
        patch_dict = {
            MistralAttention      .forward : TurboMistralAttention_forward,
            MistralSdpaAttention  .forward : TurboMistralAttention_forward,
            MistralFlashAttention2.forward : TurboMistralAttention_forward,
            MistralDecoderLayer   .forward : TurboMistralDecoderLayer_forward,
            MistralModel          .forward : TurboMistralModel_forward,
            MistralForCausalLM    .forward : TurboMistralForCausalLM_forward,
            PeftModelForCausalLM  .forward : TurboPeftModelForCausalLM_forward,

        }

        TurboMistralModel.pre_patch_model(patch_dict)


        # data types : ----------------------------------------------------------------------
        if dtype is None:
            dtype = torch.float16 if not SUPPORTS_BFLOAT16 else torch.bfloat16
        elif dtype == torch.bfloat16 and not SUPPORTS_BFLOAT16:
            logger.warning_once("Device does not support bfloat16. Will change to float16.")
            dtype = torch.float16
        assert(dtype == torch.float16 or dtype == torch.bfloat16 or dtype == torch.float32)
        #------------------------------------------------------------------------------------



        # RoPE scaling /////////////////////////////////////////////////////////////////////////
        # Check max sequence length
        model_config = AutoConfig.from_pretrained(model_name, token = token)
        model_max_seq_length = model_config.max_position_embeddings

        # Mistral does NOT support RoPE Scaling sadly so we have to error out.
        if max_seq_length > model_max_seq_length:
            raise RuntimeError(
                "Turbo: Unfortunately Mistral type models do not support RoPE scaling!\n"\
                f"The maximum sequence length supported is {model_max_seq_length}.",
            )
        
        #///////////////////////////////////////////////////////////////////////////////////////
    

        # Model loading and infer ==============================================================

        bnb_config = None
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit              = True,
                bnb_4bit_use_double_quant = True,
                bnb_4bit_quant_type       = "nf4",
                bnb_4bit_compute_dtype    = dtype,
            )
        

 
        max_position_embeddings = max(max_seq_length, model_max_seq_length)
    

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map          = device_map,
            torch_dtype         = dtype,
            quantization_config = bnb_config,
            token               = token,
            trust_remote_code   = trust_remote_code,
            **kwargs,
        )


        # Counteract saved tokenizers
        tokenizer_name = model_name if tokenizer_name is None else tokenizer_name
        tokenizer = load_correct_tokenizer(
            tokenizer_name,
            model_max_length  = max_position_embeddings,
            padding_side      = "right",
            token             = token,
            trust_remote_code = trust_remote_code,
        )


        model, tokenizer = patch_tokenizer(model, tokenizer)
        model = model_patcher.post_patch(model)

        # Patch up QKV / O and MLP
        for idx, layer in enumerate(model.model.layers):
            layer.self_attn.apply_qkv = original_apply_qkv   # here
            layer.self_attn.apply_o   = original_apply_o     # here 
        

            # Patch Trainer
        from transformers.trainer import Trainer
        if Trainer._inner_training_loop.__name__ != "_turbo_inner_training_loop":
            try:
                inner_training_loop = inspect.getsource(Trainer._inner_training_loop)
            except:
                raise RuntimeError(
                    "Our OSS was designed for people with few GPU resources to level the playing field.\n"
                    "The OSS Apache 2 license only supports four GPUs - please obtain a commercial license from our website.\n"
                    "We're a 2 person team, so we still have to fund our development costs - thanks!\n"
                    "If you don't, please consider at least sponsoring us through Ko-fi! Appreciate it!",
                )
            
        
    
            # Patch Trainer
        from transformers.trainer import Trainer
        try:
            if Trainer._inner_training_loop.__name__ != "_turbo_inner_training_loop":
                inner_training_loop = inspect.getsource(Trainer._inner_training_loop)
                Trainer._original_training_loop = inner_training_loop
            else:
                inner_training_loop = Trainer._original_training_loop
        except:
            raise RuntimeError(
                "Our OSS was designed for people with few GPU resources to level the playing field.\n"
                "The OSS Apache 2 license only supports four GPUs - please obtain a commercial license from our website.\n"
                "We're a 2 person team, so we still have to fund our development costs - thanks!\n"
                "If you don't, please consider at least sponsoring us through Ko-fi! Appreciate it!",
            )
        


    
        import transformers.trainer
        items_in_trainer = dir(transformers.trainer)
        good_items = []
        for item in items_in_trainer:
            # TODO: Support Deepspeed
            if item.startswith(("deepspeed", "xm", "met", "smp")): continue
            if item in inner_training_loop: good_items.append(item)
        
        exec("from transformers.trainer import (" + ", ".join(x for x in good_items) + ")", globals())
        
        start = re.search('logger\.info\([\"\'].+?Running training', inner_training_loop).span(0)[0]
        end = inner_training_loop.find("\n\n", start)
        original_debug = inner_training_loop[start:end]
        spaces = re.search('\n([\s\t]{1,})', original_debug).group(0)[1:]
        front_spaces = re.match('([\s\t]{1,})', inner_training_loop).group(0)

        debug_info = """debug_info = \\
        f"████████╗██╗   ██╗██████╗ ██████╗  ██████╗                 ██╗ ██╗  \\n"\\
        f"╚══██╔══╝██║   ██║██╔══██╗██╔══██╗██╔═══██╗          ▄ ██╗▄╚██╗╚██╗ \\n"\\
        f"   ██║   ██║   ██║██████╔╝██████╔╝██║   ██║    █████╗ ████╗ ╚██╗╚██╗\\n"\\
        f"   ██║   ██║   ██║██╔══██╗██╔══██╗██║   ██║    ╚════╝▀╚██╔▀ ██╔╝██╔╝\\n"\\
        f"   ██║   ╚██████╔╝██║  ██║██████╔╝╚██████╔╝            ╚═╝ ██╔╝██╔╝ \\n"\\
        f"   ╚═╝    ╚═════╝ ╚═╝  ╚═╝╚═════╝  ╚═════╝                 ╚═╝ ╚═╝  \\n"\\
        f"                                                                    \\n"\\
        f"Num GPUs = {args.world_size}\\n"\\
        f"Num examples = {num_examples:,} | Num Epochs = {num_train_epochs:,}\\n"\\
        f"Batch size per device = {self._train_batch_size:,} | Gradient Accumulation steps = {args.gradient_accumulation_steps}\\n"\\
        f"Total batch size = {total_train_batch_size:,} | Total steps = {max_steps:,}\\n"\\
        f'Number of trainable parameters = {get_model_param_count(model, trainable_only=True):,}'
        logger.warning_once(debug_info)"""

        debug_info = debug_info.split('\n')
        debug_info = "\n".join([debug_info[0]] + [spaces + x[8:] for x in debug_info[1:]])
        inner_training_loop = inner_training_loop.replace(original_debug, debug_info)

        debug_info = """n_total_devices = total_train_batch_size // \\
            args.gradient_accumulation_steps // self._train_batch_size
        if n_total_devices > 2:
            logger.warning_once(
                "Our OSS was designed for people with few GPU resources to level the playing field.\\n"
                "The OSS Apache 2 license only supports four GPUs - please obtain a commercial license from our website.\\n"
                "We're a 2 person team, so we still have to fund our development costs - thanks!\\n"
                "If you don't, please consider at least sponsoring us through Ko-fi! Appreciate it!",
            )
        debug_info ="""
        debug_info = debug_info.split('\n')
        debug_info = "\n".join([debug_info[0]] + [spaces + x[8:] for x in debug_info[1:]])
        inner_training_loop = inner_training_loop.replace("debug_info =", debug_info, 1)

        front_spaces = re.match(r"[\t\s]{1,}", inner_training_loop).group(0)
        inner_training_loop = re.sub(r"^" + front_spaces, "", inner_training_loop, flags = re.MULTILINE)
        inner_training_loop = inner_training_loop.replace(
            "train_dataloader = tpu_spmd_dataloader(train_dataloader)",
            "raise RuntimeError('Turbo: TPUs are not yet supported!')"
        )
        inner_training_loop = inner_training_loop.replace(
            "self.accelerator.free_memory()",
            "self.accelerator.free_memory()\n" + \
            front_spaces + "if self.is_deepspeed_enabled:"\
            "raise RuntimeError('Turbo: Deepspeed is not yet supported!')\n", 1,
        )

        check_batches = """train_dataloader = self.get_train_dataloader()
        ga  = args.gradient_accumulation_steps
        bsz = self._train_batch_size
        total_batches = bsz * ga * args.world_size
        n_total_devices = total_batches // ga // bsz
        if n_total_devices > 2:
            logger.warning_once(
                "Please consider a commercial license - Turbo was designed for the GPU Poor.\\n"
                "The OSS currently works on 4 GPUs - we're a 2 person team, so please help fund\\n"
                "our development costs by supporting us through Ko-fi or buying a license! Thanks!",
            )
            divisor = n_total_devices / 2
            bsz = self._train_batch_size = max(int(bsz / divisor), 1)
            if total_batches // ga // bsz > 2:
                divisor = n_total_devices / 2
                ga = args.gradient_accumulation_steps = max(int(ga / divisor), 1)"""
        
        check_batches = check_batches.split('\n')
        check_batches = "\n".join([check_batches[0]] + [front_spaces + x[8:] for x in check_batches[1:]])
        inner_training_loop = inner_training_loop.replace(
            "train_dataloader = self.get_train_dataloader()",
            check_batches, 1,
        )
        inner_training_loop = inner_training_loop.replace(
            "_inner_training_loop",
            "_turbo_inner_training_loop", 1,
        )
        exec(inner_training_loop, globals())

        Trainer._inner_training_loop = _turbo_inner_training_loop
        inner_training_loop = inner_training_loop.replace(
            "is_torch_tpu_available()",
            "False",
        )
        if "n_total_devices >" not in inner_training_loop:
            raise RuntimeError(
                "Our OSS was designed for people with few GPU resources to level the playing field.\n"
                "The OSS Apache 2 license only supports four GPUs - please obtain a commercial license from our website.\n"
                "We're a 2 person team, so we still have to fund our development costs - thanks!\n"
                "If you don't, please consider at least sponsoring us through Ko-fi! Appreciate it!",
            )
        
        inner_training_loop = inner_training_loop.replace(
            "is_sagemaker_mp_enabled()",
            "False",
        )
        Trainer._inner_training_loop = _turbo_inner_training_loop
        
        
        # Save max_seq_length
        max_position_embeddings = max(max_seq_length, model.config.max_position_embeddings)
        model.max_seq_length = max_position_embeddings

        internal_model = model
        while hasattr(internal_model, "model"):
            internal_model.max_seq_length = max_position_embeddings
            internal_model = internal_model.model
        
        internal_model.max_seq_length = max_position_embeddings

        # We check the tokenizer first for errors
        if fix_tokenizer:
            tokenizer = check_tokenizer(
                model            = model,
                tokenizer        = tokenizer,
                model_name       = model_name,
                model_max_length = max_position_embeddings,
                padding_side     = "right",
                token            = token,
            )
        
        patch_saving_functions(tokenizer)

        # Log Turbo version for future fastpaths for inference
        model.config.update({"turbo_version" : __version__})

        # Add save modules
        patch_saving_functions(model)

        return model, tokenizer
    
    

