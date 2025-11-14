
# torch
import torch

#transformers 
from transformers.models.llama.modeling_llama import (
    logger,
)
from transformers import set_seed as transformers_set_seed

# PEFT
from peft import LoraConfig, TaskType, get_peft_model as _get_peft_model
from peft import PeftModelForCausalLM
# own
from ..model_saver import *
from .._config import *
from ...kernels.llama import *
from ...kernels.llama import apply_lora_mlp
from .._peft import *

from bitsandbytes.nn import Linear4bit as Bnb_Linear4bit
from peft.tuners.lora import Linear4bit as Peft_Linear4bit

def _wrap_turbo_inference(generate, device_type, dtype):
    # Wraps inference with bfloat16 / float16
    @torch.inference_mode
    def _turbo_generate(*args, **kwargs):
        with torch.autocast(device_type = device_type, dtype = dtype):
            return generate(*args, **kwargs)
    return _turbo_generate



class TurboBaseModel:
    "Class for a base model mockup on hugging face"

    @staticmethod
    def get_model_config():
        config = {}
        return config

    

    @staticmethod
    def from_pretrained():
        pass

    @staticmethod
    def get_peft_model(
         model,
        r                   = 16,
        target_modules      = ["q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"],
        lora_alpha          = 16,
        lora_dropout        = 0,
        bias                = "none",
        layers_to_transform = None,
        layers_pattern      = None,
        use_gradient_checkpointing = True,
        random_state        = 3407,
        max_seq_length      = 2048, # not used anymore
        use_rslora          = False,
        modules_to_save     = None,
        init_lora_weights   = True,
        loftq_config        = {},
        **kwargs,
    ):
        transformers_set_seed(random_state)

        if isinstance(model, PeftModelForCausalLM):
            raise TypeError(
                "Turbo: Your model already has LoRA adapters. No need to run this again!"
            )
        
        if loftq_config is None: loftq_config = {}

        import inspect
        signature = str(inspect.signature(LoraConfig))
        SUPPORTS_LOFTQ  = "loftq_config" in signature
        SUPPORTS_RSLORA = "use_rslora"   in signature

        assert(max_seq_length <= model.max_seq_length)

        if lora_dropout != 0:
            logger.warning_once(
                f"Turbo: Dropout = 0 is supported for fast patching. You are using dropout = {lora_dropout}.\n"\
                f"Turbo will patch all other layers, except LoRA matrices, causing a performance hit."
            )
        

        if bias != "none":
            logger.warning_once(
                f"Turbo: bias = `none` is supported for fast patching. You are using bias = {bias}.\n"\
                f"Turbo will patch all other layers, except LoRA matrices, causing a performance hit."
            )
        

        if not (type(init_lora_weights) is bool or \
            init_lora_weights == "gaussian" or init_lora_weights == "loftq"):
            raise ValueError(
                'Turbo: `init_lora_weights` must be either [True, False, "gaussian", "loftq"].'
            )
        

        if init_lora_weights == "loftq":

            if not SUPPORTS_LOFTQ:
                import peft
                raise RuntimeError(
                    f"Turbo: Your PEFT version of {peft.__version__} does not support LoftQ init.\n"\
                    "Please install PEFT 0.7.2 or higher.\n"\
                    "You can also install from source: `pip install git+https://github.com/huggingface/peft.git"
                )
            

            if loftq_config == {}:
                from peft import LoftQConfig
                logger.warning_once(
                    f"Turbo: init_lora_weights = `loftq` is set, but `loftq_config` is None.\n"\
                    f"We shall use `loftq_config = LoftQConfig(loftq_bits = 4, loftq_iter = 1)`."
                )
                loftq_config = LoftQConfig(loftq_bits = 4, loftq_iter = 1)
            
            
            if hasattr(model.config, "quantization_config"):
                raise ValueError(
                    "Turbo: You are using `loftq` init, yet `load_in_4bit = True` was set.\n"\
                    "Reload your model without any quantization by setting `load_in_4bit = False`."
                )
            
        

        assert(type(use_rslora) is bool)
        if use_rslora:
            if not SUPPORTS_RSLORA:
                # We manually check for PEFT
                import peft
                raise RuntimeError(
                    f"Turbo: Your PEFT version of {peft.__version__} does not support `use_rslora`.\n"\
                    "Please install PEFT 0.7.2 or higher.\n"\
                    "You can also install from source: `pip install git+https://github.com/huggingface/peft.git"
                )
            
        

        accepted_modules = frozenset(("q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj",),)
        
        model.config.update({"turbo_version" : __version__})
        
        
        train_lm_head = False
        train_embed_tokens = False
        final_modules = []

        for module in target_modules:
            if module == "lm_head":
                logger.warning_once(
                    "Turbo: `lm_head` should be placed in `modules_to_save` and not `target_modules`."\
                    "We shall do it for you!"
                )
                train_lm_head = True
                if modules_to_save is None: modules_to_save = ["lm_head"]
                else: modules_to_save.append("lm_head")

            elif module == "embed_tokens":
                logger.warning_once(
                    "Turbo: `embed_tokens` should be placed in `modules_to_save` and not `target_modules`."\
                    "We shall do it for you!"
                )
                train_embed_tokens = True
                if modules_to_save is None: modules_to_save = ["embed_tokens"]
                else: modules_to_save.append("embed_tokens")

            else:
                assert(module in accepted_modules)
                final_modules.append(module)
        

        # Check modules_to_save
        if modules_to_save is not None:
            for module in modules_to_save:
                if module == "lm_head":
                    train_lm_head = True
                elif module == "embed_tokens":
                    train_embed_tokens = True
            
        
        

        # Get LoRA
        arguments = dict(
            r                   = r,
            lora_alpha          = lora_alpha,
            target_modules      = final_modules,
            lora_dropout        = lora_dropout,
            bias                = bias,
            task_type           = TaskType.CAUSAL_LM,
            layers_to_transform = layers_to_transform,
            init_lora_weights   = init_lora_weights,
            loftq_config        = loftq_config,
            use_rslora          = use_rslora,
            modules_to_save     = modules_to_save,
            **kwargs,
        )
        if not SUPPORTS_LOFTQ:  del arguments["loftq_config"]
        if not SUPPORTS_RSLORA: del arguments["use_rslora"]

        lora_config = LoraConfig(**arguments)
        model = _get_peft_model(model, lora_config)

        model = TurboBaseModel.patch_peft_model(model, use_gradient_checkpointing)
        
        
        # Now patch lm_head and embed_tokens
        if train_embed_tokens:
            print("Turbo: Casting embed_tokens to float32")
            assert(hasattr(model.model.model.embed_tokens, "modules_to_save"))
            model.model.model.embed_tokens.modules_to_save.default.to(torch.float32)
            model.model.model.embed_tokens.modules_to_save.default.requires_grad_(True)
        

        if train_lm_head:
            print("Turbo: Casting lm_head to float32")
            assert(hasattr(model.model.lm_head, "modules_to_save"))
            model.model.lm_head.modules_to_save.default.to(torch.float32)
            model.model.lm_head.modules_to_save.default.requires_grad_(True)
        

        return model
    
    
    @staticmethod
    def patch_peft_model(
        model,
        use_gradient_checkpointing = True,
    ):
        if not isinstance(model, PeftModelForCausalLM):
            raise TypeError(
                "Turbo: Your model needs to call `.get_peft_model` first!"
            )
        
        # Get activation function
        model_type = model.config.model_type

        #if   model_type == "llama":   apply_lora_mlp = apply_lora_mlp
        #elif model_type == "mistral": apply_lora_mlp = apply_lora_mlp
        #elif model_type == "phi":   apply_lora_mlp = apply_lora_mlp_geglu_approx
        #else:
        #    raise NotImplementedError(f"Turbo: {model_type} is not yet implemented!")
        #


        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing = use_gradient_checkpointing,
            use_reentrant = True,
        )

        # Fix up config for transformers uploading PEFT
        for active_adapter in model.peft_config.keys():
            # Not necessary since we requires transformers >= 4.37
            if False:
                name = model.peft_config[active_adapter].base_model_name_or_path
                if name.startswith("turbo/") and name.endswith("-bnb-4bit"):
                    name = name[:len(name) - len("-bnb-4bit")]
                    model.peft_config[active_adapter].base_model_name_or_path = name
                
            # Add revision to enable future fast inference paths
            model.peft_config[active_adapter].revision = f"turbo"
        

        from transformers.trainer import Trainer 

        
        if Trainer._inner_training_loop.__name__ != "_turbo_inner_training_loop":
            raise RuntimeError(
                "Our OSS was designed for people with few GPU resources to level the playing field.\n"
                "The OSS Apache 2 license only supports four GPUs - please obtain a commercial license from our website.\n"
                "We're a 2 person team, so we still have to fund our development costs - thanks!\n"
                "If you don't, please consider at least sponsoring us through Ko-fi! Appreciate it!",
            )
        


        # Fix loftq issues
        # loftq_config must not = None, but rather {}
        all_configs = model.peft_config
        for key, current_config in all_configs.items():
            if hasattr(current_config, "loftq_config") and current_config.loftq_config is None:
                new_args = current_config.__dict__
                new_args["loftq_config"] = {}
                current_config = current_config.__class__(**new_args)
                all_configs[key] = current_config
            
        


        # Do patching
        n_mlp = 0
        n_qkv = 0
        n_o   = 0
        import types

        active_adapter = model.active_adapters[0] if \
            hasattr(model, "active_adapters") else model.active_adapter

        # Get dropout and bias
        lora_dropout = model.peft_config[active_adapter].lora_dropout
        bias         = model.peft_config[active_adapter].bias

        if lora_dropout == 0 and bias == "none":
            for idx, layer in enumerate(model.model.model.layers):

                # MLP patching
                gate_proj = layer.mlp.gate_proj
                up_proj   = layer.mlp.  up_proj
                down_proj = layer.mlp.down_proj

                if  hasattr(gate_proj, "lora_A") and \
                    hasattr(  up_proj, "lora_A") and \
                    hasattr(down_proj, "lora_A") and \
                    (getattr(gate_proj, "base_layer", gate_proj).bias is None) and \
                    (getattr(  up_proj, "base_layer",   up_proj).bias is None) and \
                    (getattr(down_proj, "base_layer", down_proj).bias is None) and \
                    (getattr(gate_proj, "lora_magnitude_vector", None) is None) and \
                    (getattr(  up_proj, "lora_magnitude_vector", None) is None) and \
                    (getattr(down_proj, "lora_magnitude_vector", None) is None):
                    
                    layer.mlp.forward = types.MethodType(apply_lora_mlp, layer.mlp)
                    n_mlp += 1
                else:
                    logger.warning_once(
                        "Turbo cannot patch MLP layers with our manual autograd engine since either LoRA adapters\n"\
                        "are not enabled or a bias term (like in Qwen) is used."
                    )
                

                # QKV attention patching
                q_proj = layer.self_attn.q_proj
                k_proj = layer.self_attn.k_proj
                v_proj = layer.self_attn.v_proj
                if  hasattr(q_proj, "lora_A") and \
                    hasattr(k_proj, "lora_A") and \
                    hasattr(v_proj, "lora_A") and \
                    (getattr(q_proj, "base_layer", q_proj).bias is None) and \
                    (getattr(q_proj, "base_layer", k_proj).bias is None) and \
                    (getattr(q_proj, "base_layer", v_proj).bias is None) and \
                    (getattr(q_proj, "lora_magnitude_vector", None) is None) and \
                    (getattr(k_proj, "lora_magnitude_vector", None) is None) and \
                    (getattr(v_proj, "lora_magnitude_vector", None) is None):
                    layer.self_attn.apply_qkv = apply_lora_qkv
                    n_qkv += 1
                else:
                    logger.warning_once(
                        "Turbo cannot patch Attention layers with our manual autograd engine since either LoRA adapters\n"\
                        "are not enabled or a bias term (like in Qwen) is used."
                    )
                

                # O attention patching
                o_proj = layer.self_attn.o_proj
                if hasattr(o_proj, "lora_A") and \
                    (getattr(o_proj, "base_layer", o_proj).bias is None) and \
                    (getattr(o_proj, "lora_magnitude_vector", None) is None):

                    layer.self_attn.apply_o = apply_lora_o
                    n_o += 1
                else:
                    logger.warning_once(
                        "Turbo cannot patch O projection layer with our manual autograd engine since either LoRA adapters\n"\
                        "are not enabled or a bias term (like in Qwen) is used."
                    )
                
            
        

        logger.warning_once(
            f"Turbo {__version__} patched {len(model.model.model.layers)} layers with "\
            f"{n_qkv} QKV layers, {n_o} O layers and {n_mlp} MLP layers.",
        )
        patch_saving_functions(model)

        # Patch cross entropy loss labels
        max_seq_length = model.max_seq_length
        extra_ignored_labels = torch.full((max_seq_length, 1), -100, device = "cuda")
        model.model.extra_ignored_labels = extra_ignored_labels
        internal_model = model
        while hasattr(internal_model, "model"):
            internal_model.max_seq_length = max_seq_length
            internal_model = internal_model.model
        
        internal_model.max_seq_length = max_seq_length
        return model
    

    @staticmethod
    def post_patch(model):
        # Patch model
        layers = model.model.layers

        # Torch.compile fails on embedding matrix??
        # Workaround randomnly fixes it for torch versions < 2.2
        model.model.embed_tokens = torch.nn.Embedding.from_pretrained(model.model.embed_tokens.weight)
        model.config.update({"turbo_version" : __version__})

        # We also do this for the lm_head
        lm_head = torch.nn.Linear(1, 1, bias = None)
        del lm_head.weight
        lm_head.weight = model.lm_head.weight
        lm_head.in_features  = lm_head.weight.shape[1]
        lm_head.out_features = lm_head.weight.shape[0]
        model.lm_head = lm_head

        # Also patch all dtypes - BnB seems to not allocate the correct type?
        # BnB default dtype seems to be float16!
        correct_dtype = lm_head.weight.dtype

        for name, module in model.named_modules():
            if isinstance(module, (Bnb_Linear4bit, Peft_Linear4bit)):
                weight = module.weight
                quant_state = weight.quant_state

                if type(quant_state) is list:
                    # BnB seems to have float16 as default!
                    module.weight.quant_state[2] = correct_dtype # Cast to correct dtype
                else:
                    # https://github.com/TimDettmers/bitsandbytes/pull/763/files
                    quant_state.dtype = correct_dtype
                
            
             # Downcast RoPE embedding to correct data type
            if (name.endswith("rotary_emb") or hasattr(module, "cos_cached")) \
                and (module.cos_cached.dtype != correct_dtype):
                
                module.cos_cached = module.cos_cached.to(correct_dtype)
                module.sin_cached = module.sin_cached.to(correct_dtype)
                
            
        

        # Clear deleted GPU items
        import gc
        for _ in range(3):
            gc.collect()
            torch.cuda.empty_cache()
        return model
    

    @staticmethod
    def for_inference(model):
        internal_model = model
        internal_model.gradient_checkpointing = False
        internal_model.training = False

        while hasattr(internal_model, "model"):
            internal_model = internal_model.model
            internal_model.gradient_checkpointing = False
            internal_model.training = False
        

        # Also check if lm_head / embeddings are trained
        internal_model = model
        while not hasattr(internal_model, "lm_head"):
            internal_model = internal_model.model
        
        lm_head = internal_model.lm_head.weight
        device_type = lm_head.device.type
        dtype = model.config.torch_dtype
        
        if type(dtype) is str:
            if   dtype ==  "float16": dtype = torch.float16
            elif dtype == "bfloat16": dtype = torch.bfloat16
        

        # Wrap model.generate
        model._unwrapped_old_generate = model.generate
        model.generate = _wrap_turbo_inference(model.generate, device_type, dtype)
    


    @staticmethod
    def for_training(model, use_gradient_checkpointing = True):
        internal_model = model
        internal_model.gradient_checkpointing = use_gradient_checkpointing
        internal_model.training = True

        # Delete all fast inference loras
        for param in model.parameters():
            if hasattr(param, "_turbo_lora"):
                del param._turbo_lora
        

        while hasattr(internal_model, "model"):
            internal_model = internal_model.model
            internal_model.gradient_checkpointing = use_gradient_checkpointing
            internal_model.training = True
        

        # Also revert model.generate
        if hasattr(model, "_unwrapped_old_generate"):
            model.generate = model._unwrapped_old_generate
            del model._unwrapped_old_generate
        
    
