# utils
from typing import Optional, Any
import warnings

# torch
import torch

warnings.filterwarnings(action = "ignore", category = UserWarning, module = "torch")

# transformers
import bitsandbytes as bnb
from transformers.models.llama.modeling_llama import logger
from transformers import AutoTokenizer

# 
from platform import system as platform_system

from tabulate import tabulate

platform_system = platform_system()

__version__ = "2024.1"


#------------------------------------------------------------------------------------------
# Get Flash Attention v2 if Ampere (RTX 30xx, A100)
major_version, minor_version = torch.cuda.get_device_capability()
if major_version >= 8:
    try:
        from flash_attn import flash_attn_func
        # Check for CUDA linking errors "undefined symbol: _ZNK3c106SymIntltEl"
        try:
            from flash_attn.flash_attn_interface import flash_attn_cuda
            FLASH_ATTENTION = True
        except:
            logger.warning_once(
                "Turbo: Your Flash Attention 2 installation seems to be broken?\n"\
                "A possible explanation is you have a new CUDA version which isn't\n"\
                "yet compatible with FA2? Please file a ticket to Turbo or FA2.\n"\
                "We shall now use Xformers instead, which gets a 0.01% performance hit.\n"\
                "We found this negligible impact by benchmarking on 1x A100."
            )
            FLASH_ATTENTION = False
    except:
        FLASH_ATTENTION = False
else:
    # Tri Dao's benchmark shows xformers is faster for now.
    FLASH_ATTENTION = False

#-------------------------------------------------------------------------------------------

SUPPORTS_BFLOAT16 = torch.cuda.is_bf16_supported()


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Xformers for to use flash attention 2
import xformers.ops.fmha as xformers
xformers_attention = xformers.memory_efficient_attention
from xformers import __version__ as xformers_version

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


def get_stats(model_type):
    # Get GPU and system info
    gpu_stats = torch.cuda.get_device_properties(0)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)

    # Prepare data for tabulation
    data = [
        ["Turbo", f"Turbo {model_type} patching release {__version__}"],
        ["GPU", f"{gpu_stats.name}. Max memory: {max_memory} GB. Platform = {platform_system}"],
        ["Pytorch", f"Version: {torch.__version__}. CUDA = {gpu_stats.major}.{gpu_stats.minor}. CUDA Toolkit = {torch.version.cuda}"],
        ["Bfloat16", str(SUPPORTS_BFLOAT16).upper()],
        ["Xformers", xformers_version],
        ["FLASH ATTENTION", FLASH_ATTENTION],
        ["License", "Free Apache: http://github.com/turbo/turbo"]
    ]
    # Print table
    print("""
████████╗██╗   ██╗██████╗ ██████╗  ██████╗                 ██╗ ██╗  
╚══██╔══╝██║   ██║██╔══██╗██╔══██╗██╔═══██╗          ▄ ██╗▄╚██╗╚██╗ 
   ██║   ██║   ██║██████╔╝██████╔╝██║   ██║    █████╗ ████╗ ╚██╗╚██╗
   ██║   ██║   ██║██╔══██╗██╔══██╗██║   ██║    ╚════╝▀╚██╔▀ ██╔╝██╔╝
   ██║   ╚██████╔╝██║  ██║██████╔╝╚██████╔╝            ╚═╝ ██╔╝██╔╝ 
   ╚═╝    ╚═════╝ ╚═╝  ╚═╝╚═════╝  ╚═════╝                 ╚═╝ ╚═╝  
                                                                    """)
    print(tabulate(data, headers=["Property", "Value"], tablefmt="grid"))

    # **************************************************************************************************************************************
    





from ..integrations.lora import *

# The Exports 

__all__ = [
    "xformers",
    "xformers_attention",
    "xformers_version",
    "__version__",
    "FLASH_ATTENTION",
    "SUPPORTS_BFLOAT16",
    "platform_system",
    "get_stats",
]


