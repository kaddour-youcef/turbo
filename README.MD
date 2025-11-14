# Turbo: Efficient LLM Fine-Tuning

## Overview
Turbo is a Python library designed to fine-tune large language models (LLMs) efficiently, achieving **60% GPU memory savings** and **30% time reduction** compared to traditional fine-tuning methods. It dynamically adapts to different GPU architectures and optimizes kernel computations for faster training.

## Features
- **Adaptive Installation**: Automatically selects the best configuration based on GPU architecture.
- **Optimized Memory Management**: Uses 4-bit quantization and LoRA-based fine-tuning.
- **Efficient Training**: Employs `SFTTrainer` with optimized hyperparameters.
- **Hugging Face Integration**: Seamlessly loads and fine-tunes models.

## Installation
Turbo provides a tailored installation depending on the GPU type.

```python
import torch
major_version, minor_version = torch.cuda.get_device_capability()
if major_version >= 8:
    print('You have a colab_ampere')
    !pip install "turbo[colab_ampere] @ git+https://github.com/kaddour-youcef/turbo.git"
else:
    print('You have colab')
    !pip install "turbo[colab] @ git+https://github.com/kaddour-youcef/turbo.git"
```

## Model Setup
We use `TurboLanguageModel` to optimize model functions dynamically, reducing memory usage and increasing speed.

```python
import torch
from turbo import TurboLanguageModel

model, tokenizer = TurboLanguageModel.from_pretrained(
    model_name="corneille97/llama-2-7b-4bits-turbo",
    max_seq_length=2048,
    dtype=None,  # Auto-detect
    load_in_4bit=True,  # Load model in 4-bit for faster inference
)

model = TurboLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing=True,
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)
```

## Dataset Preparation
Fine-tune using the `alpaca-cleaned` dataset with a structured prompt format.

```python
from datasets import load_dataset

dataset = load_dataset("yahma/alpaca-cleaned", split="train")

def formatting_prompts_func(examples):
    template = """
    ### Instruction:
    {}
    
    ### Input:
    {}
    
    ### Response:
    {}
    """
    
    texts = [template.format(i, x, o) for i, x, o in zip(examples["instruction"], examples["input"], examples["output"])]
    return {"text": texts}

dataset = dataset.map(formatting_prompts_func, batched=True)
```

## Training
Leverage `SFTTrainer` for optimized fine-tuning.

```python
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    dataset_num_proc=2,
    packing=False,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=60,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs",
    ),
)
```

## GPU Memory and Performance Monitoring
Monitor memory utilization before and after training.

```python
gpu_stats = torch.cuda.get_device_properties(0)
max_memory_gb = round(gpu_stats.total_memory / (1024 ** 3), 3)
reserved_memory_gb = round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3)

print(f"GPU = {gpu_stats.name}. Max memory = {max_memory_gb} GB.")
print(f"{reserved_memory_gb} GB of memory reserved.")
```

## Start Training
```python
trainer_stats = trainer.train()
```

## Post-Training Statistics
Check GPU utilization and training duration.

```python
used_memory_gb = round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3)
used_percentage = round(used_memory_gb / max_memory_gb * 100, 3)

print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
print(f"{round(trainer_stats.metrics['train_runtime'] / 60, 2)} minutes used for training.")
print(f"Peak reserved memory = {used_memory_gb} GB ({used_percentage} % of max memory).")
```

## Conclusion
Turbo enables efficient fine-tuning of large models with minimal resource usage. By leveraging 4-bit quantization and LoRA optimizations, it reduces GPU memory consumption and speeds up training time significantly.

### 📌 Key Benefits:
✅ **60% GPU memory savings**  
✅ **30% training time reduction**  
✅ **Seamless Hugging Face integration**  
✅ **Adaptive GPU optimization**  

---

### 🚀 Get Started Today!
Fine-tune your LLMs efficiently with Turbo and maximize your GPU resources.

