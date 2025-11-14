
__all__ = [
    "INT_TO_FLOAT_MAPPER",
    "FLOAT_TO_INT_MAPPER",
]

__INT_TO_FLOAT_MAPPER = \
{
    "corneille97/mistral-7b-bnb-4bit"    : (
        "corneille97/mistral-7b",
        "mistralai/Mistral-7B-v0.1",
    ),
    "corneille97/llama-2-7b-4bits-turbo"    : (
        "corneille97/llama-2-7b",
        "meta-llama/Llama-2-7b-hf",
    ),
}

INT_TO_FLOAT_MAPPER = {}
FLOAT_TO_INT_MAPPER = {}

for key, values in __INT_TO_FLOAT_MAPPER.items():
    INT_TO_FLOAT_MAPPER[key] = values[0]

    for value in values:
        FLOAT_TO_INT_MAPPER[value] = key
    

