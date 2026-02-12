#%%
import torch as t
from transformer_lens import HookedTransformer

from leshy import explore

#%%

MODEL_NAME = "qwen2.5-1.5b-instruct"
# MODEL_NAME = "gemma-2-2b-it"
# MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
model = HookedTransformer.from_pretrained(
    MODEL_NAME,
    device="cuda",
    dtype="bfloat16",
)

#%%

# prompt = "What is the capital of France?"
# prompt = "What's bigger: 9.11 or 9.9?"
prompt = "Who was the most famous pirate?"
prompt_toks = model.tokenizer.apply_chat_template(
    [
        { "role": "user", "content": prompt }
    ],
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
)

explore(model, prompt_toks)


#%%