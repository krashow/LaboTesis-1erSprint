from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM

login(token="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")

model_name = "meta-llama/Llama-2-7b-chat-hf"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

print(" Modelo LLaMA cargado correctamente")
