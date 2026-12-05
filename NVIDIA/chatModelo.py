# ==========================================
# Chat interativo com o modelo LoRA treinado (GPU NVIDIA/CUDA)
# Uso: python NVIDIA/chatModelo.py
# Digite a pergunta; para casos de auditoria, cole o trecho/base legal numa linha começando com ">".
# Comandos: "sair" encerra.
# ==========================================

import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELO_BASE = "meta-llama/Llama-3.2-3B"
CAMINHO_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lora_model_saude")

if not torch.cuda.is_available():
    raise RuntimeError("Nenhuma GPU CUDA detectada.")

print("Carregando modelo na GPU...")
tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE)
model = AutoModelForCausalLM.from_pretrained(MODELO_BASE, dtype=torch.bfloat16, device_map={"": 0})
model = PeftModel.from_pretrained(model, CAMINHO_MODELO)
model.eval()

print("\nModelo pronto. Digite sua pergunta (ou 'sair').")
print("Para auditoria, na linha seguinte digite '> ' + trecho e base legal; Enter vazio envia.\n")

while True:
    try:
        pergunta = input("Pergunta: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not pergunta:
        continue
    if pergunta.lower() in {"sair", "exit", "quit"}:
        break

    contexto = []
    while True:
        linha = input("         > ").strip()
        if not linha:
            break
        contexto.append(linha.lstrip("> ").strip())

    prompt = f"### Pergunta: {pergunta}"
    if contexto:
        prompt += "\n\n" + " ".join(contexto)
    prompt += "\n\n### Resposta:"

    entradas = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        saida = model.generate(**entradas, max_new_tokens=300, do_sample=False,
                               repetition_penalty=1.1, pad_token_id=tokenizer.eos_token_id)
    resposta = tokenizer.decode(saida[0, entradas["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\nResposta: {resposta.split('### Pergunta')[0].strip()}\n")
    sys.stdout.flush()

print("Encerrado.")
