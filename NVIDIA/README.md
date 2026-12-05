# Ambiente NVIDIA (CUDA)

Treino LoRA do `meta-llama/Llama-3.2-3B` e interface web com RAG, rodando na GPU NVIDIA.

## Requisitos

- GPU NVIDIA com ≥ 8 GB de VRAM (testado em RTX 4070 Laptop 8 GB).
- `torch>=2.6` com CUDA (cu124). O `transformers` exige torch 2.6+ para retomar checkpoints.
- Acesso ao modelo gated `meta-llama/Llama-3.2-3B` no Hugging Face (`hf auth login`).
- Fedora: `bash NVIDIA/Fedora-instalar_ambienteNVIDIA.sh` instala tudo.
- Windows: crie um venv e instale
  ```bash
  pip install "torch>=2.6" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt streamlit chromadb sentence-transformers pyyaml
  ```

## 1. Montar o dataset

```bash
python NVIDIA/montar_dataset.py
```

Junta todos os `data/raw/*.jsonl` (ignora comentários `//`, remove marcadores `[cite...]` e duplicatas) em `data/dataset_mestre.jsonl`.

## 2. Treinar

```bash
python NVIDIA/indexNvidia.py            # do zero (3 épocas)
python NVIDIA/indexNvidia.py --retomar  # continua do último checkpoint em training/checkpoints_salvos
```

O adaptador LoRA final é salvo em `models/lora_model_saude/`.

## 3. Avaliar

```bash
python NVIDIA/avaliarModelo.py                  # 15 perguntas por arquivo de data/raw + 15 inéditas
python NVIDIA/avaliarModelo.py --por-arquivo 30
```

Gera `training/avaliacao_modelo.md` e `training/avaliacao_modelo.json` (F1, acerto de veredito, normas citadas a mais).

## 4. Usar o modelo

Terminal:

```bash
python NVIDIA/chatModelo.py
```

Interface web (na raiz do projeto):

```bash
streamlit run interface.py --server.address 127.0.0.1
```

Clique em **Preparar assistente**. O carregamento leva ~2 min (modelo + base jurídica).

## RAG da interface

- Consulta só normas federais: Constituição, Lei 8.080, Lei 8.142, LC 141 e Decreto 7.508 (de `chroma_db_sus/`), mais as normas de vigilância sanitária usadas no treino (`data/OK_*.md`). As normas estaduais e municipais do Chroma ficam de fora.
- Se a pergunta cita uma norma (ex.: "RDC nº 50/2002"), a busca fica restrita a ela.
- Candidatos por palavra-chave + similaridade vetorial (`all-MiniLM-L6-v2`), reordenados pelo cross-encoder multilíngue `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Os 3 melhores trechos vão no prompt.
- A busca roda na CPU para deixar a VRAM inteira para o LLaMA.

## Limitações conhecidas

- O modelo acerta o tipo de resposta, mas erra valores exatos (áreas em m², prazos) com frequência.
- O LoRA foi treinado sem trechos de lei no prompt: às vezes ignora o trecho certo recuperado pelo RAG.
