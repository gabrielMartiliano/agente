# Ambiente NVIDIA (CUDA)

Treino LoRA do `meta-llama/Llama-3.2-3B` e interface web com RAG, rodando na GPU NVIDIA.

## Requisitos

- GPU NVIDIA com ≥ 8 GB de VRAM (testado em RTX 4070 Laptop 8 GB).
- `torch>=2.6` com CUDA (cu124). O `transformers` exige torch 2.6+ para retomar checkpoints.
- Acesso ao modelo gated `meta-llama/Llama-3.2-3B` no Hugging Face (`hf auth login`).
- Base vetorial `chroma_db_sus/` na raiz do projeto (gerada por `indexador_rag.py`), usada pelo RAG.
- Fedora: `bash NVIDIA/Fedora-instalar_ambienteNVIDIA.sh` instala tudo.
- Windows: crie um venv e instale
  ```bash
  pip install "torch>=2.6" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt streamlit chromadb sentence-transformers pyyaml
  ```

## 1. Montar o dataset

```bash
python NVIDIA/montar_dataset.py --rag   # recomendado: treina o modelo a usar os trechos do RAG
python NVIDIA/montar_dataset.py         # só pergunta + resposta (formato antigo)
```

Junta todos os `data/raw/*.jsonl` (ignora comentários `//`, remove marcadores `[cite...]` e duplicatas) em `data/dataset_mestre.jsonl`.

Com `--rag`, cada exemplo recebe o mesmo bloco "Trechos da legislação" que a interface envia:

- 70% com os trechos recuperados pela busca para aquela pergunta;
- 15% com trechos sorteados sem relação (o modelo aprende a ignorar contexto inútil);
- 15% sem trechos.

A busca usa a GPU se disponível (~5 min para 2.013 perguntas). O `data/dataset_mestre.jsonl` do repositório já está no formato `--rag`.

## 2. Treinar

```bash
python NVIDIA/indexNvidia.py            # do zero (3 épocas, ~40 min na RTX 4070 Laptop)
python NVIDIA/indexNvidia.py --retomar  # continua do último checkpoint em training/checkpoints_salvos
```

O adaptador LoRA final é salvo em `models/lora_model_saude/` (não versionado: cada máquina treina o seu).

## 3. Avaliar

```bash
python NVIDIA/avaliarModelo.py                               # 15 perguntas por arquivo de data/raw + 15 inéditas
python NVIDIA/avaliarModelo.py --por-arquivo 60 --comparar   # mesmas perguntas sem RAG e com RAG
```

Gera `training/avaliacao_modelo.md` (ou `training/avaliacao_rag.md` com `--comparar`) e o `.json` correspondente, com:

- **F1**: sobreposição de palavras com a resposta de referência;
- **Números**: acerto dos valores com unidade (m², %, dias, horas, leitos);
- **Veredito**: acerto de conforme/inconforme nas perguntas de auditoria;
- **Normas extras**: leis citadas que não estão na pergunta nem na referência.

## 4. Usar o modelo

Terminal (sem RAG):

```bash
python NVIDIA/chatModelo.py
```

Interface web com RAG (na raiz do projeto):

```bash
streamlit run interface.py --server.address 127.0.0.1
```

Clique em **Preparar assistente**. O carregamento leva ~2,5 min (modelo + base jurídica). Cada resposta mostra o tempo gasto ("Pensou por X s").

## RAG (`rag_federal.py`)

Usado pela interface, pelo `montar_dataset.py --rag` e pelo `avaliarModelo.py --comparar`, para que treino, avaliação e uso tenham o mesmo prompt.

- Consulta só normas federais: Constituição, Lei 8.080, Lei 8.142, LC 141 e Decreto 7.508 (de `chroma_db_sus/`), mais as normas de vigilância sanitária usadas no treino (`data/OK_*.md`). As normas estaduais e municipais do Chroma ficam de fora.
- Se a pergunta cita uma norma (ex.: "RDC nº 50/2002"), a busca fica restrita a ela.
- Candidatos por palavra-chave + similaridade vetorial (`all-MiniLM-L6-v2`), reordenados pelo cross-encoder multilíngue `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Os 3 melhores trechos vão no prompt, sem o cabeçalho de metadados do Chroma.
- Na interface, a busca roda na CPU para deixar a VRAM inteira para o LLaMA.

## Resultados (253 perguntas, RTX 4070 Laptop)

| | Treino sem trechos, sem RAG | Treino sem trechos, com RAG | Treino `--rag`, sem RAG | **Treino `--rag`, com RAG** |
|---|---|---|---|---|
| F1 | 0,46 | 0,42 | 0,43 | **0,50** |
| Números certos (30 perguntas) | 35% | 28% | 22% | **31%** |
| Veredito (188 perguntas) | 166 | 157 | 166 | **164** |
| Respostas com normas extras | 5 | 27 | 5 | **3** |

238 das 253 perguntas vêm do próprio dataset de treino, o que favorece o modelo treinado com `--rag`. Nas 15 inéditas, o veredito ficou em 5/11 (antes 6/11).

## Limitações conhecidas

- O modelo ainda erra valores exatos (áreas em m², prazos) com frequência.
- A Lei 9.656/1998 e a Lei 12.401/2011 (bloco 4) não estão na base do RAG.
- As tabelas da RDC 50/2002 viram trechos quebrados no chunking, o que atrapalha as perguntas de dimensionamento.
