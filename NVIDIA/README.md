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
  pip install -r requirements.txt streamlit chromadb sentence-transformers pyyaml pypdf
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

- Consulta só as normas federais do `chroma_db_sus/` (caminhos `constituicao.md` e `federais/...`, ~19 mil trechos). As normas estaduais e municipais do Chroma ficam de fora.
- Se a pergunta cita uma norma (ex.: "RDC nº 50/2002"), a busca fica restrita a ela.
- Candidatos por palavra-chave + similaridade vetorial (`all-MiniLM-L6-v2`), reordenados pelo cross-encoder multilíngue `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Os 3 melhores trechos vão no prompt, sem o cabeçalho de metadados do Chroma.
- Na interface, a busca roda na CPU para deixar a VRAM inteira para o LLaMA.

### Normas federais de saúde no Chroma

`scripts/importar_normas_oficiais.py` converte os textos oficiais (Planalto e BVS/Ministério da Saúde) para o formato do `indexador_rag.py`, em `data/normas_federais_saude/federais/saude/`:

| Norma | Fonte |
|---|---|
| Lei 6.437/1977, Lei 9.656/1998, Lei 12.401/2011 | Planalto |
| RDC 50/2002, RDC 44/2009, RDC 216/2004 | BVS |
| RDC 406/2020 | BVS (PDF) |
| Portarias de Consolidação GM/MS 2/2017 e 4/2017 | BVS |

- Texto tachado (revogado) é descartado.
- Tabelas viram frases com o nome da coluna de cada valor, ex.: "Sala de imunização: … DIMENSÃO (min.): 6,0 m²" e "Febre Amarela: … Imediata (até 24 horas) para: MS, SES, SMS".
- Os anexos das portarias de consolidação ficam rotulados em cada trecho.

Os `.md` gerados estão versionados. Para indexá-los numa `chroma_db_sus` existente (faça backup antes; ~5 min, só toca nesses arquivos):

```bash
python indexador_rag.py --base data/normas_federais_saude
```

Para regenerar os `.md` a partir das fontes: `python scripts/importar_normas_oficiais.py` (requer `pypdf` para a RDC 406/2020). A RDC 665/2022 não tem texto oficial disponível e ficou de fora.

## Resultados (253 perguntas, RTX 4070 Laptop)

| | Treino sem trechos, com RAG | Treino `--rag` (só 5 normas no RAG), com RAG | Treino `--rag` (14 normas no RAG), sem RAG | **Treino `--rag` (14 normas no RAG), com RAG** |
|---|---|---|---|---|
| F1 | 0,42 | 0,50 | 0,43 | **0,51** |
| Números certos (30 perguntas) | 28% | 31% | 30% | **44%** |
| Veredito (188 perguntas) | 157 | 164 | 167 | **167** |
| Respostas com normas extras | 27 | 3 | 4 | **3** |

Com as normas de vigilância sanitária no RAG, os números certos em `03_vigilancia_sanitaria` subiram de 48% para 73%. Tempo médio por pergunta com RAG: ~1 s de busca + ~1 s de geração em lote (na interface, ~5 s por resposta).

238 das 253 perguntas vêm do próprio dataset de treino, o que favorece o modelo treinado com `--rag`. Nas 15 inéditas, o veredito ficou em 5/11.

## Limitações conhecidas

- O modelo ainda erra valores exatos (áreas em m², prazos) com frequência.
- A RDC 665/2022 não está na base do RAG.
