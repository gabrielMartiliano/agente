# ==========================================
# RAG das normas federais de saúde (usado por interface.py e NVIDIA/avaliarModelo.py)
# ==========================================
import glob
import json
import math
import os
import re
import sqlite3
import unicodedata
from collections import Counter

import chromadb
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from indexador_rag import criar_chunks, separar_frontmatter

DIRETORIO_SCRIPT = os.path.dirname(os.path.abspath(__file__))

# RAG: apenas normas federais (chroma_db_sus) + normas de vigilância usadas no treino (data/OK_*.md)
CAMINHO_CHROMA = os.path.join(DIRETORIO_SCRIPT, "chroma_db_sus")
NOME_COLECAO = "base_juridica_sus"
MODELO_EMBEDDING = "all-MiniLM-L6-v2"
MODELO_RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # multilíngue (português)
TRECHOS_CONTEXTO = 3
CANDIDATOS_RERANK = 40

# Reconhece a norma citada na pergunta para restringir a busca a ela
NORMAS_CITADAS = {
    "RDC_050_2002": r"RDC\D{0,12}0?50\b",
    "RDC_044_2009": r"RDC\D{0,12}0?44\b",
    "RDC_216_2004": r"RDC\D{0,12}216\b",
    "RDC_406_2020": r"RDC\D{0,12}406\b",
    "RDC_665_2022": r"RDC\D{0,12}665\b",
    "LEI_6437_1977": r"6\.?437",
    "GM_MS_04_2017": r"Consolida[çc][ãa]o\D{0,15}4\b|GM/MS\D{0,6}4/2017",
    "GM_MS_02_2017": r"Consolida[çc][ãa]o\D{0,15}2\b|GM/MS\D{0,6}2/2017",
    "lei-8080-1990": r"8\.?080",
    "lei-8142-1990": r"8\.?142",
    "lei-complementar-141-2012": r"\b141/2012|Complementar\D{0,6}141\b",
    "decreto-7508-2011": r"7\.?508",
    "constituicao": r"Constitui[çc][ãa]o|\bCF\b",
}


def _palavras(texto):
    sem_acento = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return [p for p in re.findall(r"[a-z0-9]+", sem_acento) if len(p) >= 3 or p.isdigit()]


def _compactar(documento):
    """Trecho do Chroma sem o cabeçalho de metadados: 'Norma: <título>' + texto do dispositivo."""
    titulo = documento.split("\n", 1)[0]
    _, _, texto = documento.partition("Texto do dispositivo:")
    return f"{titulo}\n{texto.strip()}" if texto else documento


class BaseLegal:
    """Busca vetorial + rerank multilíngue sobre as normas federais de saúde."""

    def carregar(self, dispositivo="cpu"):
        # Padrão CPU: com o LLaMA carregado, a VRAM de 8 GB fica inteira para ele (GPU cheia deixa a geração lenta).
        # "cuda" acelera a busca em lote quando o LLaMA não está na GPU (ex.: montar_dataset.py --rag).
        self.encoder = SentenceTransformer(MODELO_EMBEDDING, device=dispositivo)
        self.reranker = CrossEncoder(MODELO_RERANK, device=dispositivo)
        self.textos, self.fontes, embeddings = [], [], []

        # 1) Normas federais já indexadas no chroma_db_sus (ignora as milhões de normas estaduais/municipais)
        manifesto = sqlite3.connect(os.path.join(CAMINHO_CHROMA, "indexador_manifesto.sqlite3"))
        ids = [
            i
            for (ids_json,) in manifesto.execute(
                "SELECT ids_json FROM arquivos WHERE caminho_relativo LIKE 'federais/%' OR caminho_relativo = 'constituicao.md'"
            )
            for i in json.loads(ids_json)
        ]
        manifesto.close()
        colecao = chromadb.PersistentClient(path=CAMINHO_CHROMA).get_collection(NOME_COLECAO)
        dados = colecao.get(ids=ids, include=["documents", "metadatas", "embeddings"])
        self.textos += [_compactar(d) for d in dados["documents"]]
        self.fontes += [md["fonte"] for md in dados["metadatas"]]
        embeddings.append(torch.tensor(dados["embeddings"], dtype=torch.float32))

        # 2) Normas de vigilância sanitária usadas no dataset de treino (data/OK_*.md)
        novos = []
        for caminho in sorted(glob.glob(os.path.join(DIRETORIO_SCRIPT, "data", "OK*.md"))):
            with open(caminho, encoding="utf-8", errors="ignore") as f:
                _, corpo = separar_frontmatter(f.read())
            fonte = os.path.basename(caminho)
            titulo = fonte.removesuffix(".md").replace("OK-", "").replace("OK_", "").replace("_", " ")
            for _, trecho, _ in criar_chunks(corpo):
                novos.append(f"Norma: {titulo}\n{trecho}")
                self.fontes.append(fonte)
        self.textos += novos
        embeddings.append(self.encoder.encode(novos, convert_to_tensor=True, batch_size=256).float().cpu())

        self.embeddings = torch.nn.functional.normalize(torch.cat(embeddings), dim=1).to(dispositivo)

        # Índice lexical (palavras sem acento + IDF) para pré-filtrar trechos em português
        self.palavras = [set(_palavras(t)) for t in self.textos]
        frequencia = Counter(p for conjunto in self.palavras for p in conjunto)
        self.idf = {p: math.log(len(self.textos) / f) for p, f in frequencia.items()}

    def buscar(self, pergunta):
        consulta = self.encoder.encode([pergunta], convert_to_tensor=True).float()
        scores = (self.embeddings @ torch.nn.functional.normalize(consulta, dim=1).T).squeeze(1)

        citadas = [chave for chave, padrao in NORMAS_CITADAS.items() if re.search(padrao, pergunta, re.IGNORECASE)]
        universo = [i for i, f in enumerate(self.fontes) if any(c in f for c in citadas)] or range(len(self.textos))

        # Candidatos = melhores por palavra-chave + melhores por similaridade vetorial (dentro da norma citada)
        termos = set(_palavras(pergunta))
        lexical = sorted(universo, key=lambda i: -sum(self.idf.get(p, 0) for p in termos & self.palavras[i]))
        indices = torch.tensor(list(universo), device=scores.device)
        vetorial = indices[scores[indices].topk(min(CANDIDATOS_RERANK, len(indices))).indices].tolist()
        candidatos = list(dict.fromkeys(lexical[:CANDIDATOS_RERANK] + vetorial))

        notas = self.reranker.predict([(pergunta, self.textos[i]) for i in candidatos], batch_size=32)
        melhores = sorted(zip(notas, candidatos), reverse=True)[:TRECHOS_CONTEXTO]
        return [self.textos[i] for _, i in melhores]


def montar_prompt(texto_usuario, trechos=None):
    """Formato do treino (### Pergunta / ### Resposta), com os trechos recuperados quando houver."""
    prompt = f"### Pergunta: {texto_usuario}"
    if trechos:
        prompt += "\n\nTrechos da legislação:\n" + "\n\n".join(f"- {t}" for t in trechos)
    return prompt + "\n\n### Resposta:"
