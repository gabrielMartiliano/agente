# ==========================================
# RAG das normas federais de saúde (usado por interface.py e NVIDIA/avaliarModelo.py)
# ==========================================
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

DIRETORIO_SCRIPT = os.path.dirname(os.path.abspath(__file__))

# RAG: apenas as normas federais de saúde do chroma_db_sus (caminhos federais/...; geradas por
# scripts/importar_normas_oficiais.py e indexadas com indexador_rag.py --base data/normas_federais_saude)
CAMINHO_CHROMA = os.path.join(DIRETORIO_SCRIPT, "chroma_db_sus")
NOME_COLECAO = "base_juridica_sus"
MODELO_EMBEDDING = "all-MiniLM-L6-v2"
MODELO_RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # multilíngue (português)
TRECHOS_CONTEXTO = 5
CANDIDATOS_RERANK = 40
PESO_PAR = 2  # bônus por par de palavras da pergunta presente no trecho
K_RRF = 10  # constante da fusão por posição (reciprocal rank fusion)

# Reconhece a norma citada na pergunta para restringir a busca a ela
NORMAS_CITADAS = {
    "constituicao": r"Constitui[çc][ãa]o|\bCF\b",
    "lei-8080-1990": r"8\.?080",
    "lei-8142-1990": r"8\.?142",
    "lei-complementar-141-2012": r"\b141/2012|Complementar\D{0,6}141\b",
    "decreto-7508-2011": r"7\.?508",
    "lei-6437-1977": r"6\.?437",
    "lei-9656-1998": r"9\.?656",
    "lei-12401-2011": r"12\.?401",
    # A RDC 50/2002 também é citada pelo nome do regulamento (ex.: "Norma de Infraestrutura Física de EAS")
    "rdc-50-2002": r"RDC\D{0,12}0?50\b|Projetos? F[íi]sicos?|Infraestrutura F[íi]sica|Programa[çc][ãa]o F[íi]sica"
    r"|Atividades em Estabelecimentos Assistenciais|Instala[çc][õo]es Prediais|Arquitetura em (?:Sa[úu]de|EAS)",
    "rdc-44-2009": r"RDC\D{0,12}0?44\b",
    "rdc-216-2004": r"RDC\D{0,12}216\b",
    "rdc-406-2020": r"RDC\D{0,12}406\b|Farmacovigil[âa]ncia",
    "portaria-consolidacao-2-2017": r"Consolida[çc][ãa]o\D{0,15}2\b|GM/MS\D{0,6}2/2017",
    "portaria-consolidacao-4-2017": r"Consolida[çc][ãa]o\D{0,15}4\b|GM/MS\D{0,6}4/2017",
}


def _palavras(texto):
    sem_acento = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return [p for p in re.findall(r"[a-z0-9]+", sem_acento) if len(p) >= 3 or p.isdigit()]


def _pares(palavras):
    """Pares de palavras vizinhas ('triagem clinica'), para favorecer o nome exato do ambiente/doença."""
    return {f"{a} {b}" for a, b in zip(palavras, palavras[1:])}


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

        # Normas federais do chroma_db_sus (ignora as milhões de normas estaduais/municipais)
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

        self.embeddings = torch.nn.functional.normalize(torch.cat(embeddings), dim=1).to(dispositivo)

        # Índice lexical (palavras sem acento + IDF) para pré-filtrar trechos em português
        self.palavras = [set(_palavras(t)) for t in self.textos]
        frequencia = Counter(p for conjunto in self.palavras for p in conjunto)
        self.idf = {p: math.log(len(self.textos) / f) for p, f in frequencia.items()}
        self.pares = [_pares(_palavras(t)) for t in self.textos]

    def buscar(self, pergunta):
        consulta = self.encoder.encode([pergunta], convert_to_tensor=True).float()
        scores = (self.embeddings @ torch.nn.functional.normalize(consulta, dim=1).T).squeeze(1)

        citadas = [chave for chave, padrao in NORMAS_CITADAS.items() if re.search(padrao, pergunta, re.IGNORECASE)]
        universo = [i for i, f in enumerate(self.fontes) if any(c in f for c in citadas)] or range(len(self.textos))

        # Candidatos = melhores por palavra-chave (com e sem bônus de pares de palavras) + melhores por
        # similaridade vetorial, dentro da norma citada
        palavras_pergunta = _palavras(pergunta)
        termos, pares = set(palavras_pergunta), _pares(palavras_pergunta)

        def nota_lexical(i, com_pares):
            nota = sum(self.idf.get(p, 0) for p in termos & self.palavras[i])
            return nota + PESO_PAR * len(pares & self.pares[i]) if com_pares else nota

        lexical = sorted(universo, key=lambda i: -nota_lexical(i, False))
        lexical_pares = sorted(universo, key=lambda i: -nota_lexical(i, True))
        indices = torch.tensor(list(universo), device=scores.device)
        vetorial = indices[scores[indices].topk(min(CANDIDATOS_RERANK, len(indices))).indices].tolist()
        candidatos = list(dict.fromkeys(lexical[:CANDIDATOS_RERANK] + lexical_pares[:CANDIDATOS_RERANK] + vetorial))

        # Ordem final: fusão (RRF) do rerank com o ranking lexical com pares. O rerank sozinho confunde
        # linhas de tabela parecidas (ex.: "triagem hematológica" × "triagem clínica" na RDC 50/2002).
        notas = self.reranker.predict([(pergunta, self.textos[i]) for i in candidatos], batch_size=32)
        pos_rerank = {i: k for k, (_, i) in enumerate(sorted(zip(notas, candidatos), reverse=True))}
        pos_lexical = {i: k for k, i in enumerate(lexical_pares)}
        fusao = sorted(candidatos, key=lambda i: -(1 / (K_RRF + pos_rerank[i]) + 1 / (K_RRF + pos_lexical[i])))
        return [self.textos[i] for i in fusao[:TRECHOS_CONTEXTO]]


def montar_prompt(texto_usuario, trechos=None):
    """Formato do treino (### Pergunta / ### Resposta), com os trechos recuperados quando houver."""
    prompt = f"### Pergunta: {texto_usuario}"
    if trechos:
        prompt += "\n\nTrechos da legislação:\n" + "\n\n".join(f"- {t}" for t in trechos)
    return prompt + "\n\n### Resposta:"
