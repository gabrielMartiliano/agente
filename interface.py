import glob
import json
import logging
import math
import os
import re
import sqlite3
import time
import unicodedata
from collections import Counter

import chromadb
import streamlit as st
import torch
from peft import PeftModel
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from indexador_rag import criar_chunks, separar_frontmatter

DIRETORIO_SCRIPT = os.path.dirname(os.path.abspath(__file__))
MODELO_BASE_ID = "meta-llama/Llama-3.2-3B"
CAMINHO_LORA = os.path.join(DIRETORIO_SCRIPT, "models", "lora_model_saude")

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


class BaseLegal:
    """Busca vetorial + rerank multilíngue sobre as normas federais de saúde."""

    def carregar(self):
        # Busca roda na CPU: a VRAM de 8 GB fica inteira para o LLaMA (a GPU cheia deixa a geração lenta)
        self.encoder = SentenceTransformer(MODELO_EMBEDDING, device="cpu")
        self.reranker = CrossEncoder(MODELO_RERANK, device="cpu")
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
        self.textos += dados["documents"]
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

        self.embeddings = torch.nn.functional.normalize(torch.cat(embeddings), dim=1)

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


# =========================================================================================
# 🧠 PARTE 1: INTELIGÊNCIA ARTIFICIAL (LLaMA base + LoRA treinado, na GPU NVIDIA)
# =========================================================================================
class MotorIA:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.base_legal = BaseLegal()
        self.pronto = False

    def carregar_motores(self):
        """Carrega o modelo base + pesos LoRA (models/lora_model_saude) na VRAM da GPU."""
        if not torch.cuda.is_available():
            raise RuntimeError("Nenhuma GPU CUDA detectada. Use o ambiente .venv_nvidia com PyTorch CUDA.")
        if not os.path.isdir(CAMINHO_LORA):
            raise FileNotFoundError(f"Modelo treinado não encontrado em {CAMINHO_LORA}. Rode NVIDIA/indexNvidia.py.")

        self.tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE_ID)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        modelo = AutoModelForCausalLM.from_pretrained(
            MODELO_BASE_ID,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        self.model = PeftModel.from_pretrained(modelo, CAMINHO_LORA)
        self.model.eval()
        self.base_legal.carregar()
        self.pronto = True

    def analisar_texto(self, texto_usuario):
        """Gera a resposta no mesmo formato usado no treino (### Pergunta / ### Resposta)."""
        if not self.pronto:
            return "Erro: A Inteligência Artificial ainda não foi carregada."

        trechos = self.base_legal.buscar(texto_usuario)
        contexto = "\n\n".join(f"- {t}" for t in trechos)
        prompt = f"### Pergunta: {texto_usuario}\n\nTrechos da legislação:\n{contexto}\n\n### Resposta:"

        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=400,
                do_sample=False,
                repetition_penalty=1.1,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                stop_strings=["### Pergunta"],
                tokenizer=self.tokenizer,
            )

        gerado = outputs[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gerado, skip_special_tokens=True).split("### Pergunta")[0].strip()


# =========================================================================================
# INTERFACE WEB
# =========================================================================================
st.set_page_config(
    page_title="Agente Auditor do SUS",
    layout="centered",
)

@st.cache_resource
def obter_motor():
    """Uma única instância na GPU, compartilhada entre recarregamentos da página."""
    return MotorIA()


st.session_state.setdefault("ia", obter_motor())
st.session_state.setdefault(
    "messages",
    [
        {
            "role": "assistant",
            "content": (
                "Olá! Sou o Agente Auditor do SUS. Depois de preparar a IA, "
                "você pode fazer uma pergunta sobre a legislação disponível "
                "ou enviar o texto de um ato administrativo para análise."
            ),
        }
    ],
)
st.session_state.setdefault("load_error", None)
st.session_state.setdefault("analysis_error", None)
ia = st.session_state["ia"]

with st.sidebar:
    st.markdown("## Agente Auditor")
    st.caption("Análise de conformidade na legislação do SUS")
    st.divider()

    if ia.pronto:
        st.success("Assistente pronto")
        st.caption("Modelo e base jurídica carregados nesta sessão.")
    else:
        st.info("Assistente ainda não iniciado")
        if st.button("Preparar assistente", type="primary", use_container_width=True):
            st.session_state["load_error"] = None
            try:
                with st.spinner("Carregando o modelo e a base jurídica..."):
                    ia.carregar_motores()
            except Exception as erro:
                logging.exception("Falha ao carregar o assistente")
                st.session_state["load_error"] = str(erro)
            st.rerun()

    if st.session_state["load_error"]:
        st.error(f"Não foi possível iniciar o assistente: {st.session_state['load_error']}")

    st.divider()
    st.markdown("**Como usar**")
    st.markdown(
        "1. Prepare o assistente.\n"
        "2. Faça uma pergunta ou envie um plano de ação.\n"
        "3. Envie e acompanhe a resposta aqui."
    )

    if st.button("Nova conversa", use_container_width=True):
        st.session_state["analysis_error"] = None
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Faça uma pergunta ou envie um plano de ação para começar."
                ),
            }
        ]
        st.rerun()

st.title("Auditoria de conformidade do SUS")
st.caption("Consulte a base jurídica ou peça a análise de um ato administrativo.")

if not ia.pronto:
    st.warning("Prepare o assistente no menu à esquerda para começar a conversa.")

for mensagem in st.session_state["messages"]:
    avatar = (
        ":material/description:"
        if mensagem["role"] == "assistant"
        else ":material/person:"
    )
    with st.chat_message(mensagem["role"], avatar=avatar):
        st.markdown(mensagem["content"])
        if "tempo" in mensagem:
            st.caption(f"Pensou por {mensagem['tempo']:.1f} s")

if st.session_state["analysis_error"]:
    st.error(f"Não foi possível concluir a análise: {st.session_state['analysis_error']}")

texto_usuario = st.chat_input(
    "Escreva sua pergunta ou cole o documento...",
    disabled=not ia.pronto,
)

if texto_usuario:
    st.session_state["analysis_error"] = None
    st.session_state["messages"].append(
        {"role": "user", "content": texto_usuario}
    )
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(texto_usuario)

    try:
        with st.chat_message("assistant", avatar=":material/description:"):
            inicio = time.perf_counter()
            with st.spinner("Consultando a base e preparando a resposta..."):
                resposta = ia.analisar_texto(texto_usuario)
            tempo = time.perf_counter() - inicio
            st.markdown(resposta)
            st.caption(f"Pensou por {tempo:.1f} s")
        st.session_state["messages"].append(
            {"role": "assistant", "content": resposta, "tempo": tempo}
        )
    except Exception as erro:
        logging.exception("Falha ao analisar a mensagem")
        st.session_state["analysis_error"] = str(erro)
        st.error(f"Não foi possível concluir a análise: {erro}")
