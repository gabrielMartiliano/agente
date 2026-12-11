import logging
import os
import time

import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_federal import BaseLegal, montar_prompt

DIRETORIO_SCRIPT = os.path.dirname(os.path.abspath(__file__))
MODELO_BASE_ID = "meta-llama/Llama-3.2-3B"
CAMINHO_LORA = os.path.join(DIRETORIO_SCRIPT, "models", "lora_model_saude")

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

        prompt = montar_prompt(texto_usuario, self.base_legal.buscar(texto_usuario))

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
