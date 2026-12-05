import logging
import os

import streamlit as st
import torch

# =========================================================================================
# PARTE 1: MOTOR DE ANALISE
# =========================================================================================
class MotorIA:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.encoder_rag = None
        self.collection = None
        self.pronto = False

    def carregar_motores(self):
        """Carrega o banco de leis e o modelo LLaMA na memória RAM."""
        import chromadb
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        diretorio_script = os.path.dirname(os.path.abspath(__file__))
        caminho_chroma = os.path.join(diretorio_script, "chroma_db_sus")
        modelo_base_id = "meta-llama/Llama-3.2-3B-Instruct"

        # 1. Conecta ao Banco Vetorial Local (ChromaDB)
        client_chroma = chromadb.PersistentClient(path=caminho_chroma)
        self.collection = client_chroma.get_or_create_collection(name="base_juridica_sus")
        
        # 2. Carrega o modelo de buscas semânticas (RAG)
        self.encoder_rag = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

        # 3. Carrega o modelo de linguagem (LLaMA)
        self.tokenizer = AutoTokenizer.from_pretrained(modelo_base_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            modelo_base_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.pronto = True

    def analisar_texto(self, texto_usuario):
        """Analisa dinamicamente o que o usuário digitou e gera a resposta adequada."""
        if not self.pronto:
            return "Erro: A Inteligência Artificial ainda não foi carregada."

        # 1. Busca no RAG baseada no que o USUÁRIO digitou (Busca Dinâmica)
        query_embedding = self.encoder_rag.encode([texto_usuario]).tolist()
        resultados = self.collection.query(query_embeddings=query_embedding, n_results=3)

        contexto_legal_recuperado = ""
        if resultados and resultados.get("documents") and len(resultados["documents"][0]) > 0:
            for i, doc in enumerate(resultados["documents"][0]):
                fonte = resultados["metadatas"][0][i].get("fonte", "Base de Leis")
                contexto_legal_recuperado += f"\n--- Trecho Legal ({fonte}) ---\n{doc}\n"

        # 2. Prompt Inteligente: Sabe diferenciar um "Oi" de uma "Portaria"
        system_prompt = (
            "Você é o 'Agente Auditor do SUS', um especialista rigoroso na legislação de saúde pública do Brasil (Constituição, Lei 8.080, etc). "
            "Você deve seguir estas 3 regras INCONDICIONALMENTE:\n\n"
            "REGRA 1 - SAUDAÇÕES: Se o usuário enviar apenas 'oi', 'olá', 'quem é você', apresente-se educadamente e pare por aí.\n\n"
            "REGRA 2 - PERGUNTAS DIRETAS: Se o usuário fizer uma pergunta (ex: 'Existe lei para X?'), responda diretamente BASEANDO-SE EXCLUSIVAMENTE no [CONTEXTO JURÍDICO] fornecido. NUNCA invente nomes de leis, números ou artigos. Se o contexto estiver vazio ou não responder à pergunta, diga: 'Não encontrei essa informação na minha base de leis local.' Não use o formato de Veredito para perguntas.\n\n"
            "REGRA 3 - AUDITORIA DE DOCUMENTOS: Apenas se o usuário enviar uma Portaria, Decreto, ou ato administrativo para análise, emita um Parecer Técnico estruturado com: 1. Veredito (Conforme/Inconforme), 2. Fundamentação Legal e 3. Recomendação."
        )

        user_content = (
            f"[CONTEXTO JURÍDICO RECUPERADO DA BASE DE LEIS (SUS / TO)]\n"
            f"{contexto_legal_recuperado}\n\n"
            f"[MENSAGEM OU DOCUMENTO DO USUÁRIO]\n"
            f"{texto_usuario}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        prompt_formatado = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # 3. Geração da Resposta pelo LLaMA
        inputs = self.tokenizer(prompt_formatado, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=400,
                do_sample=False,
                repetition_penalty=1.15,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        resposta_completa = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        resposta_final = resposta_completa.split("assistant")[-1].strip()
        
        return resposta_final


# =========================================================================================
# INTERFACE WEB
# =========================================================================================
st.set_page_config(
    page_title="Agente Auditor do SUS",
    layout="centered",
)

st.session_state.setdefault("ia", MotorIA())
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
            with st.spinner("Consultando a base e preparando a resposta..."):
                resposta = ia.analisar_texto(texto_usuario)
            st.markdown(resposta)
        st.session_state["messages"].append(
            {"role": "assistant", "content": resposta}
        )
    except Exception as erro:
        logging.exception("Falha ao analisar a mensagem")
        st.session_state["analysis_error"] = str(erro)
        st.error(f"Não foi possível concluir a análise: {erro}")
