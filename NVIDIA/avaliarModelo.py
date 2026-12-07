# ==========================================
# Avaliação do modelo LoRA treinado (GPU NVIDIA/CUDA)
# - Amostra perguntas dos datasets de data/raw e compara com a resposta de referência
# - Faz perguntas novas (fora do dataset) com veredito esperado
# - Com --comparar, responde cada pergunta sem RAG e com o RAG da interface (rag_federal.py)
# Uso: python NVIDIA/avaliarModelo.py [--por-arquivo N] [--comparar]
# Relatórios: training/avaliacao_modelo.md (sem RAG) ou training/avaliacao_rag.md (--comparar)
# ==========================================

import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from rag_federal import BaseLegal, montar_prompt  # noqa: E402

PASTA_RAW = RAIZ / "data" / "raw"
CAMINHO_MODELO = RAIZ / "models" / "lora_model_saude"
MODELO_BASE = "meta-llama/Llama-3.2-3B"

POR_ARQUIVO = int(sys.argv[sys.argv.index("--por-arquivo") + 1]) if "--por-arquivo" in sys.argv else 15
COMPARAR = "--comparar" in sys.argv
SAIDA = RAIZ / "training" / ("avaliacao_rag" if COMPARAR else "avaliacao_modelo")
MODOS = ["sem_rag", "com_rag"] if COMPARAR else ["sem_rag"]
ROTULO = {"sem_rag": "Sem RAG", "com_rag": "Com RAG"}
LOTE = 8
MAX_NOVOS_TOKENS = 256
CITE = re.compile(r"\s*\[cite(?:_start|_end)?(?::[^\]]*)?\]")

# Perguntas fora do dataset. veredito: "conforme" / "inconforme" / None (resposta aberta)
PERGUNTAS_NOVAS = [
    ("Analise a conformidade da cobrança descrita.", "Trecho: 'A Secretaria Municipal instituiu taxa de R$ 20,00 por consulta médica realizada nas Unidades Básicas de Saúde.' | Base Legal: Lei 8.080/1990, Art. 43.", "inconforme"),
    ("Verifique a composição do Conselho Municipal de Saúde.", "Trecho: 'O Conselho Municipal de Saúde será composto por 50% de representantes dos usuários, 25% de trabalhadores da saúde e 25% de gestores e prestadores.' | Base Legal: Lei 8.142/1990, Art. 1º, § 4º.", "conforme"),
    ("Verifique a composição do Conselho Municipal de Saúde.", "Trecho: 'O Conselho Municipal de Saúde terá 30% de representantes dos usuários e 70% de gestores, prestadores e trabalhadores.' | Base Legal: Lei 8.142/1990, Art. 1º, § 4º.", "inconforme"),
    ("Avalie o percentual mínimo aplicado em ações e serviços públicos de saúde pelo estado.", "Trecho: 'O Estado aplicou em 2025 o equivalente a 9% da receita de impostos em ações e serviços públicos de saúde.' | Base Legal: Lei Complementar 141/2012, Art. 6º.", "inconforme"),
    ("Avalie o percentual mínimo aplicado em ações e serviços públicos de saúde pelo município.", "Trecho: 'O Município aplicou 16% da receita de impostos e transferências constitucionais em ações e serviços públicos de saúde.' | Base Legal: Lei Complementar 141/2012, Art. 7º.", "conforme"),
    ("Avalie o percentual mínimo aplicado em ações e serviços públicos de saúde pelo município.", "Trecho: 'O Município aplicou 12% da receita de impostos e transferências constitucionais em ações e serviços públicos de saúde.' | Base Legal: Lei Complementar 141/2012, Art. 7º.", "inconforme"),
    ("Verifique a periodicidade da Conferência de Saúde prevista no regimento.", "Trecho: 'A Conferência Municipal de Saúde reunir-se-á a cada quatro anos, com representação dos vários segmentos sociais.' | Base Legal: Lei 8.142/1990, Art. 1º, § 1º.", "conforme"),
    ("Analise a negativa de atendimento pela operadora.", "Trecho: 'A operadora negou atendimento de emergência a beneficiário com 72 horas de contrato, alegando carência.' | Base Legal: Lei 9.656/1998, Art. 12, V, 'c'.", "inconforme"),
    ("Verifique o prazo de carência para consultas e exames previsto no contrato.", "Trecho: 'O contrato fixa carência de 180 dias para consultas e exames eletivos.' | Base Legal: Lei 9.656/1998, Art. 12, V, 'b'.", "conforme"),
    ("Analise a destinação de recursos públicos descrita no plano.", "Trecho: 'O Município concederá auxílio financeiro de R$ 500 mil a hospital privado com fins lucrativos para reforma de sua ala particular.' | Base Legal: Constituição Federal, Art. 199, § 2º.", "inconforme"),
    ("Analise a contratação de serviços privados pelo SUS.", "Trecho: 'Diante da insuficiência da rede pública, o Município contratará leitos de hospital filantrópico mediante contrato de direito público, com preferência às entidades sem fins lucrativos.' | Base Legal: Lei 8.080/1990, Arts. 24 e 25.", "conforme"),
    ("Quais são os princípios do SUS previstos no Art. 7º da Lei 8.080/1990?", "", None),
    ("Qual lei dispõe sobre a participação da comunidade na gestão do SUS e sobre as transferências intergovernamentais de recursos?", "", None),
    ("O que é a Comissão Intergestores Tripartite (CIT)?", "", None),
    ("Qual é a finalidade da Agência Nacional de Vigilância Sanitária (Anvisa)?", "", None),
]


def normalizar(texto: str) -> list[str]:
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.findall(r"\w+", texto)


def f1_tokens(previsto: str, referencia: str) -> float:
    p, r = normalizar(previsto), normalizar(referencia)
    comuns = sum((Counter(p) & Counter(r)).values())
    if not p or not r or comuns == 0:
        return 0.0
    precisao, revocacao = comuns / len(p), comuns / len(r)
    return 2 * precisao * revocacao / (precisao + revocacao)


def veredito(texto: str) -> str | None:
    t = " ".join(normalizar(texto)[:40])
    pos_in = min([m.start() for m in re.finditer(r"\b(inconforme|nao conforme|irregular|ilegal|inconstitucional)\b", t)] or [10**9])
    pos_co = min([m.start() for m in re.finditer(r"\b(conforme|regular|valida|correta|adequada)\b", t)] or [10**9])
    if pos_in == pos_co == 10**9:
        return None
    return "inconforme" if pos_in <= pos_co else "conforme"


NORMA = re.compile(r"(?:lei(?: complementar)?|lc|decreto|portaria|rdc|resolu[cç][aã]o)[^0-9]{0,40}?(\d[\d.]*\s*/\s*\d{2,4})", re.I)
NUMERO = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(m²|m2|%|por cento|dias?|horas?|h\b|leitos?|anos?|meses|semanas?|minutos?|cm|metros?|m\b|vezes|poltronas?|salas?)",
    re.I,
)
UNIDADE = {"m2": "m²", "por cento": "%", "h": "hora", "metro": "m", "metros": "m"}


def normas_citadas(texto: str) -> set[str]:
    """Número da norma sem o ano: 'Lei 8.080/90' e 'Lei nº 8.080/1990' viram '8080'."""
    return {re.sub(r"[\s.]", "", m).split("/")[0] for m in NORMA.findall(texto)}


def numeros(texto: str) -> set[str]:
    """Valores com unidade (m², %, prazos, quantidades), normalizados: '6,0 m²' → '6 m²', '24h' → '24 hora'."""
    saida = set()
    for n, unidade in NUMERO.findall(texto):
        unidade = unidade.lower()
        unidade = UNIDADE.get(unidade, unidade.rstrip("s") if unidade not in ("m²", "%", "meses") else unidade)
        try:
            saida.add(f"{float(n.replace(',', '.')):g} {unidade}")
        except ValueError:
            pass
    return saida


def numeros_esperados(item: dict) -> set[str]:
    """Números da referência que não estão na pergunta (exclui nº de lei, ano, artigo citados)."""
    return numeros(item["referencia"]) - numeros(item["texto"]) if item["referencia"] else set()


def carregar_amostra() -> list[dict]:
    rng = random.Random(42)
    itens = []
    for arquivo in sorted(PASTA_RAW.glob("*.jsonl")):
        registros = []
        for linha in arquivo.read_text(encoding="utf-8").splitlines():
            linha = linha.strip()
            if linha and not linha.startswith("//"):
                registros.append(json.loads(linha))
        for r in rng.sample(registros, min(POR_ARQUIVO, len(registros))):
            ref = CITE.sub("", r["output"]).strip()
            itens.append({
                "origem": arquivo.stem,
                "instrucao": CITE.sub("", r["instruction"]).strip(),
                "entrada": CITE.sub("", r.get("input") or "").strip(),
                "referencia": ref,
                "veredito_esperado": veredito(ref) if "Base Legal" in (r.get("input") or "") else None,
            })
    for instrucao, entrada, esperado in PERGUNTAS_NOVAS:
        itens.append({"origem": "novas (fora do dataset)", "instrucao": instrucao, "entrada": entrada,
                      "referencia": None, "veredito_esperado": esperado})
    for it in itens:
        # Mesmo texto que o usuário digitaria na interface: pergunta + linha em branco + contexto/norma
        it["texto"] = it["instrucao"] + (f"\n\n{it['entrada']}" if it["entrada"] else "")
    return itens


def gerar(model, tokenizer, prompts: list[str]) -> list[str]:
    respostas = []
    for i in range(0, len(prompts), LOTE):
        entradas = tokenizer(prompts[i:i + LOTE], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            saidas = model.generate(**entradas, max_new_tokens=MAX_NOVOS_TOKENS, do_sample=False,
                                    repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id)
        for saida in saidas[:, entradas["input_ids"].shape[1]:]:
            respostas.append(tokenizer.decode(saida, skip_special_tokens=True).split("### Pergunta")[0].strip())
        print(f"  {min(i + LOTE, len(prompts))}/{len(prompts)} respondidas", flush=True)
    return respostas


def avaliar(it: dict, gerado: str) -> dict:
    esperados = numeros_esperados(it)
    conhecidas = normas_citadas(it["texto"] + " " + (it["referencia"] or ""))
    return {
        "gerado": gerado,
        "veredito_gerado": veredito(gerado),
        "f1": f1_tokens(gerado, it["referencia"]) if it["referencia"] else None,
        "numeros_corretos": len(esperados & numeros(gerado)) / len(esperados) if esperados else None,
        "normas_extras": sorted(normas_citadas(gerado) - conhecidas),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Nenhuma GPU CUDA detectada.")

    itens = carregar_amostra()
    print(f"{len(itens)} perguntas ({POR_ARQUIVO} por arquivo + {len(PERGUNTAS_NOVAS)} novas) | modos: {', '.join(MODOS)}")

    tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELO_BASE, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, str(CAMINHO_MODELO))
    model.eval()

    tempos = {}
    if COMPARAR:
        print("Carregando a base legal do RAG...")
        base = BaseLegal()
        base.carregar()
        inicio = time.time()
        for it in itens:
            it["trechos"] = base.buscar(it["texto"])
        tempos["busca"] = time.time() - inicio

    for modo in MODOS:
        print(f"\n== {ROTULO[modo]} ==")
        prompts = [montar_prompt(it["texto"], it.get("trechos") if modo == "com_rag" else None) for it in itens]
        inicio = time.time()
        for it, gerado in zip(itens, gerar(model, tokenizer, prompts)):
            it[modo] = avaliar(it, gerado)
        tempos[modo] = time.time() - inicio

    gerar_relatorio(itens, tempos)


def media(valores: list[float]) -> str:
    return f"{sum(valores) / len(valores):.2f}" if valores else "—"


def resumo_modo(grupo: list[dict], modo: str) -> list[str]:
    f1s = [g[modo]["f1"] for g in grupo if g[modo]["f1"] is not None]
    nums = [g[modo]["numeros_corretos"] for g in grupo if g[modo]["numeros_corretos"] is not None]
    com_v = [g for g in grupo if g["veredito_esperado"]]
    acertos = sum(g[modo]["veredito_gerado"] == g["veredito_esperado"] for g in com_v)
    extras = sum(bool(g[modo]["normas_extras"]) for g in grupo)
    return [media(f1s), f"{media(nums)} ({len(nums)})" if nums else "—",
            f"{acertos}/{len(com_v)}" if com_v else "—", f"{extras}/{len(grupo)}"]


def gerar_relatorio(itens: list[dict], tempos: dict) -> None:
    grupos: dict[str, list[dict]] = {}
    for it in itens:
        grupos.setdefault(it["origem"], []).append(it)
    grupos["TOTAL"] = itens

    linhas = ["# Avaliação do modelo `lora_model_saude`" + (" — sem RAG × com RAG" if COMPARAR else ""), "",
              f"- Modelo base: `{MODELO_BASE}` + LoRA em `models/lora_model_saude`",
              f"- Perguntas: {len(itens)} | Geração gulosa em lotes de {LOTE}, até {MAX_NOVOS_TOKENS} tokens",
              "- Tempo: " + " | ".join(f"{ROTULO.get(k, 'Busca RAG')}: {v:.0f} s ({v / len(itens):.1f} s/pergunta)" for k, v in tempos.items()),
              "- **F1**: sobreposição de palavras com a resposta de referência (0 a 1).",
              "- **Números**: fração dos valores da referência (m², %, prazos, quantidades) que aparecem na resposta; entre parênteses, quantas perguntas têm números.",
              "- **Veredito**: acerto de conforme/inconforme (só perguntas de auditoria).",
              "- **Normas extras**: respostas que citam leis/portarias fora da pergunta e da referência (possível invenção).",
              "", "## Resumo", ""]
    cab = ["F1", "Números", "Veredito", "Normas extras"]
    linhas.append("| Origem | Perguntas | " + " | ".join(f"{c} ({ROTULO[m]})" for c in cab for m in MODOS) + " |")
    linhas.append("|---|---|" + "---|" * (len(cab) * len(MODOS)))
    for origem, grupo in grupos.items():
        por_modo = {m: resumo_modo(grupo, m) for m in MODOS}
        celulas = [por_modo[m][k] for k in range(len(cab)) for m in MODOS]
        nome = f"**{origem}**" if origem == "TOTAL" else origem
        linhas.append(f"| {nome} | {len(grupo)} | " + " | ".join(celulas) + " |")
    del grupos["TOTAL"]

    if COMPARAR:
        melhorou = sum(1 for it in itens if (it["com_rag"]["f1"] or 0) > (it["sem_rag"]["f1"] or 0) + 0.05)
        piorou = sum(1 for it in itens if (it["com_rag"]["f1"] or 0) < (it["sem_rag"]["f1"] or 0) - 0.05)
        linhas += ["", f"**F1 por pergunta (diferença > 0,05):** melhorou em {melhorou}, piorou em {piorou}, "
                       f"empate em {len(itens) - melhorou - piorou}."]
    linhas.append("")

    for origem, grupo in grupos.items():
        linhas += [f"## {origem}", ""]
        for n, it in enumerate(grupo, 1):
            linhas += [f"### {n}.", "", f"**Pergunta:** {it['instrucao']}"]
            if it["entrada"]:
                linhas.append(f"\n> {it['entrada']}")
            if it["referencia"]:
                linhas.append(f"\n**Referência:** {it['referencia']}")
            for modo in MODOS:
                r = it[modo]
                marcas = []
                if it["veredito_esperado"]:
                    marcas.append("✅ veredito" if r["veredito_gerado"] == it["veredito_esperado"] else f"❌ veredito ({r['veredito_gerado']})")
                if r["f1"] is not None:
                    marcas.append(f"F1 {r['f1']:.2f}")
                if r["numeros_corretos"] is not None:
                    marcas.append(f"números {r['numeros_corretos']:.0%}")
                if r["normas_extras"]:
                    marcas.append(f"⚠️ normas extras: {', '.join(r['normas_extras'])}")
                linhas.append(f"\n**{ROTULO[modo]}** ({' · '.join(marcas) or '—'}): {r['gerado']}")
            if COMPARAR and it.get("trechos"):
                fontes = "; ".join(t.split("\n", 1)[0][:80] for t in it["trechos"])
                linhas.append(f"\n<sub>Trechos recuperados: {fontes}</sub>")
            linhas.append("")

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.with_suffix(".md").write_text("\n".join(linhas), encoding="utf-8")
    SAIDA.with_suffix(".json").write_text(json.dumps(itens, ensure_ascii=False, indent=2), encoding="utf-8")
    fim_resumo = next(i for i, l in enumerate(linhas) if l.startswith("## ") and l != "## Resumo")
    print("\n".join(linhas[:fim_resumo]))
    print(f"\nRelatório: {SAIDA.with_suffix('.md')}")


if __name__ == "__main__":
    main()
