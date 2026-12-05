# ==========================================
# Avaliação do modelo LoRA treinado (GPU NVIDIA/CUDA)
# - Amostra perguntas dos datasets de data/raw e compara com a resposta de referência
# - Faz perguntas novas (fora do dataset) com veredito esperado
# - Gera relatório em training/avaliacao_modelo.md
# Uso: python NVIDIA/avaliarModelo.py [--por-arquivo N]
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
PASTA_RAW = RAIZ / "data" / "raw"
CAMINHO_MODELO = RAIZ / "models" / "lora_model_saude"
SAIDA_MD = RAIZ / "training" / "avaliacao_modelo.md"
SAIDA_JSON = RAIZ / "training" / "avaliacao_modelo.json"
MODELO_BASE = "meta-llama/Llama-3.2-3B"

POR_ARQUIVO = int(sys.argv[sys.argv.index("--por-arquivo") + 1]) if "--por-arquivo" in sys.argv else 15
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


def normas_citadas(texto: str) -> set[str]:
    return {re.sub(r"[\s.]", "", m) for m in NORMA.findall(texto)}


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
    return itens


def montar_prompt(item: dict) -> str:
    pergunta = f"### Pergunta: {item['instrucao']}"
    if item["entrada"]:
        pergunta += f"\n\n{item['entrada']}"
    return f"{pergunta}\n\n### Resposta:"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Nenhuma GPU CUDA detectada.")

    itens = carregar_amostra()
    print(f"{len(itens)} perguntas ({POR_ARQUIVO} por arquivo + {len(PERGUNTAS_NOVAS)} novas)")

    tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELO_BASE, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, str(CAMINHO_MODELO))
    model.eval()

    inicio = time.time()
    for i in range(0, len(itens), LOTE):
        lote = itens[i:i + LOTE]
        prompts = [montar_prompt(it) for it in lote]
        entradas = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            saidas = model.generate(**entradas, max_new_tokens=MAX_NOVOS_TOKENS, do_sample=False,
                                    repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id)
        for it, saida in zip(lote, saidas[:, entradas["input_ids"].shape[1]:]):
            texto = tokenizer.decode(saida, skip_special_tokens=True)
            it["gerado"] = texto.split("### Pergunta")[0].strip()
        print(f"  {min(i + LOTE, len(itens))}/{len(itens)} respondidas")
    duracao = time.time() - inicio

    for it in itens:
        it["veredito_gerado"] = veredito(it["gerado"])
        it["f1"] = f1_tokens(it["gerado"], it["referencia"]) if it["referencia"] else None
        conhecidas = normas_citadas(it["entrada"] + " " + (it["referencia"] or ""))
        it["normas_extras"] = sorted(normas_citadas(it["gerado"]) - conhecidas)

    gerar_relatorio(itens, duracao)


def gerar_relatorio(itens: list[dict], duracao: float) -> None:
    grupos: dict[str, list[dict]] = {}
    for it in itens:
        grupos.setdefault(it["origem"], []).append(it)

    linhas = ["# Avaliação do modelo `lora_model_saude`", "",
              f"- Modelo base: `{MODELO_BASE}` + LoRA em `models/lora_model_saude`",
              f"- Perguntas: {len(itens)} | Geração gulosa, até {MAX_NOVOS_TOKENS} tokens | Tempo: {duracao:.0f} s",
              "- **F1**: sobreposição de palavras com a resposta de referência (0 a 1).",
              "- **Veredito**: acerto de conforme/inconforme (só perguntas de auditoria).",
              "- **Normas fora da referência**: leis/portarias citadas pelo modelo que não aparecem na pergunta nem na referência (possível invenção).",
              "", "## Resumo", "",
              "| Origem | Perguntas | F1 médio | Veredito correto | Respostas com normas fora da referência |",
              "|---|---|---|---|---|"]
    for origem, grupo in grupos.items():
        f1s = [g["f1"] for g in grupo if g["f1"] is not None]
        com_v = [g for g in grupo if g["veredito_esperado"]]
        acertos = sum(g["veredito_gerado"] == g["veredito_esperado"] for g in com_v)
        extras = sum(bool(g["normas_extras"]) for g in grupo)
        linhas.append(f"| {origem} | {len(grupo)} | {sum(f1s) / len(f1s):.2f} |" if f1s else f"| {origem} | {len(grupo)} | — |")
        linhas[-1] += f" {acertos}/{len(com_v)} |" if com_v else " — |"
        linhas[-1] += f" {extras}/{len(grupo)} |"

    todos_v = [g for g in itens if g["veredito_esperado"]]
    linhas += ["", f"**Veredito geral:** {sum(g['veredito_gerado'] == g['veredito_esperado'] for g in todos_v)}/{len(todos_v)} corretos.", ""]

    for origem, grupo in grupos.items():
        linhas += [f"## {origem}", ""]
        for n, it in enumerate(grupo, 1):
            marca = ""
            if it["veredito_esperado"]:
                marca = " ✅" if it["veredito_gerado"] == it["veredito_esperado"] else f" ❌ (esperado: {it['veredito_esperado']}, obtido: {it['veredito_gerado']})"
            f1 = f" — F1 {it['f1']:.2f}" if it["f1"] is not None else ""
            linhas += [f"### {n}.{marca}{f1}", "", f"**Pergunta:** {it['instrucao']}"]
            if it["entrada"]:
                linhas.append(f"\n> {it['entrada']}")
            linhas.append(f"\n**Modelo:** {it['gerado']}")
            if it["referencia"]:
                linhas.append(f"\n**Referência:** {it['referencia']}")
            if it["normas_extras"]:
                linhas.append(f"\n⚠️ Normas fora da referência: {', '.join(it['normas_extras'])}")
            linhas.append("")

    SAIDA_MD.parent.mkdir(parents=True, exist_ok=True)
    SAIDA_MD.write_text("\n".join(linhas), encoding="utf-8")
    SAIDA_JSON.write_text(json.dumps(itens, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(linhas[:linhas.index("## Resumo") + len(grupos) + 6]))
    print(f"\nRelatório: {SAIDA_MD}")


if __name__ == "__main__":
    main()
