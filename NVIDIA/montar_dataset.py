"""Junta os datasets brutos de data/raw em data/dataset_mestre.jsonl (formato SFT).

Uso:
    python NVIDIA/montar_dataset.py         # pergunta + resposta (formato original)
    python NVIDIA/montar_dataset.py --rag   # inclui trechos de lei recuperados pelo RAG da interface

Com --rag o modelo aprende a usar os trechos do prompt (mesmo formato de interface.py):
    70% dos exemplos levam os trechos recuperados pela busca para aquela pergunta;
    15% levam trechos sorteados sem relação (para aprender a ignorar contexto inútil);
    15% ficam sem trechos (para continuar respondendo quando a busca não ajuda).
"""

import json
import random
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PASTA_RAW = RAIZ / "data" / "raw"
SAIDA = RAIZ / "data" / "dataset_mestre.jsonl"
USAR_RAG = "--rag" in sys.argv
PROPORCAO_RECUPERADOS = 0.70
PROPORCAO_DISTRATORES = 0.15

CITE = re.compile(r"\s*\[cite(?:_start|_end)?(?::[^\]]*)?\]")


def limpar(texto) -> str:
    return CITE.sub("", str(texto or "")).strip()


def ler_registros() -> list[tuple[str, str]]:
    """Lista de (texto da pergunta como digitado na interface, resposta), sem duplicatas."""
    registros, vistos = [], set()
    for arquivo in sorted(PASTA_RAW.glob("*.jsonl")):
        validos = invalidos = 0
        with arquivo.open("r", encoding="utf-8") as f:
            for n, linha in enumerate(f, start=1):
                linha = linha.strip()
                if not linha or linha.startswith("//"):
                    continue
                try:
                    row = json.loads(linha)
                except json.JSONDecodeError as exc:
                    print(f"  [ignorado] {arquivo.name}:{n} JSON inválido ({exc.msg})")
                    invalidos += 1
                    continue

                instrucao = limpar(row.get("instruction"))
                entrada = limpar(row.get("input"))
                resposta = limpar(row.get("output"))
                if not instrucao or not resposta:
                    print(f"  [ignorado] {arquivo.name}:{n} sem instruction/output")
                    invalidos += 1
                    continue

                texto = instrucao + (f"\n\n{entrada}" if entrada else "")
                if (texto, resposta) in vistos:
                    continue
                vistos.add((texto, resposta))
                registros.append((texto, resposta))
                validos += 1
        print(f"{arquivo.name}: {validos} registros ({invalidos} ignorados)")
    return registros


def main() -> None:
    sys.path.insert(0, str(RAIZ))
    from rag_federal import montar_prompt

    registros = ler_registros()
    trechos_por_registro = [None] * len(registros)

    if USAR_RAG:
        import torch
        from rag_federal import BaseLegal

        rng = random.Random(42)
        base = BaseLegal()
        base.carregar("cuda" if torch.cuda.is_available() else "cpu")
        tipos = {"recuperados": 0, "distratores": 0, "sem trechos": 0}
        for i, (texto, _) in enumerate(registros):
            sorteio = rng.random()
            if sorteio < PROPORCAO_RECUPERADOS:
                trechos_por_registro[i] = base.buscar(texto)
                tipos["recuperados"] += 1
            elif sorteio < PROPORCAO_RECUPERADOS + PROPORCAO_DISTRATORES:
                trechos_por_registro[i] = [base.textos[j] for j in rng.sample(range(len(base.textos)), 3)]
                tipos["distratores"] += 1
            else:
                tipos["sem trechos"] += 1
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(registros)} perguntas com busca", flush=True)
        print("Exemplos: " + ", ".join(f"{k}: {v}" for k, v in tipos.items()))

    with SAIDA.open("w", encoding="utf-8") as f:
        for (texto, resposta), trechos in zip(registros, trechos_por_registro):
            exemplo = f"{montar_prompt(texto, trechos)} {resposta}"
            f.write(json.dumps({"text": exemplo}, ensure_ascii=False) + "\n")
    print(f"\nTotal: {len(registros)} registros em {SAIDA}" + (" (com RAG)" if USAR_RAG else ""))


if __name__ == "__main__":
    main()
