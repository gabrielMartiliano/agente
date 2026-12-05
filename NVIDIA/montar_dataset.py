"""Junta os datasets brutos de data/raw em data/dataset_mestre.jsonl (formato SFT)."""

import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PASTA_RAW = RAIZ / "data" / "raw"
SAIDA = RAIZ / "data" / "dataset_mestre.jsonl"

CITE = re.compile(r"\s*\[cite(?:_start|_end)?(?::[^\]]*)?\]")


def limpar(texto) -> str:
    return CITE.sub("", str(texto or "")).strip()


def main() -> None:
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

                pergunta = f"### Pergunta: {instrucao}"
                if entrada:
                    pergunta += f"\n\n{entrada}"
                texto = f"{pergunta}\n\n### Resposta: {resposta}"
                if texto in vistos:
                    continue
                vistos.add(texto)
                registros.append({"text": texto})
                validos += 1
        print(f"{arquivo.name}: {validos} registros ({invalidos} ignorados)")

    with SAIDA.open("w", encoding="utf-8") as f:
        for r in registros:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nTotal: {len(registros)} registros em {SAIDA}")


if __name__ == "__main__":
    main()
