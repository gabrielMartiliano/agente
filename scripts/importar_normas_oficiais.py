"""Converte normas federais de saúde (Planalto e BVS/Ministério da Saúde) em Markdown no formato do indexador_rag.py.

Baseado em scripts/importar_normas_planalto.py (branch feat/rag-normas-federais), com:
- páginas da BVS (bvsms.saude.gov.br) e PDF, além do Planalto;
- tabelas convertidas em frases que se entendem sozinhas, com a coluna de cada valor
  (ex.: RDC 50/2002 "Triagem clínica: Dimensão (min.): 7,5 m²"; lista de notificação compulsória
  "Febre Amarela: Imediata (até 24 horas) para: MS, SES, SMS");
- anexos rotulados (portarias de consolidação repetem "Art. 1º" em cada anexo).

O texto tachado no site (revogado/alterado: <strike>, <s>, <del>) é descartado.

Uso:
    python scripts/importar_normas_oficiais.py --html PASTA   # usa os arquivos já baixados (nome igual ao do link)
    python scripts/importar_normas_oficiais.py                # baixa de cada fonte
Depois, indexe só esta pasta (não toca no restante da base; faça backup da chroma_db_sus antes):
    python indexador_rag.py --base data/normas_federais_saude
"""

import argparse
import html
import io
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PASTA_SAIDA = RAIZ / "data" / "normas_federais_saude" / "federais" / "saude"
TAMANHO_BLOCO = 480  # o indexador corta parágrafos acima de 500 caracteres

PLANALTO = "https://www.planalto.gov.br/ccivil_03"
BVS = "https://bvsms.saude.gov.br/bvs/saudelegis"

NORMAS = [
    {"url": f"{PLANALTO}/leis/l8080.htm", "arquivo": "lei-8080-1990.md", "tipo": "Lei Ordinária", "numero": "8080",
     "data": "1990-09-19", "titulo": "Lei nº 8.080, de 19 de setembro de 1990 (Lei Orgânica da Saúde)"},
    {"url": f"{PLANALTO}/leis/l8142.htm", "arquivo": "lei-8142-1990.md", "tipo": "Lei Ordinária", "numero": "8142",
     "data": "1990-12-28", "titulo": "Lei nº 8.142, de 28 de dezembro de 1990"},
    {"url": f"{PLANALTO}/leis/lcp/lcp141.htm", "arquivo": "lei-complementar-141-2012.md", "tipo": "Lei Complementar",
     "numero": "141", "data": "2012-01-13", "titulo": "Lei Complementar nº 141, de 13 de janeiro de 2012"},
    {"url": f"{PLANALTO}/_ato2011-2014/2011/decreto/d7508.htm", "arquivo": "decreto-7508-2011.md", "tipo": "Decreto",
     "numero": "7508", "data": "2011-06-28", "titulo": "Decreto nº 7.508, de 28 de junho de 2011"},
    {"url": f"{PLANALTO}/leis/l6437.htm", "arquivo": "lei-6437-1977.md", "tipo": "Lei Ordinária", "numero": "6437",
     "data": "1977-08-20", "titulo": "Lei nº 6.437, de 20 de agosto de 1977 (Infrações à legislação sanitária federal)"},
    {"url": f"{PLANALTO}/leis/l9656.htm", "arquivo": "lei-9656-1998.md", "tipo": "Lei Ordinária", "numero": "9656",
     "data": "1998-06-03", "titulo": "Lei nº 9.656, de 3 de junho de 1998 (Planos e seguros privados de assistência à saúde)"},
    {"url": f"{PLANALTO}/_ato2011-2014/2011/lei/l12401.htm", "arquivo": "lei-12401-2011.md", "tipo": "Lei Ordinária",
     "numero": "12401", "data": "2011-04-28",
     "titulo": "Lei nº 12.401, de 28 de abril de 2011 (Assistência terapêutica e incorporação de tecnologia no SUS)"},
    {"url": f"{BVS}/anvisa/2002/rdc0050_21_02_2002.html", "arquivo": "rdc-50-2002.md", "tipo": "Resolução RDC",
     "numero": "50", "data": "2002-02-21",
     "titulo": "Resolução RDC nº 50, de 21 de fevereiro de 2002 - ANVISA (Projetos físicos de estabelecimentos assistenciais de saúde)"},
    {"url": f"{BVS}/anvisa/2009/rdc0044_17_08_2009.html", "arquivo": "rdc-44-2009.md", "tipo": "Resolução RDC",
     "numero": "44", "data": "2009-08-17",
     "titulo": "Resolução RDC nº 44, de 17 de agosto de 2009 - ANVISA (Boas Práticas Farmacêuticas em farmácias e drogarias)"},
    {"url": f"{BVS}/anvisa/2004/res0216_15_09_2004.html", "arquivo": "rdc-216-2004.md", "tipo": "Resolução RDC",
     "numero": "216", "data": "2004-09-15",
     "titulo": "Resolução RDC nº 216, de 15 de setembro de 2004 - ANVISA (Boas Práticas para Serviços de Alimentação)"},
    {"url": f"{BVS}/anvisa/2020/rdc0406_22_07_2020.pdf", "arquivo": "rdc-406-2020.md", "tipo": "Resolução RDC",
     "numero": "406", "data": "2020-07-22",
     "titulo": "Resolução RDC nº 406, de 22 de julho de 2020 - ANVISA (Boas Práticas de Farmacovigilância)"},
    {"url": f"{BVS}/gm/2017/prc0002_03_10_2017.html", "arquivo": "portaria-consolidacao-2-2017.md",
     "tipo": "Portaria de Consolidação", "numero": "2", "data": "2017-10-03",
     "titulo": "Portaria de Consolidação GM/MS nº 2, de 28 de setembro de 2017 (Políticas nacionais de saúde do SUS)"},
    {"url": f"{BVS}/gm/2017/prc0004_03_10_2017.html", "arquivo": "portaria-consolidacao-4-2017.md",
     "tipo": "Portaria de Consolidação", "numero": "4", "data": "2017-10-03",
     "titulo": "Portaria de Consolidação GM/MS nº 4, de 28 de setembro de 2017 (Sistemas e subsistemas do SUS; notificação compulsória)"},
]

_TAGS_REVOGADAS = {"strike", "s", "del"}
_TAGS_IGNORADAS = {"script", "style", "head"}
_TAGS_BLOCO = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "blockquote"}
_RE_ARTIGO = re.compile(r"^Art\.\s*(\d+[º°o]?(?:-[A-Z])?)\.?", re.I)
_RE_ANEXO = re.compile(r"^(ANEXO\s+[IVXLC\d]+[A-Z\-]*(?:\s+DO\s+ANEXO\s+[IVXLC\d]+)*)\b")
_RE_ESPACOS = re.compile(r"[ \t ]+")
_RE_CODIGO = re.compile(r"^[\d.;,\s\-a-z]{0,20}$")  # "4.9.3;4.9.6;4.9.18", "18", "a."
_RE_LETRAS_ESPACADAS = re.compile(r"\b(?:[A-ZÀ-Ú] ){3,}[A-ZÀ-Ú]+\b")  # "D I M E N S I O N A M E N TO"
# Área sem o "²": número + "m" não seguido de letra/²; não mexe em medidas lineares ("dimensão mínima = 3,45 m")
_RE_METRO_QUADRADO = re.compile(r"(?<!= )(?<!=)(?<!de )(\d+(?:,\d+)?)\s?m(?![²\w])")


def _limpar(texto: str) -> str:
    return _RE_ESPACOS.sub(" ", html.unescape(texto).replace("\r", " ").replace("\n", " ")).strip()


class _Extrator(HTMLParser):
    """Gera a sequência de itens da página: ("linha", texto) ou ("tabela", linhas de células)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.itens, self.linha, self.ignorando = [], "", 0
        self.tabelas = []  # pilha: tabelas aninhadas viram texto da célula externa

    def _fechar_linha(self):
        if self.linha.strip():
            self.itens.append(("linha", _limpar(self.linha)))
        self.linha = ""

    def handle_starttag(self, tag, attrs):
        if tag in _TAGS_REVOGADAS or tag in _TAGS_IGNORADAS:
            self.ignorando += 1
            return
        if tag == "table":
            if not self.tabelas:
                self._fechar_linha()
            self.tabelas.append({"linhas": [], "celula": None})
        elif not self.tabelas:
            if tag in _TAGS_BLOCO:
                self._fechar_linha()
        elif len(self.tabelas) == 1:
            tabela = self.tabelas[0]
            if tag == "tr":
                tabela["linhas"].append([])
            elif tag in ("td", "th"):
                a = dict(attrs)
                if not tabela["linhas"]:
                    tabela["linhas"].append([])
                tabela["celula"] = {"texto": "", "th": tag == "th",
                                    "rowspan": int(re.sub(r"\D", "", a.get("rowspan") or "1") or 1),
                                    "colspan": int(re.sub(r"\D", "", a.get("colspan") or "1") or 1)}
                tabela["linhas"][-1].append(tabela["celula"])
            elif tag in _TAGS_BLOCO and tabela["celula"] is not None:
                tabela["celula"]["texto"] += " "

    def handle_endtag(self, tag):
        if tag in _TAGS_REVOGADAS or tag in _TAGS_IGNORADAS:
            self.ignorando = max(0, self.ignorando - 1)
            return
        if tag == "table" and self.tabelas:
            tabela = self.tabelas.pop()
            if not self.tabelas:
                self.itens.append(("tabela", [[dict(c, texto=_limpar(c["texto"])) for c in l] for l in tabela["linhas"] if l]))
        elif not self.tabelas and tag in _TAGS_BLOCO:
            self._fechar_linha()

    def handle_data(self, data):
        if self.ignorando:
            return
        if self.tabelas:
            celula = self.tabelas[0]["celula"]
            if celula is not None:
                celula["texto"] += data
        else:
            self.linha += data

    def close(self):
        super().close()
        self._fechar_linha()


def _grade(linhas: list[list[dict]]) -> list[list[dict]]:
    """Expande rowspan/colspan numa grade retangular (cada célula repetida nas posições que ocupa)."""
    grade, pendentes = [], {}
    for linha in linhas:
        nova, col, fila = [], 0, list(linha)
        while fila or col in pendentes:
            if col in pendentes:
                celula, resta = pendentes[col]
                nova.append(celula)
                if resta > 1:
                    pendentes[col] = (celula, resta - 1)
                else:
                    del pendentes[col]
                col += 1
                continue
            celula = fila.pop(0)
            for _ in range(celula["colspan"]):
                nova.append(celula)
                if celula["rowspan"] > 1:
                    pendentes[col] = (celula, celula["rowspan"] - 1)
                col += 1
        grade.append(nova)
    largura = max((len(l) for l in grade), default=0)
    vazia = {"texto": "", "th": False}
    return [l + [vazia] * (largura - len(l)) for l in grade]


def _distintos(celulas: list[dict]) -> list[str]:
    vistos = []
    for c in celulas:
        if c["texto"] and c["texto"] not in vistos:
            vistos.append(c["texto"])
    return vistos


def tabela_em_frases(linhas: list[list[dict]], contexto: str) -> list[str]:
    """Cada linha de dados vira uma frase: '<contexto> — <item>: <coluna>: <valor>; ...'.

    Células marcadas com "X" viram a lista das colunas marcadas, agrupadas pelo cabeçalho comum
    (ex.: "Imediata (até 24 horas) para: MS, SES, SMS").
    """
    grade = _grade(linhas)
    if not grade:
        return []
    for linha in grade:
        for c in linha:
            c["texto"] = _RE_LETRAS_ESPACADAS.sub(lambda m: m.group(0).replace(" ", ""), c["texto"])

    # Cabeçalho: linhas iniciais (até 4) antes da primeira linha de dados, que tem "X" ou começa por número/código
    n_cab = 0
    for linha in grade[:4]:
        textos = [c["texto"] for c in linha if c["texto"]]
        if not textos or any(t.upper() == "X" for t in textos) or re.match(r"^\d", textos[0]):
            break
        n_cab += 1
    if n_cab == len(grade):
        n_cab = 0  # tabela só de texto (sem dados): cada linha vira frase

    # Linhas de cabeçalho com um só texto ocupando todas as colunas são títulos (ex.: "UNIDADE FUNCIONAL: 3 - INTERNAÇÃO")
    largura = len(grade[0])
    colunas = [[] for _ in range(largura)]
    for linha in grade[:n_cab]:
        if len(_distintos(linha)) == 1:
            contexto = f"{contexto} — {_distintos(linha)[0]}" if contexto else _distintos(linha)[0]
            continue
        for i, c in enumerate(linha):
            if c["texto"] and c["texto"] not in colunas[i]:
                colunas[i].append(c["texto"])
    nomes = [" / ".join(c) for c in colunas]

    frases, secao = [], ""
    for linha in grade[n_cab:]:
        textos = [c["texto"] for c in linha]
        distintos = _distintos(linha)
        if not distintos:
            continue
        sem_codigo = [t for t in distintos if not _RE_CODIGO.match(t)]
        if len(sem_codigo) == 1 and len(distintos) <= 2 and (largura > 2 or len(distintos) == 1):
            # Linha de seção ("4.9 | Hemoterapia e Hematologia | | |") ou texto solto dentro da tabela
            if len(sem_codigo[0]) <= 150:
                secao = sem_codigo[0]
            else:
                frases.append(f"{contexto} — {sem_codigo[0]}" if contexto else sem_codigo[0])
            continue
        principal = next((i for i, t in enumerate(textos) if t and not _RE_CODIGO.match(t) and t.upper() != "X"), None)
        if principal is None:
            principal = next(i for i, t in enumerate(textos) if t)
        marcados, partes, usados = {}, [], {textos[principal]}
        for i, t in enumerate(textos):
            if i == principal or not t:
                continue
            if t.upper() == "X":
                grupo, _, nome = nomes[i].rpartition(" / ")
                marcados.setdefault(grupo, []).append(nome or nomes[i])
            elif t not in usados:
                usados.add(t)
                if "DIMENS" in nomes[i].upper():
                    t = _RE_METRO_QUADRADO.sub(r"\1 m²", t)  # a BVS perde o "²" do <sup>: "7,5 m" → "7,5 m²"
                if nomes[i]:
                    partes.append(f"{nomes[i]}: {t}")
                elif not _RE_CODIGO.match(t):
                    partes.append(t)
        for grupo, nomes_marcados in marcados.items():
            partes.append(f"{grupo}: {', '.join(nomes_marcados)}" if grupo else ", ".join(nomes_marcados))
        prefixo = " — ".join(p for p in (contexto, secao) if p)
        frase = f"{textos[principal]}: " + "; ".join(partes) if partes else textos[principal]
        frases.append(f"{prefixo} — {frase}" if prefixo else frase)
    return frases


def _fatiar(texto: str, rotulo: str) -> list[str]:
    """Quebra blocos longos repetindo o rótulo, para cada trecho indexado saber de onde veio."""
    if len(texto) <= TAMANHO_BLOCO:
        return [texto]
    blocos, atual = [], ""
    for pedaco in re.split(r"(?<=[.;:])\s+", texto):
        while len(pedaco) > TAMANHO_BLOCO - 60:
            blocos.append(f"{rotulo} (continuação)\n{pedaco[:TAMANHO_BLOCO - 60]}" if blocos or atual else pedaco[:TAMANHO_BLOCO - 60])
            pedaco = pedaco[TAMANHO_BLOCO - 60:]
        candidato = f"{atual} {pedaco}".strip()
        if len(candidato) <= TAMANHO_BLOCO - 40:
            atual = candidato
        else:
            blocos.append(atual if not blocos else f"{rotulo} (continuação)\n{atual}")
            atual = pedaco
    if atual:
        blocos.append(atual if not blocos else f"{rotulo} (continuação)\n{atual}")
    return blocos


def montar_blocos(itens: list[tuple]) -> tuple[str, list[str]]:
    """Agrupa cada artigo num bloco (rótulo repetido nos longos) e converte tabelas em frases.

    Devolve (ementa, blocos). O que vem antes do primeiro artigo/anexo é cabeçalho (ementa, preâmbulo).
    """
    inicio = next((i for i, (tipo, v) in enumerate(itens) if tipo == "linha" and (_RE_ARTIGO.match(v) or _RE_ANEXO.match(v))), 0)
    cabecalho = [v for tipo, v in itens[:inicio] if tipo == "linha"]
    candidatas = [l for l in cabecalho if len(l) > 40 and not l.upper().startswith(("O PRESIDENTE", "A PRESIDENTA", "O MINISTRO", "A DIRETORIA"))
                  and "Presidência da República" not in l and "Ministério da Saúde" not in l]
    ementa = max(candidatas, key=len) if candidatas else ""

    blocos, bloco, rotulo, anexo, titulo = [], "", None, "", ""

    def fechar():
        nonlocal bloco
        if bloco:
            blocos.extend(_fatiar(bloco, rotulo or anexo or "Texto"))
        bloco = ""

    for tipo, valor in itens[inicio:]:
        if tipo == "tabela":
            fechar()
            contexto = " — ".join(p for p in (anexo, titulo) if p)
            for frase in tabela_em_frases(valor, contexto):
                blocos.extend(_fatiar(frase, contexto or "Tabela"))
            if rotulo:
                bloco = f"{rotulo} (continuação)"
            continue
        m_anexo = _RE_ANEXO.match(valor)
        m_art = _RE_ARTIGO.match(valor)
        if m_anexo and len(valor) < 120:
            fechar()
            anexo, rotulo, titulo = m_anexo.group(1), None, ""
            bloco = valor
            continue
        if m_art:
            fechar()
            rotulo = f"{anexo}, Art. {m_art.group(1)}" if anexo else f"Art. {m_art.group(1)}"
            bloco = valor if not anexo else f"({anexo}) {valor}"
            continue
        # Títulos curtos (em maiúsculas) dão contexto às tabelas seguintes
        letras = [ch for ch in valor if ch.isalpha()]
        if (len(valor) <= 150 and letras and sum(ch.isupper() for ch in letras) / len(letras) > 0.7
                and not valor.rstrip().endswith(":")):  # "LEGENDA:", "AMBIENTES DE APOIO:" não são títulos de tabela
            titulo = valor
        candidato = f"{bloco}\n{valor}" if bloco else valor
        if len(candidato) <= TAMANHO_BLOCO:
            bloco = candidato
        else:
            fechar()
            rot = rotulo or anexo
            bloco = f"{rot} (continuação)\n{valor}" if rot else valor
    fechar()
    return ementa, [b for b in blocos if b.strip() and not re.fullmatch(r".*\(continuação\)", b.strip())]


def itens_de_pdf(bruto: bytes) -> list[tuple]:
    """Texto do PDF juntando as linhas quebradas: novo parágrafo em Art./§/inciso/alínea ou após '.', ':' ou ';'."""
    from pypdf import PdfReader

    linhas = []
    for pagina in PdfReader(io.BytesIO(bruto)).pages:
        linhas += [_limpar(l) for l in (pagina.extract_text() or "").splitlines() if _limpar(l)]
    novo = re.compile(r"^(Art\.|§|Parágrafo único|[IVXLC]+\s*[-–]|[a-z]\)|CAPÍTULO|Seção|ANEXO)")
    paragrafos = []
    for linha in linhas:
        if paragrafos and not novo.match(linha) and not paragrafos[-1].endswith((".", ":", ";")):
            paragrafos[-1] += " " + linha
        else:
            paragrafos.append(linha)
    return [("linha", p) for p in paragrafos]


def converter(norma: dict, bruto: bytes) -> str:
    if norma["url"].endswith(".pdf"):
        itens = itens_de_pdf(bruto)
    else:
        extrator = _Extrator()
        extrator.feed(_decodificar(bruto))
        extrator.close()
        itens = extrator.itens
    ementa, blocos = montar_blocos(itens)
    frontmatter = "\n".join([
        "---",
        f"titulo: {_yaml(norma['titulo'])}",
        f"tipo: {_yaml(norma['tipo'])}",
        f"numero: {_yaml(norma['numero'])}",
        f"data: {_yaml(norma['data'])}",
        f"ementa: {_yaml(ementa)}",
        f"fonte_url: {_yaml(norma['url'])}",
        "---",
    ])
    return frontmatter + "\n\n" + "\n\n".join(blocos) + "\n"


def _yaml(valor: str) -> str:
    return '"' + valor.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _decodificar(bruto: bytes) -> str:
    declarado = re.search(rb"charset=([\w-]+)", bruto[:2000])
    if declarado and declarado.group(1).lower() in (b"iso-8859-1", b"windows-1252", b"latin1"):
        return bruto.decode("cp1252", errors="replace")
    try:
        return bruto.decode("utf-8")
    except UnicodeDecodeError:
        return bruto.decode("cp1252", errors="replace")  # padrão das páginas antigas do Planalto


def baixar(url: str) -> bytes:
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; agente-sus-indexador)"})
    with urllib.request.urlopen(pedido, timeout=120) as resposta:
        return resposta.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--html", type=Path, help="Pasta com os arquivos já baixados (nome igual ao do link).")
    parser.add_argument("--saida", type=Path, default=PASTA_SAIDA)
    parser.add_argument("--so", nargs="*", help="Converte só estes arquivos de saída (ex.: rdc-50-2002.md).")
    args = parser.parse_args()

    args.saida.mkdir(parents=True, exist_ok=True)
    for norma in NORMAS:
        if args.so and norma["arquivo"] not in args.so:
            continue
        local = args.html / norma["url"].rsplit("/", 1)[-1] if args.html else None
        if local is not None and not local.exists():
            print(f"[pulado] {local.name} não está em {args.html}")
            continue
        bruto = local.read_bytes() if local is not None else baixar(norma["url"])
        markdown = converter(norma, bruto)
        destino = args.saida / norma["arquivo"]
        destino.write_text(markdown, encoding="utf-8")
        print(f"{destino.name}: {markdown.count(chr(10) * 2)} blocos, {len(markdown)} caracteres")


if __name__ == "__main__":
    main()
