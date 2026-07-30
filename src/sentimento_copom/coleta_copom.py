"""Coleta e limpeza das atas do Copom pela API publica do BCB."""

from __future__ import annotations

import re
import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://www.bcb.gov.br/api/servico/sitebcb/copom"
ATAS_URL = f"{BASE_URL}/atas"
DETALHES_URL = f"{BASE_URL}/atas_detalhes"
SGS_SELIC_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.432/dados"
REUNIAO_MINIMA = 232
DATA_INICIAL_SELIC = "01/01/2020"
LIMITE_CARACTERES_SECOES_AB = 4500
ATAS_CACHE = Path("atas_cache.json")
SELIC_CACHE = Path("selic_cache.json")

PADRAO_INICIO_SECAO_A = re.compile(
    r"\bA\)\s*Atualiza(?:c|ç)(?:a|ã)o\b",
    re.IGNORECASE,
)
PADRAO_INICIO_SECAO_C = re.compile(
    r"\bC\)\s*(?:Discuss|Decis|Voto|Condu)",
    re.IGNORECASE,
)


def criar_sessao(retries: int = 5, backoff_factor: float = 1.0) -> requests.Session:
    """Cria uma sessao HTTP com retry e backoff exponencial."""
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )

    adapter = HTTPAdapter(max_retries=retry)
    sessao = requests.Session()
    sessao.mount("https://", adapter)
    sessao.mount("http://", adapter)
    sessao.headers.update(
        {
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            "User-Agent": "sentimento-copom/0.1",
        }
    )
    return sessao


def coletar_documentos_copom(
    reuniao_minima: int = REUNIAO_MINIMA,
    quantidade: int = 500,
    apenas_secoes_analiticas: bool = False,
    sessao: requests.Session | None = None,
) -> list[Document]:
    """Baixa atas a partir de uma reuniao minima e retorna Documents do LangChain."""
    sessao = sessao or criar_sessao()
    atas = listar_atas(sessao, quantidade=quantidade)

    documentos: list[Document] = []
    for ata in atas:
        nro_reuniao = extrair_nro_reuniao(ata)
        if nro_reuniao is None or nro_reuniao < reuniao_minima:
            continue

        detalhe = buscar_detalhe_ata(sessao, ata)
        html = extrair_html_ata(detalhe)
        texto = limpar_html_ata(html)
        if apenas_secoes_analiticas:
            texto = extrair_secoes_ab(texto)
        data = extrair_data_ata(detalhe, ata)

        documentos.append(
            Document(
                page_content=texto,
                metadata={
                    "nro_reuniao": nro_reuniao,
                    "data": data,
                },
            )
        )

    return sorted(documentos, key=lambda doc: doc.metadata["nro_reuniao"])


def coletar_documentos_copom_com_cache(
    reuniao_minima: int = REUNIAO_MINIMA,
    quantidade: int = 500,
    cache_path: Path | str = ATAS_CACHE,
    sessao: requests.Session | None = None,
) -> list[Document]:
    """Coleta atas A+B usando cache permanente por numero de reuniao."""
    sessao = sessao or criar_sessao()
    cache_path = Path(cache_path)
    cache = carregar_json(cache_path, padrao={})
    atas = listar_atas(sessao, quantidade=quantidade)

    for ata in atas:
        nro_reuniao = extrair_nro_reuniao(ata)
        if nro_reuniao is None or nro_reuniao < reuniao_minima:
            continue

        chave = str(nro_reuniao)
        if chave in cache:
            continue

        detalhe = buscar_detalhe_ata(sessao, ata)
        texto = extrair_secoes_ab(limpar_html_ata(extrair_html_ata(detalhe)))
        cache[chave] = {
            "nro_reuniao": nro_reuniao,
            "data": extrair_data_ata(detalhe, ata),
            "texto_ab": texto,
        }
        salvar_json(cache_path, cache)

    return documentos_do_cache_atas(cache, reuniao_minima=reuniao_minima)


def documentos_do_cache_atas(
    cache: dict[str, Any],
    reuniao_minima: int = REUNIAO_MINIMA,
) -> list[Document]:
    """Converte o cache de atas A+B em Documents do LangChain."""
    documentos = []
    for item in cache.values():
        nro_reuniao = int(item["nro_reuniao"])
        if nro_reuniao < reuniao_minima:
            continue
        documentos.append(
            Document(
                page_content=item["texto_ab"],
                metadata={
                    "nro_reuniao": nro_reuniao,
                    "data": item.get("data"),
                    "recorte": "secoes_ab",
                    "fonte": "atas_cache",
                },
            )
        )
    return sorted(documentos, key=lambda doc: doc.metadata["nro_reuniao"])


def carregar_selic_sgs_com_cache(
    cache_path: Path | str = SELIC_CACHE,
    data_inicial: str = DATA_INICIAL_SELIC,
    data_final: str | None = None,
    sessao: requests.Session | None = None,
) -> pd.DataFrame:
    """Baixa a SGS 432 e usa o cache como fallback se a API falhar."""
    sessao = sessao or criar_sessao()
    cache_path = Path(cache_path)
    params = {
        "formato": "json",
        "dataInicial": data_inicial,
        "dataFinal": data_final or date.today().strftime("%d/%m/%Y"),
    }

    try:
        payload = requisitar_json(sessao, SGS_SELIC_URL, params=params)
        if isinstance(payload, dict) and "error" in payload:
            raise requests.RequestException(payload["error"])
        salvar_json(cache_path, payload)
    except (requests.RequestException, ValueError):
        payload = carregar_json(cache_path, padrao=[])
        if not payload:
            raise

    return normalizar_selic_sgs(payload)


def normalizar_selic_sgs(payload: list[dict[str, Any]]) -> pd.DataFrame:
    """Normaliza a serie SGS 432 para data e Selic meta em p.p."""
    df = pd.DataFrame(payload)
    if df.empty:
        return pd.DataFrame(columns=["data", "selic_meta"])

    df = df.rename(columns={"valor": "selic_meta"})
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["selic_meta"] = (
        df["selic_meta"].astype(str).str.replace(",", ".", regex=False).astype(float)
    )
    return df[["data", "selic_meta"]].sort_values("data").reset_index(drop=True)


def alinhar_selic_por_reuniao(
    documentos: Iterable[Document],
    selic: pd.DataFrame,
) -> pd.DataFrame:
    """Alinha Selic vigente na data da reuniao e calcula variacao em p.p."""
    reunioes = pd.DataFrame(
        {
            "nro_reuniao": doc.metadata["nro_reuniao"],
            "data_reuniao": doc.metadata["data"],
        }
        for doc in documentos
    )
    if reunioes.empty:
        return pd.DataFrame(
            columns=["nro_reuniao", "data_reuniao", "selic_meta", "variacao_selic_pp"]
        )

    reunioes["data_reuniao"] = pd.to_datetime(reunioes["data_reuniao"])
    reunioes = reunioes.sort_values("data_reuniao")
    selic = selic.sort_values("data")

    alinhado = pd.merge_asof(
        reunioes,
        selic,
        left_on="data_reuniao",
        right_on="data",
        direction="backward",
    )
    alinhado = alinhado.drop(columns=["data"])
    alinhado = alinhado.sort_values("nro_reuniao").reset_index(drop=True)
    alinhado["variacao_selic_pp"] = alinhado["selic_meta"].diff()
    return alinhado


def coletar_base_reunioes_selic(
    reuniao_minima: int = REUNIAO_MINIMA,
    quantidade: int = 500,
    atas_cache_path: Path | str = ATAS_CACHE,
    selic_cache_path: Path | str = SELIC_CACHE,
    data_inicial_selic: str = DATA_INICIAL_SELIC,
    data_final_selic: str | None = None,
    sessao: requests.Session | None = None,
) -> pd.DataFrame:
    """Monta base de reunioes com texto A+B, Selic alinhada e variacao em p.p."""
    sessao = sessao or criar_sessao()
    documentos = coletar_documentos_copom_com_cache(
        reuniao_minima=reuniao_minima,
        quantidade=quantidade,
        cache_path=atas_cache_path,
        sessao=sessao,
    )
    selic = carregar_selic_sgs_com_cache(
        cache_path=selic_cache_path,
        data_inicial=data_inicial_selic,
        data_final=data_final_selic,
        sessao=sessao,
    )
    alinhado = alinhar_selic_por_reuniao(documentos, selic)
    textos = pd.DataFrame(
        {
            "nro_reuniao": doc.metadata["nro_reuniao"],
            "texto_ab": doc.page_content,
        }
        for doc in documentos
    )
    return alinhado.merge(textos, on="nro_reuniao", how="left")


def listar_atas(
    sessao: requests.Session | None = None,
    quantidade: int = 500,
) -> list[dict[str, Any]]:
    """Lista as atas disponiveis no endpoint publico do BCB."""
    sessao = sessao or criar_sessao()
    payload = requisitar_json(sessao, ATAS_URL, params={"quantidade": quantidade})
    return normalizar_lista_registros(payload)


def buscar_detalhe_ata(
    sessao: requests.Session,
    ata: dict[str, Any],
) -> dict[str, Any]:
    """Busca o detalhe de uma ata usando os identificadores presentes na lista."""
    nro_reuniao = extrair_nro_reuniao(ata)
    if nro_reuniao is None:
        raise ValueError(f"Nao foi possivel extrair nro_reuniao da ata: {ata}")

    payload = requisitar_json(sessao, DETALHES_URL, params={"nro_reuniao": nro_reuniao})
    registros = normalizar_lista_registros(payload)
    if registros:
        return registros[0]
    if isinstance(payload, dict):
        return payload

    raise ValueError(f"Nao foi encontrado detalhe para a reuniao {nro_reuniao}")


def requisitar_json(
    sessao: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
) -> Any:
    """Executa GET e decodifica JSON, falhando cedo se a resposta vier invalida."""
    resposta = sessao.get(url, params=params, timeout=30)
    resposta.raise_for_status()
    return resposta.json()


def carregar_json(cache_path: Path, padrao: Any) -> Any:
    """Le um cache JSON; se ele nao existir, retorna o padrao informado."""
    if not cache_path.exists():
        return padrao

    with cache_path.open("r", encoding="utf-8") as arquivo:
        return json.load(arquivo)


def salvar_json(cache_path: Path, payload: Any) -> None:
    """Salva JSON com indentacao estavel para facilitar auditoria do cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as arquivo:
        json.dump(payload, arquivo, ensure_ascii=False, indent=2, sort_keys=True)
        arquivo.write("\n")


def normalizar_lista_registros(payload: Any) -> list[dict[str, Any]]:
    """Normaliza formatos comuns de resposta da API em uma lista de dicionarios."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        return []

    for chave in ("conteudo", "value", "items", "data", "result", "results"):
        valor = payload.get(chave)
        if isinstance(valor, list):
            return [item for item in valor if isinstance(item, dict)]

    return [payload]


def extrair_nro_reuniao(registro: dict[str, Any]) -> int | None:
    """Extrai o numero da reuniao de campos estruturados ou textos da API."""
    for chave in ("nro_reuniao", "nroReuniao", "numero", "Numero", "reuniao", "titulo", "Titulo"):
        valor = registro.get(chave)
        numero = primeiro_inteiro(valor)
        if numero is not None:
            return numero

    return primeiro_inteiro(" ".join(str(valor) for valor in registro.values()))


def extrair_data_ata(*registros: dict[str, Any]) -> str | None:
    """Extrai a melhor data disponivel nos metadados da ata."""
    chaves = (
        "dataReferencia",
        "data",
        "Data",
        "dataPublicacao",
        "DataPublicacao",
        "dtPublicacao",
    )
    for registro in registros:
        for chave in chaves:
            valor = registro.get(chave)
            if valor not in (None, ""):
                return str(valor)
    return None


def extrair_html_ata(registro: dict[str, Any]) -> str:
    """Localiza o campo HTML/textual da ata no detalhe retornado pela API."""
    chaves_preferidas = (
        "textoAta",
        "conteudo",
        "Conteudo",
        "html",
        "Html",
        "texto",
        "Texto",
        "corpo",
        "Corpo",
    )
    for chave in chaves_preferidas:
        valor = registro.get(chave)
        if isinstance(valor, str) and valor.strip():
            return valor

    for valor in registro.values():
        if isinstance(valor, str) and ("<" in valor or len(valor) > 500):
            return valor

    raise ValueError(f"Nao foi encontrado HTML da ata no registro: {registro.keys()}")


def limpar_html_ata(html: str) -> str:
    """Remove marcacao, notas de rodape e espacos excedentes do HTML da ata."""
    soup = BeautifulSoup(html, "html.parser")

    # Tags que nao fazem parte do texto analitico da ata.
    for tag in soup.find_all(("sup", "script", "style")):
        tag.decompose()

    remover_notas_rodape(soup)

    texto = soup.get_text(" ", strip=True)
    texto = re.sub(r"\^\{\d+\}", " ", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def extrair_secoes_ab(
    texto: str,
    limite_caracteres: int = LIMITE_CARACTERES_SECOES_AB,
) -> str:
    """Extrai as secoes A e B, que concentram conjuntura, cenario e riscos."""
    inicio = PADRAO_INICIO_SECAO_A.search(texto)
    fim = PADRAO_INICIO_SECAO_C.search(texto)

    pos_inicio = inicio.start() if inicio else 0
    pos_fim = fim.start() if fim and fim.start() > pos_inicio else len(texto)

    recorte = texto[pos_inicio:pos_fim].strip()

    # Cortar antes da secao C remove a decisao ja anunciada, votos e conducao da
    # politica monetaria. Na pratica, isso corta perto de metade dos tokens e
    # preserva o sinal informacional usado pelo indice: conjuntura, cenarios e riscos.
    if len(recorte) > limite_caracteres:
        recorte = recorte[:limite_caracteres].rsplit(" ", 1)[0]

    return recorte.strip()


def recortar_documento_secoes_ab(
    documento: Document,
    limite_caracteres: int = LIMITE_CARACTERES_SECOES_AB,
) -> Document:
    """Retorna um novo Document contendo apenas as secoes A e B da ata."""
    return Document(
        page_content=extrair_secoes_ab(documento.page_content, limite_caracteres),
        metadata={
            **documento.metadata,
            "recorte": "secoes_ab",
            "limite_caracteres": limite_caracteres,
        },
    )


def recortar_documentos_secoes_ab(
    documentos: Iterable[Document],
    limite_caracteres: int = LIMITE_CARACTERES_SECOES_AB,
) -> list[Document]:
    """Aplica o recorte das secoes A e B a uma colecao de Documents."""
    return [
        recortar_documento_secoes_ab(documento, limite_caracteres)
        for documento in documentos
    ]


def remover_notas_rodape(soup: BeautifulSoup) -> None:
    """Remove secoes e blocos identificados como notas de rodape."""
    padrao = re.compile(r"notas?\s+de\s+rodap[eé]", re.IGNORECASE)

    for elemento in list(soup.find_all(string=padrao)):
        bloco = elemento.parent
        if bloco is None:
            continue

        # Em paginas do BCB, as notas costumam aparecer do titulo ate o fim do bloco.
        for irmao in list(bloco.find_all_next()):
            irmao.decompose()
        bloco.decompose()

    for tag in soup.find_all(True):
        texto = " ".join(
            str(valor)
            for valor in (
                tag.get("id"),
                " ".join(tag.get("class", [])),
                tag.get("aria-label"),
            )
            if valor
        )
        if padrao.search(texto):
            tag.decompose()


def primeiro_inteiro(valor: Any) -> int | None:
    """Retorna o primeiro inteiro encontrado em um valor arbitrario."""
    if valor is None:
        return None

    match = re.search(r"\d+", str(valor))
    if match is None:
        return None

    return int(match.group())


def filtrar_documentos_por_reuniao(
    documentos: Iterable[Document],
    reuniao_minima: int = REUNIAO_MINIMA,
) -> list[Document]:
    """Filtra Documents ja coletados a partir de um numero de reuniao."""
    return [
        doc
        for doc in documentos
        if int(doc.metadata.get("nro_reuniao", 0)) >= reuniao_minima
    ]
