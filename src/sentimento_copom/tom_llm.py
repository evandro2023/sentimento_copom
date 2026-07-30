"""Schemas e clientes LLM para pontuar o tom das atas do Copom."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


SCORES_GEMINI_CACHE = Path("scores_gemini_cache.csv")
SCORES_CLAUDE_CACHE = Path("scores_claude_cache.csv")
SCORES_OPENAI_CACHE = Path("scores_openai_cache.csv")

LEXICO_HAWKISH = (
    "aperto",
    "contracionista",
    "desancoragem",
    "desancoradas",
    "elevação",
    "elevar",
    "inflação persistente",
    "juros elevados",
    "perseverança",
    "persistência inflacionária",
    "pressões inflacionárias",
    "restritiva",
    "restritivo",
    "risco inflacionário",
    "riscos altistas",
)
LEXICO_DOVISH = (
    "acomodação",
    "afrouxamento",
    "atividade fraca",
    "desaceleração",
    "desinflação",
    "flexibilização",
    "hiato negativo",
    "inflação benigna",
    "ociosidade",
    "queda da inflação",
    "redução",
    "reduzir",
    "riscos baixistas",
    "suavização",
    "taxa menor",
)


class TomAta(BaseModel):
    """Saida estruturada para o indice de tom de uma ata."""

    score: float = Field(
        ge=-3.0,
        le=3.0,
        description=(
            "Pontuacao do tom da ata na escala de -3.0 a +3.0: "
            "valores negativos indicam tom dovish, valores positivos indicam "
            "tom hawkish e zero indica tom neutro."
        ),
    )


INSTRUCOES_SISTEMA = """\
Você é um economista especializado em política monetária do Banco Central do Brasil.

Sua tarefa é avaliar APENAS o tom implícito nas seções de diagnóstico,
conjuntura, cenários e balanço de riscos da ata do Copom. NÃO se baseie na
decisão de taxa já anunciada, nem em votos, placar ou descrição operacional da
decisão.

Foque especialmente em:
- inflação corrente e prospectiva;
- ancoragem ou desancoragem das expectativas;
- balanço de riscos para inflação e atividade;
- sinais de forward guidance, cautela, perseverança ou abertura para flexibilização.

Retorne um score numérico de -3.0 a +3.0:
- -3.0 = fortemente dovish: forte sinal de flexibilização, inflação muito benigna,
  riscos baixistas dominantes ou preocupação acentuada com atividade;
- -2.0 = dovish: tom claramente favorável a juros menores, desinflação confortável
  ou riscos inflacionários bem contidos;
- -1.0 = levemente dovish: inclinação moderada a flexibilização ou avaliação
  ligeiramente benigna do cenário;
- 0.0 = neutro/data-dependent: tom balanceado, dependente dos dados, sem viés claro
  para aperto ou flexibilização;
- +1.0 = levemente hawkish: cautela moderada, riscos inflacionários presentes ou
  alguma preocupação com expectativas;
- +2.0 = hawkish: tom claramente restritivo, preocupação relevante com inflação,
  expectativas ou balanço de riscos assimétrico para cima;
- +3.0 = fortemente hawkish: sinal forte de aperto ou manutenção contracionista,
  desancoragem relevante, riscos inflacionários dominantes ou guidance muito duro.

Use valores intermediários, como -1.5 ou +0.5, quando o tom for ambíguo ou ficar
entre duas âncoras. Seja consistente: atas parecidas devem receber scores
próximos.
"""


PROMPT_TOM_ATA = """\
{instrucoes_sistema}

Retorne apenas a saída estruturada definida pelo schema.

Ata:
{texto_ata}
"""


def criar_gemini_tom_ata(
    model: str | None = None,
    temperature: float = 0,
    api_key: str | None = None,
):
    """Cria o Gemini com saida estruturada TomAta, sem parsing textual fragil."""
    load_dotenv(dotenv_path=Path(".env"))

    kwargs = {
        "model": model or os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
        "temperature": temperature,
    }
    if api_key is not None:
        kwargs["api_key"] = api_key

    llm = ChatGoogleGenerativeAI(**kwargs)
    return llm.with_structured_output(TomAta)


def criar_claude_tom_ata(
    model: str = "claude-haiku-4-5",
    temperature: float = 0,
    api_key: str | None = None,
):
    """Cria o Claude com saida estruturada TomAta, sem parsing textual fragil."""
    load_dotenv(dotenv_path=Path(".env"))

    kwargs = {
        "model_name": model,
        "temperature": temperature,
        "max_tokens_to_sample": 128,
    }
    if api_key is not None:
        kwargs["api_key"] = api_key

    llm = ChatAnthropic(**kwargs)
    return llm.with_structured_output(TomAta)


def criar_openai_tom_ata(
    model: str = "gpt-4.1-mini",
    temperature: float = 0,
    api_key: str | None = None,
):
    """Cria o OpenAI com saida estruturada TomAta via tool calling nativo."""
    load_dotenv(dotenv_path=Path(".env"))

    kwargs = {"model": model, "temperature": temperature}
    if api_key is not None:
        kwargs["api_key"] = api_key

    llm = ChatOpenAI(**kwargs)
    return llm.with_structured_output(TomAta)


def pontuar_tom_ata_gemini(texto_ata: str) -> TomAta:
    """Pontua uma ata com Gemini e retorna uma instancia validada de TomAta."""
    gemini = criar_gemini_tom_ata()
    return gemini.invoke(
        PROMPT_TOM_ATA.format(
            instrucoes_sistema=INSTRUCOES_SISTEMA,
            texto_ata=texto_ata,
        )
    )


def pontuar_tom_ata_claude(texto_ata: str) -> TomAta:
    """Pontua uma ata com Claude e retorna uma instancia validada de TomAta."""
    claude = criar_claude_tom_ata()
    return claude.invoke(mensagens_claude_tom_ata(texto_ata))


def pontuar_tom_ata_openai(texto_ata: str) -> TomAta:
    """Pontua uma ata com OpenAI e retorna uma instancia validada de TomAta."""
    openai = criar_openai_tom_ata()
    return openai.invoke(
        PROMPT_TOM_ATA.format(
            instrucoes_sistema=INSTRUCOES_SISTEMA,
            texto_ata=texto_ata,
        )
    )


def pontuar_atas_gemini_com_cache(
    documentos: Iterable[Document],
    cache_path: Path | str = SCORES_GEMINI_CACHE,
) -> pd.DataFrame:
    """Pontua atas com Gemini, reaproveitando cache incremental em CSV."""
    cache_path = Path(cache_path)
    cache = carregar_scores_cache(cache_path)
    reunioes_em_cache = set(cache["nro_reuniao"].astype(int))
    novos_scores: list[dict[str, object]] = []
    gemini = None

    documentos_ordenados = sorted(
        documentos,
        key=lambda doc: int(doc.metadata["nro_reuniao"]),
    )

    for posicao, documento in enumerate(documentos_ordenados, start=1):
        nro_reuniao = int(documento.metadata["nro_reuniao"])
        data = documento.metadata.get("data")

        if nro_reuniao in reunioes_em_cache:
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: cache")
            continue

        print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: chamando Gemini")
        try:
            if gemini is None:
                gemini = criar_gemini_tom_ata().with_retry(
                    wait_exponential_jitter=True,
                    stop_after_attempt=6,
                )

            resposta = gemini.invoke(
                PROMPT_TOM_ATA.format(
                    instrucoes_sistema=INSTRUCOES_SISTEMA,
                    texto_ata=documento.page_content,
                )
            )
            score = clip_score(resposta.score)
            novos_scores.append(
                {
                    "nro_reuniao": nro_reuniao,
                    "data": data,
                    "score": score,
                }
            )
            reunioes_em_cache.add(nro_reuniao)
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: score={score:.2f}")
        except Exception as exc:
            # O render do Quarto deve continuar mesmo se uma chamada falhar; a
            # ata fica ausente do CSV e sera tentada novamente no proximo run.
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: erro Gemini: {exc}")

    if novos_scores:
        cache = pd.concat([cache, pd.DataFrame(novos_scores)], ignore_index=True)
        cache = (
            cache.drop_duplicates(subset=["nro_reuniao"], keep="last")
            .sort_values("nro_reuniao")
            .reset_index(drop=True)
        )
        salvar_scores_cache(cache_path, cache)
        print(f"Cache atualizado: {cache_path} ({len(novos_scores)} score(s) novo(s))")
    else:
        print("Nenhum score novo; cache nao foi regravado.")

    return cache


def pontuar_atas_openai_com_cache(
    documentos: Iterable[Document],
    cache_path: Path | str = SCORES_OPENAI_CACHE,
) -> pd.DataFrame:
    """Pontua atas com OpenAI, reaproveitando cache incremental em CSV."""
    cache_path = Path(cache_path)
    cache = carregar_scores_cache(cache_path)
    reunioes_em_cache = set(cache["nro_reuniao"].astype(int))
    novos_scores: list[dict[str, object]] = []
    openai = None

    documentos_ordenados = sorted(
        documentos,
        key=lambda doc: int(doc.metadata["nro_reuniao"]),
    )

    for posicao, documento in enumerate(documentos_ordenados, start=1):
        nro_reuniao = int(documento.metadata["nro_reuniao"])
        data = documento.metadata.get("data")

        if nro_reuniao in reunioes_em_cache:
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: cache")
            continue

        print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: chamando OpenAI")
        try:
            if openai is None:
                openai = criar_openai_tom_ata().with_retry(
                    wait_exponential_jitter=True,
                    stop_after_attempt=6,
                )

            resposta = openai.invoke(
                PROMPT_TOM_ATA.format(
                    instrucoes_sistema=INSTRUCOES_SISTEMA,
                    texto_ata=documento.page_content,
                )
            )
            score = clip_score(resposta.score)
            novos_scores.append(
                {
                    "nro_reuniao": nro_reuniao,
                    "data": data,
                    "score": score,
                }
            )
            reunioes_em_cache.add(nro_reuniao)
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: score={score:.2f}")
        except Exception as exc:
            # O render do Quarto deve continuar mesmo se uma chamada falhar; a
            # ata fica ausente do CSV e sera tentada novamente no proximo run.
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: erro OpenAI: {exc}")

    if novos_scores:
        cache = pd.concat([cache, pd.DataFrame(novos_scores)], ignore_index=True)
        cache = (
            cache.drop_duplicates(subset=["nro_reuniao"], keep="last")
            .sort_values("nro_reuniao")
            .reset_index(drop=True)
        )
        salvar_scores_cache(cache_path, cache)
        print(f"Cache atualizado: {cache_path} ({len(novos_scores)} score(s) novo(s))")
    else:
        print("Nenhum score novo; cache nao foi regravado.")

    return cache


def pontuar_atas_claude_com_cache(
    documentos: Iterable[Document],
    cache_path: Path | str = SCORES_CLAUDE_CACHE,
) -> pd.DataFrame:
    """Pontua atas com Claude, reaproveitando cache incremental em CSV."""
    cache_path = Path(cache_path)
    cache = carregar_scores_cache(cache_path)
    reunioes_em_cache = set(cache["nro_reuniao"].astype(int))
    novos_scores: list[dict[str, object]] = []
    claude = None

    documentos_ordenados = sorted(
        documentos,
        key=lambda doc: int(doc.metadata["nro_reuniao"]),
    )

    for posicao, documento in enumerate(documentos_ordenados, start=1):
        nro_reuniao = int(documento.metadata["nro_reuniao"])
        data = documento.metadata.get("data")

        if nro_reuniao in reunioes_em_cache:
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: cache")
            continue

        print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: chamando Claude")
        try:
            if claude is None:
                claude = criar_claude_tom_ata().with_retry(
                    wait_exponential_jitter=True,
                    stop_after_attempt=6,
                )

            resposta = claude.invoke(mensagens_claude_tom_ata(documento.page_content))
            score = clip_score(resposta.score)
            novos_scores.append(
                {
                    "nro_reuniao": nro_reuniao,
                    "data": data,
                    "score": score,
                }
            )
            reunioes_em_cache.add(nro_reuniao)
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: score={score:.2f}")
        except Exception as exc:
            # O render do Quarto deve continuar mesmo se uma chamada falhar; a
            # ata fica ausente do CSV e sera tentada novamente no proximo run.
            print(f"[{posicao}/{len(documentos_ordenados)}] Ata {nro_reuniao}: erro Claude: {exc}")

    if novos_scores:
        cache = pd.concat([cache, pd.DataFrame(novos_scores)], ignore_index=True)
        cache = (
            cache.drop_duplicates(subset=["nro_reuniao"], keep="last")
            .sort_values("nro_reuniao")
            .reset_index(drop=True)
        )
        salvar_scores_cache(cache_path, cache)
        print(f"Cache atualizado: {cache_path} ({len(novos_scores)} score(s) novo(s))")
    else:
        print("Nenhum score novo; cache nao foi regravado.")

    return cache


def mensagens_claude_tom_ata(texto_ata: str) -> list[SystemMessage | HumanMessage]:
    """Monta mensagens do Claude com prompt caching no bloco de sistema."""
    return [
        SystemMessage(
            content=[
                {
                    "type": "text",
                    "text": INSTRUCOES_SISTEMA,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        ),
        HumanMessage(
            content=(
                "Retorne apenas a saída estruturada definida pelo schema.\n\n"
                f"Ata:\n{texto_ata}"
            )
        ),
    ]


def montar_tabela_scores_provedores(
    base_reunioes_selic: pd.DataFrame,
    documentos_lexico: Iterable[Document] | None = None,
    gemini_cache_path: Path | str = SCORES_GEMINI_CACHE,
    claude_cache_path: Path | str = SCORES_CLAUDE_CACHE,
    openai_cache_path: Path | str = SCORES_OPENAI_CACHE,
) -> pd.DataFrame:
    """Monta tabela unica com Selic, LLMs e baseline lexico opcional."""
    colunas_base = ["nro_reuniao", "data_reuniao", "variacao_selic_pp"]
    tabela = base_reunioes_selic[colunas_base].copy()

    caches = {
        "score_gemini": Path(gemini_cache_path),
        "score_claude": Path(claude_cache_path),
        "score_openai": Path(openai_cache_path),
    }

    for nome_coluna, cache_path in caches.items():
        scores = carregar_scores_cache(cache_path).rename(columns={"score": nome_coluna})
        tabela = tabela.merge(
            scores[["nro_reuniao", nome_coluna]],
            on="nro_reuniao",
            how="left",
        )

    if documentos_lexico is not None:
        lexico = pontuar_atas_lexico(documentos_lexico)
        tabela = tabela.merge(
            lexico[["nro_reuniao", "score_lexico", "n_hawkish", "n_dovish"]],
            on="nro_reuniao",
            how="left",
        )

    return tabela.sort_values("nro_reuniao").reset_index(drop=True)


def pontuar_atas_lexico(documentos: Iterable[Document]) -> pd.DataFrame:
    """Calcula baseline lexico simples, sem cache, para cada ata."""
    colunas = ["nro_reuniao", "data", "n_hawkish", "n_dovish", "score_lexico"]
    linhas = []
    for documento in documentos:
        n_hawkish = contar_termos_lexico(documento.page_content, LEXICO_HAWKISH)
        n_dovish = contar_termos_lexico(documento.page_content, LEXICO_DOVISH)
        denominador = n_hawkish + n_dovish
        score = 0.0 if denominador == 0 else 3.0 * (n_hawkish - n_dovish) / denominador

        linhas.append(
            {
                "nro_reuniao": int(documento.metadata["nro_reuniao"]),
                "data": documento.metadata.get("data"),
                "n_hawkish": n_hawkish,
                "n_dovish": n_dovish,
                "score_lexico": clip_score(score),
            }
        )

    if not linhas:
        return pd.DataFrame(columns=colunas)

    return pd.DataFrame(linhas, columns=colunas).sort_values("nro_reuniao").reset_index(drop=True)


def contar_termos_lexico(texto: str, lexico: Iterable[str]) -> int:
    """Conta ocorrencias de termos unigramas ou expressoes no texto normalizado."""
    texto_normalizado = normalizar_texto_lexico(texto)
    total = 0
    for termo in lexico:
        termo_normalizado = normalizar_texto_lexico(termo)
        padrao = rf"(?<!\w){re.escape(termo_normalizado)}(?!\w)"
        total += len(re.findall(padrao, texto_normalizado))
    return total


def normalizar_texto_lexico(texto: str) -> str:
    """Normaliza caixa e espacos para contagem transparente do baseline."""
    texto = texto.lower()
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def carregar_scores_cache(cache_path: Path) -> pd.DataFrame:
    """Carrega um cache de scores, se existir."""
    colunas = ["nro_reuniao", "data", "score"]
    if not cache_path.exists():
        return pd.DataFrame(columns=colunas)

    cache = pd.read_csv(cache_path)
    for coluna in colunas:
        if coluna not in cache.columns:
            cache[coluna] = pd.NA

    cache = cache[colunas].dropna(subset=["nro_reuniao", "score"])
    cache["nro_reuniao"] = cache["nro_reuniao"].astype(int)
    cache["score"] = cache["score"].astype(float).clip(-3.0, 3.0)
    return cache.sort_values("nro_reuniao").reset_index(drop=True)


def salvar_scores_cache(cache_path: Path, cache: pd.DataFrame) -> None:
    """Salva o cache CSV com colunas estaveis para auditoria."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache[["nro_reuniao", "data", "score"]].to_csv(cache_path, index=False)


def clip_score(score: float) -> float:
    """Garante que qualquer retorno numerico fique dentro da escala do estudo."""
    return float(max(-3.0, min(3.0, score)))
