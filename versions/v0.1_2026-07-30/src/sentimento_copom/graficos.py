"""Graficos do indice de tom das atas do Copom."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib_cache").resolve()))

from plotnine import (
    aes,
    element_blank,
    element_line,
    element_text,
    geom_hline,
    geom_line,
    geom_point,
    ggplot,
    labs,
    scale_color_manual,
    scale_x_datetime,
    theme,
    theme_minimal,
)


PROVEDORES_LLM = {
    "gemini": "Gemini",
    "claude": "Claude",
    "openai": "OpenAI",
}

# Paleta curta inspirada no estilo visual da Análise Macro: azul institucional,
# vermelho escuro e amarelo/dourado para contraste entre séries.
PALETA_ANALISE_MACRO = {
    "Gemini": "#282f6b",
    "Claude": "#b22200",
    "OpenAI": "#eace3f",
}


def salvar_graficos_tom(
    tabela_scores: pd.DataFrame,
    tabela_calibracao: pd.DataFrame,
    diretorio_saida: Path | str = "figures",
) -> dict[str, Path]:
    """Salva os dois PNGs do exercicio e retorna os caminhos gerados."""
    diretorio_saida = Path(diretorio_saida)
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    caminhos = {
        "indice_calibrado_pp": diretorio_saida / "indice_tom_calibrado_pp.png",
        "zscore_tom": diretorio_saida / "zscore_tom_comunicacao.png",
    }

    grafico_indice_tom_calibrado(tabela_scores, tabela_calibracao).save(
        caminhos["indice_calibrado_pp"],
        width=10,
        height=5.8,
        dpi=150,
        verbose=False,
    )
    grafico_zscore_tom(tabela_scores).save(
        caminhos["zscore_tom"],
        width=10,
        height=5.8,
        dpi=150,
        verbose=False,
    )

    return caminhos


def grafico_indice_tom_calibrado(
    tabela_scores: pd.DataFrame,
    tabela_calibracao: pd.DataFrame,
):
    """Grafico do score dos LLMs convertido para p.p. pela calibracao OLS."""
    dados = preparar_indice_calibrado(tabela_scores, tabela_calibracao)

    return (
        ggplot(dados, aes("data_reuniao", "indice_tom_pp", color="provedor"))
        + geom_hline(yintercept=0, linetype="dashed", color="#6b7280", size=0.6)
        + geom_line(size=1.1)
        + geom_point(size=2.2)
        + scale_color_manual(values=PALETA_ANALISE_MACRO)
        + scale_x_datetime(date_breaks="1 year", date_labels="%Y")
        + labs(
            title="Índice de Tom calibrado em p.p.",
            subtitle="Estimativa da variação da Selic implícita no tom das atas do Copom",
            x="Data da reunião",
            y="Índice calibrado em pontos percentuais",
            color="Provedor",
        )
        + tema_analise_macro()
    )


def grafico_zscore_tom(tabela_scores: pd.DataFrame):
    """Grafico do z-score do tom de cada LLM ao longo do tempo."""
    dados = preparar_zscore_tom(tabela_scores)

    return (
        ggplot(dados, aes("data_reuniao", "zscore_tom", color="provedor"))
        + geom_hline(yintercept=0, linetype="dashed", color="#6b7280", size=0.6)
        + geom_line(size=1.1)
        + geom_point(size=2.2)
        + scale_color_manual(values=PALETA_ANALISE_MACRO)
        + scale_x_datetime(date_breaks="1 year", date_labels="%Y")
        + labs(
            title="Surpresa de comunicação do Copom",
            subtitle="Z-score do tom por provedor",
            x="Data da reunião",
            y="Z-score do tom",
            color="Provedor",
        )
        + tema_analise_macro()
    )


def preparar_indice_calibrado(
    tabela_scores: pd.DataFrame,
    tabela_calibracao: pd.DataFrame,
) -> pd.DataFrame:
    """Converte scores dos LLMs para p.p. usando alpha e beta estimados."""
    dados = preparar_scores_llm_long(tabela_scores)
    parametros = tabela_calibracao[["modelo", "alpha_hat", "beta_hat"]].copy()
    parametros = parametros[parametros["modelo"].isin(PROVEDORES_LLM)]

    dados = dados.merge(parametros, on="modelo", how="inner")
    dados["indice_tom_pp"] = dados["alpha_hat"] + dados["beta_hat"] * dados["score"]
    dados["provedor"] = dados["modelo"].map(PROVEDORES_LLM)
    return dados.dropna(subset=["indice_tom_pp"]).reset_index(drop=True)


def preparar_zscore_tom(tabela_scores: pd.DataFrame) -> pd.DataFrame:
    """Calcula z-score dos scores por provedor LLM."""
    dados = preparar_scores_llm_long(tabela_scores)
    dados["zscore_tom"] = dados.groupby("modelo")["score"].transform(
        lambda serie: (serie - serie.mean()) / serie.std(ddof=1)
    )
    dados["provedor"] = dados["modelo"].map(PROVEDORES_LLM)
    return dados.dropna(subset=["zscore_tom"]).reset_index(drop=True)


def preparar_scores_llm_long(tabela_scores: pd.DataFrame) -> pd.DataFrame:
    """Transforma score_gemini/claude/openai para formato longo."""
    colunas = ["nro_reuniao", "data_reuniao", *score_columns_llm()]
    dados = tabela_scores[colunas].copy()
    dados["data_reuniao"] = pd.to_datetime(dados["data_reuniao"])

    longo = dados.melt(
        id_vars=["nro_reuniao", "data_reuniao"],
        value_vars=score_columns_llm(),
        var_name="modelo",
        value_name="score",
    )
    longo["modelo"] = longo["modelo"].str.replace("score_", "", regex=False)
    return longo.dropna(subset=["score"]).sort_values(["modelo", "data_reuniao"])


def score_columns_llm() -> list[str]:
    """Colunas de score dos LLMs; o baseline fica fora dos graficos."""
    return [f"score_{modelo}" for modelo in PROVEDORES_LLM]


def tema_analise_macro():
    """Tema limpo para graficos em estilo ggplot com rotulos em portugues."""
    return (
        theme_minimal(base_size=12)
        + theme(
            figure_size=(10, 5.8),
            plot_title=element_text(weight="bold", size=15),
            plot_subtitle=element_text(size=11, color="#4b5563"),
            axis_title=element_text(size=11),
            axis_text=element_text(size=10, color="#374151"),
            legend_title=element_text(weight="bold"),
            legend_position="bottom",
            panel_grid_minor=element_blank(),
            panel_grid_major=element_line(color="#e5e7eb", size=0.5),
        )
    )


def salvar_graficos_silencioso(*args, **kwargs) -> dict[str, Path]:
    """Wrapper para chunks Quarto que devem salvar PNGs sem mensagens."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return salvar_graficos_tom(*args, **kwargs)
