"""Calibracao OLS dos indices de tom contra variacao da Selic."""

from __future__ import annotations

from itertools import combinations
import math

import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm


COLUNA_Y = "variacao_selic_pp"
COLUNAS_SCORE = {
    "gemini": "score_gemini",
    "claude": "score_claude",
    "openai": "score_openai",
    "lexico": "score_lexico",
}


def calibrar_modelos_ols(
    tabela_scores: pd.DataFrame,
    coluna_y: str = COLUNA_Y,
    colunas_score: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Calibra uma OLS por modelo e monta tabela unica de resultados."""
    colunas_score = colunas_score or COLUNAS_SCORE
    resultados = []

    for modelo, coluna_score in colunas_score.items():
        resultado = calibrar_modelo_ols(tabela_scores, modelo, coluna_score, coluna_y)
        if resultado is not None:
            resultados.append(resultado)

    return pd.DataFrame(resultados)


def avaliar_robustez(
    tabela_scores: pd.DataFrame,
    coluna_y: str = COLUNA_Y,
    colunas_score: dict[str, str] | None = None,
    n_holdout: int = 6,
    treino_minimo_walk_forward: int = 20,
) -> dict[str, pd.DataFrame]:
    """Retorna as tres tabelas de robustez: in-sample, holdout e walk-forward."""
    return {
        "in_sample": calibrar_modelos_ols(tabela_scores, coluna_y, colunas_score),
        "holdout": avaliar_holdout_modelos(
            tabela_scores,
            coluna_y=coluna_y,
            colunas_score=colunas_score,
            n_holdout=n_holdout,
        ),
        "walk_forward": avaliar_walk_forward_modelos(
            tabela_scores,
            coluna_y=coluna_y,
            colunas_score=colunas_score,
            treino_minimo=treino_minimo_walk_forward,
        ),
    }


def calibrar_modelo_ols(
    tabela_scores: pd.DataFrame,
    modelo: str,
    coluna_score: str,
    coluna_y: str = COLUNA_Y,
) -> dict[str, float | int | str] | None:
    """Estima variacao_Selic(t) = alpha + beta * score(t) + erro(t)."""
    dados = tabela_scores[["nro_reuniao", coluna_y, coluna_score]].dropna().copy()
    if len(dados) < 3 or dados[coluna_score].nunique() < 2:
        return None

    y = dados[coluna_y].astype(float)
    x = sm.add_constant(dados[coluna_score].astype(float), has_constant="add")
    ajuste = sm.OLS(y, x).fit()
    ic_beta = ajuste.conf_int(alpha=0.05).loc[coluna_score]

    return {
        "modelo": modelo,
        "n_obs": int(ajuste.nobs),
        "alpha_hat": ajuste.params["const"],
        "beta_hat": ajuste.params[coluna_score],
        "std_error_beta": ajuste.bse[coluna_score],
        "t_beta": ajuste.tvalues[coluna_score],
        "p_value_beta": ajuste.pvalues[coluna_score],
        "beta_ic95_inf": ic_beta[0],
        "beta_ic95_sup": ic_beta[1],
        "r2": ajuste.rsquared,
        "r2_ajustado": ajuste.rsquared_adj,
    }


def avaliar_holdout_modelos(
    tabela_scores: pd.DataFrame,
    coluna_y: str = COLUNA_Y,
    colunas_score: dict[str, str] | None = None,
    n_holdout: int = 6,
) -> pd.DataFrame:
    """Calibra no treino e mede RMSE/MAE nas ultimas n reunioes."""
    colunas_score = colunas_score or COLUNAS_SCORE
    resultados = []

    for modelo, coluna_score in colunas_score.items():
        resultado = avaliar_holdout_modelo(
            tabela_scores=tabela_scores,
            modelo=modelo,
            coluna_score=coluna_score,
            coluna_y=coluna_y,
            n_holdout=n_holdout,
        )
        if resultado is not None:
            resultados.append(resultado)

    return pd.DataFrame(resultados)


def avaliar_holdout_modelo(
    tabela_scores: pd.DataFrame,
    modelo: str,
    coluna_score: str,
    coluna_y: str = COLUNA_Y,
    n_holdout: int = 6,
) -> dict[str, float | int | str] | None:
    """Avalia um modelo em holdout temporal nas ultimas reunioes disponiveis."""
    dados = preparar_dados_modelo(tabela_scores, coluna_y, coluna_score)
    if len(dados) <= n_holdout + 2:
        return None

    treino = dados.iloc[:-n_holdout].copy()
    teste = dados.iloc[-n_holdout:].copy()
    if treino[coluna_score].nunique() < 2:
        return None

    ajuste = ajustar_ols(treino, coluna_y, coluna_score)
    pred = prever_ols(ajuste, teste[coluna_score])
    metricas = calcular_metricas_erro(teste[coluna_y], pred)

    return {
        "modelo": modelo,
        "n_treino": len(treino),
        "n_teste": len(teste),
        "primeira_reuniao_teste": int(teste["nro_reuniao"].iloc[0]),
        "ultima_reuniao_teste": int(teste["nro_reuniao"].iloc[-1]),
        "alpha_hat_treino": ajuste.params["const"],
        "beta_hat_treino": ajuste.params[coluna_score],
        "rmse": metricas["rmse"],
        "mae": metricas["mae"],
    }


def avaliar_walk_forward_modelos(
    tabela_scores: pd.DataFrame,
    coluna_y: str = COLUNA_Y,
    colunas_score: dict[str, str] | None = None,
    treino_minimo: int = 20,
) -> pd.DataFrame:
    """Avalia modelos por janela expansiva temporal."""
    colunas_score = colunas_score or COLUNAS_SCORE
    resultados = []

    for modelo, coluna_score in colunas_score.items():
        resultado = avaliar_walk_forward_modelo(
            tabela_scores=tabela_scores,
            modelo=modelo,
            coluna_score=coluna_score,
            coluna_y=coluna_y,
            treino_minimo=treino_minimo,
        )
        if resultado is not None:
            resultados.append(resultado)

    return pd.DataFrame(resultados)


def avaliar_walk_forward_modelo(
    tabela_scores: pd.DataFrame,
    modelo: str,
    coluna_score: str,
    coluna_y: str = COLUNA_Y,
    treino_minimo: int = 20,
) -> dict[str, float | int | str] | None:
    """Treina em 1..t-1 e preve t, varrendo toda a amostra disponivel."""
    dados = preparar_dados_modelo(tabela_scores, coluna_y, coluna_score)
    if len(dados) <= treino_minimo:
        return None

    previsoes = []
    for indice_teste in range(treino_minimo, len(dados)):
        treino = dados.iloc[:indice_teste].copy()
        teste = dados.iloc[[indice_teste]].copy()
        if treino[coluna_score].nunique() < 2:
            continue

        ajuste = ajustar_ols(treino, coluna_y, coluna_score)
        pred = prever_ols(ajuste, teste[coluna_score]).iloc[0]
        previsoes.append(
            {
                "nro_reuniao": int(teste["nro_reuniao"].iloc[0]),
                "observado": float(teste[coluna_y].iloc[0]),
                "previsto": float(pred),
                "erro": float(teste[coluna_y].iloc[0] - pred),
            }
        )

    if not previsoes:
        return None

    previsoes_df = pd.DataFrame(previsoes)
    metricas = calcular_metricas_erro(previsoes_df["observado"], previsoes_df["previsto"])

    return {
        "modelo": modelo,
        "treino_minimo": treino_minimo,
        "n_pred": len(previsoes_df),
        "primeira_reuniao_prevista": int(previsoes_df["nro_reuniao"].iloc[0]),
        "ultima_reuniao_prevista": int(previsoes_df["nro_reuniao"].iloc[-1]),
        "rmse": metricas["rmse"],
        "mae": metricas["mae"],
    }


def comparar_betas_modelos(
    tabela_scores: pd.DataFrame,
    coluna_y: str = COLUNA_Y,
    colunas_score: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Testa diferencas entre betas usando dados empilhados e cluster por reuniao."""
    colunas_score = colunas_score or COLUNAS_SCORE
    resultados = []

    for modelo_base, modelo_comparado in combinations(colunas_score.keys(), 2):
        resultado = comparar_betas_par(
            tabela_scores=tabela_scores,
            modelo_base=modelo_base,
            coluna_score_base=colunas_score[modelo_base],
            modelo_comparado=modelo_comparado,
            coluna_score_comparado=colunas_score[modelo_comparado],
            coluna_y=coluna_y,
        )
        if resultado is not None:
            resultados.append(resultado)

    return pd.DataFrame(resultados)


def comparar_betas_par(
    tabela_scores: pd.DataFrame,
    modelo_base: str,
    coluna_score_base: str,
    modelo_comparado: str,
    coluna_score_comparado: str,
    coluna_y: str = COLUNA_Y,
) -> dict[str, float | int | str | bool] | None:
    """Compara beta de dois modelos por interacao score:modelo."""
    dados = tabela_scores[
        ["nro_reuniao", coluna_y, coluna_score_base, coluna_score_comparado]
    ].dropna()
    if len(dados) < 3:
        return None

    empilhado = pd.concat(
        [
            dados[["nro_reuniao", coluna_y]]
            .assign(modelo=modelo_base, score=dados[coluna_score_base].astype(float)),
            dados[["nro_reuniao", coluna_y]]
            .assign(
                modelo=modelo_comparado,
                score=dados[coluna_score_comparado].astype(float),
            ),
        ],
        ignore_index=True,
    )
    if empilhado["score"].nunique() < 2:
        return None

    # A interacao testa diretamente se a inclinacao do segundo modelo difere da
    # inclinacao do modelo-base; o cluster por reuniao respeita o pareamento.
    ajuste = smf.ols("variacao_selic_pp ~ score * C(modelo)", data=empilhado).fit(
        cov_type="cluster",
        cov_kwds={"groups": empilhado["nro_reuniao"]},
    )

    termo_interacao = f"score:C(modelo)[T.{modelo_comparado}]"
    if termo_interacao not in ajuste.params:
        return None

    ic = ajuste.conf_int(alpha=0.05).loc[termo_interacao]
    return {
        "modelo_base": modelo_base,
        "modelo_comparado": modelo_comparado,
        "n_reunioes_pareadas": int(dados["nro_reuniao"].nunique()),
        "diff_beta_comparado_menos_base": ajuste.params[termo_interacao],
        "std_error_diff": ajuste.bse[termo_interacao],
        "t_diff": ajuste.tvalues[termo_interacao],
        "p_value_diff": ajuste.pvalues[termo_interacao],
        "diff_ic95_inf": ic[0],
        "diff_ic95_sup": ic[1],
        "diferenca_robusta_5pct": bool(ajuste.pvalues[termo_interacao] < 0.05),
    }


def preparar_dados_modelo(
    tabela_scores: pd.DataFrame,
    coluna_y: str,
    coluna_score: str,
) -> pd.DataFrame:
    """Seleciona dados validos e ordena temporalmente por reuniao."""
    dados = tabela_scores[["nro_reuniao", coluna_y, coluna_score]].dropna().copy()
    dados["nro_reuniao"] = dados["nro_reuniao"].astype(int)
    dados[coluna_y] = dados[coluna_y].astype(float)
    dados[coluna_score] = dados[coluna_score].astype(float)
    return dados.sort_values("nro_reuniao").reset_index(drop=True)


def ajustar_ols(
    dados: pd.DataFrame,
    coluna_y: str,
    coluna_score: str,
):
    """Ajusta OLS com constante para uma coluna de score."""
    y = dados[coluna_y].astype(float)
    x = sm.add_constant(dados[coluna_score].astype(float), has_constant="add")
    return sm.OLS(y, x).fit()


def prever_ols(ajuste, score: pd.Series) -> pd.Series:
    """Gera previsoes preservando constante e alinhamento de colunas."""
    x_pred = pd.DataFrame(
        {
            "const": 1.0,
            ajuste.model.exog_names[1]: score.astype(float).to_numpy(),
        },
        index=score.index,
    )
    return ajuste.predict(x_pred)


def calcular_metricas_erro(observado: pd.Series, previsto: pd.Series) -> dict[str, float]:
    """Calcula RMSE e MAE para previsoes fora da amostra."""
    erro = observado.astype(float).to_numpy() - previsto.astype(float).to_numpy()
    rmse = math.sqrt(float((erro**2).mean()))
    mae = float(abs(erro).mean())
    return {"rmse": rmse, "mae": mae}
