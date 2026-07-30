# Changelog

Todas as mudanças notáveis deste projeto serão documentadas neste arquivo.

O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/), e o versionamento segue a convenção do projeto:

- `major`: nova rodada metodológica.
- `minor`: novos achados ou próximos passos.
- `patch`: correções de prosa.

Cada release deve ter um snapshot em `versions/vX.Y_AAAA-MM-DD/`.

## [0.2] - 2026-07-30

### Alterado

- Escopo operacional da rodada atual limitado a Claude e OpenAI, mantendo Gemini fora da comparação padrão até a resolução de quota/acesso no Google.
- Tabelas, calibração e gráficos ajustados para comparar os dois LLMs ativos, preservando o baseline léxico como referência metodológica.

### Snapshot

- `versions/v0.2_2026-07-30/`

## [0.1] - 2026-07-30

### Adicionado

- Pipeline inicial de coleta das atas do Copom, recorte das seções A+B e cache incremental.
- Coleta/cache da meta Selic via SGS 432 e cálculo da variação em pontos percentuais.
- Schema `TomAta` com saída estruturada para Gemini, Claude e OpenAI.
- Loops de scoring incremental com caches por provedor.
- Baseline léxico hawkish/dovish em português.
- Calibração OLS, comparação de betas, holdout e walk-forward.
- Gráficos em `plotnine` para índice calibrado e z-score do tom.
- Paper técnico em Quarto + LaTeX com tabelas `booktabs` e `threeparttable`.
- Duas edições paralelas do paper: base auditável e pública.

### Snapshot

- `versions/v0.1_2026-07-30/`
