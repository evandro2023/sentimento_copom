# Sentimento Copom

## Objetivo

Construir um Indice de Tom das atas do Copom em escala de -3 a +3, em que valores negativos indicam tom dovish e valores positivos indicam tom hawkish. O indice sera calibrado contra a variacao da Selic e, na rodada atual, comparara dois LLMs em paralelo (Claude e OpenAI) com um baseline lexico. O Gemini permanece previsto para rodada futura, quando a quota/acesso do projeto Google estiver resolvida.

## Fontes de dados

- Atas do Copom: API do Banco Central do Brasil em `bcb.gov.br`.
- Selic meta: serie SGS 432 do Banco Central do Brasil.

## Metodologia

O projeto seguira a metodologia CRISP-DM:

1. Entendimento do negocio: definir o conceito operacional de tom hawkish/dovish, a escala de -3 a +3 e a relacao esperada com decisoes ou variacoes da Selic.
2. Entendimento dos dados: mapear atas, datas das reunioes, serie SGS 432 e janelas de comparacao com a Selic.
3. Preparacao dos dados: coletar, limpar, versionar e estruturar textos das atas e dados da Selic em tabelas reproduziveis.
4. Modelagem: gerar escores com Claude, OpenAI e baseline lexico usando prompts e regras documentadas.
5. Avaliacao: comparar os indices com a variacao da Selic, verificar consistencia temporal, sensibilidade dos prompts e robustez do baseline.
6. Implantacao: entregar a pesquisa como um paper em Quarto, com codigo executavel, tabelas e figuras geradas a partir das celulas.

## Regra de ouro

Nunca inventar numero. Todo valor citado no texto, em tabelas, graficos, notas ou conclusoes deve vir de uma celula que roda e produz aquele valor de forma rastreavel.
