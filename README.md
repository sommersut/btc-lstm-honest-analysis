# BTC LSTM — Honest Analysis

Quatro tentativas honestas de extrair sinal do BTC com LSTM. Direção (sobe/desce) não tem edge. Magnitude (volatilidade) tem — e vira `Sharpe +0.18` a `+0.28` acima de Buy & Hold via sizing.

O notebook é tanto uma referência metodológica (como avaliar uma estratégia sem se enganar) quanto um estudo de caso de quatro hipóteses testadas até encontrar a única que sobrevive.

---

## TL;DR

| Fase | Hipótese | Veredicto | Métrica |
|---|---|---|---|
| **1** | LSTM prevê direção do BTC com features técnicas | Zero edge | Accuracy 49.6%, Sharpe pós-custos +0.01 |
| **3** | Adicionar SPX, NDX, VIX, DXY, ouro, Fear & Greed melhora previsão de direção | Zero edge (piorou) | Accuracy 49.8%, Sharpe pós-custos −0.12 |
| **Stress test direção** | Defesa de 24.8% no holdout 2025-26 é sinal regime real? | Sorte de uma janela | Excess −73.5% em regime calmo, −38.6% em moderado |
| **4** | LSTM regressor prevê volatilidade futura melhor que GARCH | **Sinal real** | **Sharpe vol-target +0.77 vs BH +0.59** |
| **Stress test sizing** | Vol-targeted bate BH em todos os regimes? | **Robusto (2/3)** | Sharpe acima de BH em calmo, moderado E high stress |

**O único achado defensável: position sizing inverso à volatilidade prevista.** E mesmo aí, GARCH(1,1) bate BH em 4/4 eventos de stress nomeados — o ganho do deep learning sobre GARCH é marginal.

---

## Por que esse repositório existe

A maior parte do conteúdo "LSTM prevê BTC" público:

- Usa um único train/val split (sobreajuste cumulativo de hyperparams)
- Reporta accuracy bonita ignorando que "always up" baseline já dá ~50% no BTC
- Não inclui custos de transação
- Mostra equity curves sem comparar contra Buy & Hold
- Ignora variância de seeds

Este notebook fecha cada uma dessas lacunas:

1. **Walk-forward com janela expansiva** (27-28 folds de 60 dias cada)
2. **Multi-seed por fold** (5 seeds, ensemble por média de probs)
3. **Holdout final intocado** (últimos 180 dias)
4. **Três cenários de custo** (0, 5, 15 bps por lado)
5. **Critério binário de saída** em cada fase, com falha aberta
6. **Stress test multi-regime** + janelas de eventos nomeados (China ban, Terra/Luna, FTX, yen carry)
7. **Comparação obrigatória** contra Buy & Hold + baselines triviais (random, always-up, momentum, GARCH(1,1), EWMA, naive)

---

## Estrutura do notebook

Seções na ordem:

| § | Conteúdo |
|---|---|
| 1 | Coleta de dados via yfinance, cache parquet |
| 2 | Features técnicas (returns, vol multi-janela, RSI, SMA ratio, volume, drawdown_90) |
| 2.1 | Cross-asset (SPX, NDX, VIX, gold, DXY) + Fear & Greed |
| 3 | Walk-forward LSTM classificador (direção) |
| 4 | Baselines: random, always-up, momentum |
| 5 | Teste binomial + IC Wilson |
| 6 | Backtest com custos |
| 7 | Classification report |
| 7.5 | Calibração + accuracy-vs-cobertura |
| 7.6 | Holdout final intocado |
| 8 | Bootstrap |
| 9 | Conclusão Fase 1 (com critério binário) |
| 10 | Stress test multi-janela (Fases 1-3) |
| 11 | **Fase 4: target volatilidade** (LSTM regressor + GARCH + EWMA + naive) |
| 11.1 | Stress test do vol-targeted sizing |

---

## Como rodar

### Pré-requisitos

- Python 3.12+
- PyTorch ≥ 2.x (CUDA opcional mas recomendado — `~7 min` em GPU vs `~30 min` em CPU)

### Instalação

```bash
pip install -r requirements.txt
```

### Executar

Abra `BTC_Honest_Analysis.ipynb` em Jupyter/VS Code e rode todas as células. Tempo total ~7 min em GPU.

Os caches `btc_cache.parquet`, `macro_cache.parquet`, `fng_cache.parquet` estão no repo — primeira execução pula o download. Para forçar refresh, delete os parquets.

### Reprodutibilidade

- `END_DATE = '2026-05-01'` pinado no notebook → executar amanhã não muda resultados
- 5 seeds fixas por fold + `PYTHONHASHSEED=42` + `torch.manual_seed`
- Pequena variação residual esperada por não-determinismo de cuDNN (~±0.5% accuracy)

---

## Achado central — vol-targeted sizing

A estratégia que sobrevive a todos os critérios:

```
size_t = clip(TARGET_VOL / pred_vol_t, 0, max_leverage)
```

Onde `pred_vol_t` vem de LSTM (ou GARCH — diferença incremental). Operacionalmente:

| Parâmetro | Valor |
|---|---|
| `TARGET_VOL` | 2.5% diária |
| `max_leverage` | 2.0x |
| Direção | Long-only |
| Custos | 5 bps por mudança de tamanho |
| Refit GARCH | a cada 10 dias |

**Resultados walk-forward (1.620 dias, abr/2021 – out/2025):**

| Estratégia | Retorno total | Sharpe | Max DD | Vol anual |
|---|---|---|---|---|
| Buy & Hold | +117.3% | +0.59 | −76.6% | 56.6% |
| EWMA-target | +175.9% | +0.70 | −71.7% | 51.7% |
| GARCH-target | +159.9% | +0.70 | **−66.3%** | **44.9%** |
| **LSTM-target** | **+224.8%** | **+0.77** | −69.2% | 52.1% |

**Mecanismo:** o sizing aumenta posição quando vol prevista é baixa (mercado calmo) e reduz quando vol é alta. Ganho de Sharpe vem mais de "leverage when calm" que de "defend when stressed" — em high stress (DD < −30%), Sharpe LSTM e BH ficam quase idênticos (+0.45 vs +0.44).

---

## Limites honestos

Antes de copiar para uso real:

1. **R² da previsão de vol é ~9%** — clusterizada mas com muito ruído residual. Não esperar previsões precisas.
2. **GARCH bate LSTM em consistência** (4/4 vs 3/4 eventos nomeados). Para produção, GARCH é mais robusto e simples.
3. **Direção não é previsível neste setup.** Não tente reusar a parte de classificação.
4. **Período 2020-2026 inclui dois bull markets e dois bears.** Pode não generalizar para regimes inéditos.
5. **Sem custos de financiamento.** Em perpétuos com leverage real, funding rate destruiria parte do edge.
6. **BTC apenas.** Não foi testado em ETH, SOL etc.
7. **Antes de dinheiro real:** paper trading 3-6 meses + simular slippage realista + verificar que o sizing aguenta o mercado em que vai operar.

---

## Arquivos

```
.
├── BTC_Honest_Analysis.ipynb     # notebook principal (45 cells)
├── btc_cache.parquet             # BTC daily OHLCV (2020-2026)
├── macro_cache.parquet           # SPX, NDX, VIX, gold, DXY
├── fng_cache.parquet             # Fear & Greed Index (alternative.me)
├── btc_analysis_results.png      # equity curves + confusion matrix (Fase 1)
├── btc_calibration.png           # reliability curve + accuracy-vs-cobertura
├── btc_stress_test.png           # equity curves com regimes sombreados
├── btc_vol_forecast.png          # previsões de vol vs realizada
├── btc_vol_sizing.png            # equity curves do vol-targeted sizing
├── requirements.txt
└── README.md
```

---

## Bugs encontrados e fixados (lições)

1. **`scipy.stats.binom_test` deprecated** no SciPy ≥ 1.12 → trocado por `binomtest`.
2. **`yf.download` sem `end`** torna resultados não-reproduzíveis dia-a-dia → pinar.
3. **Último dia do holdout sem next-day return** quebrava alinhamento com `position_changes` (IndexError). Adicionar sentinel 0.0 mantém shape consistente.
4. **TF não estava no env, PyTorch tinha CUDA** → converter o LSTM para PyTorch foi 5-10x mais rápido que tentar instalar TF.
5. **Encoding cp1252 no Windows** quebra com `→` no stdout. Tee class para utf-8 file + ignore stderr-encoding.

---

## Stack

PyTorch 2.10 (CUDA) · yfinance · arch (GARCH) · scikit-learn · statsmodels · pandas · matplotlib

---

## Créditos

Inspirado em ["LSTM Networks: Can They Predict Equity Index Prices?"](https://blog.quantinsti.com/lstm-networks-predict-price-project-krishna-tunga/) (QuantInsti). A arquitetura LSTM base é adaptada do artigo; toda a metodologia de avaliação (walk-forward multi-seed, custos, baselines, stress test, target de vol) é original deste trabalho.

---

## Licença

MIT. Use, modifique, copie. Mas não venda como sinal pago — não é.

---

## Autor

Pesquisa em colaboração com Claude (Sonnet 4.5). Notebook em português, README intencionalmente bilíngue para alcance.
