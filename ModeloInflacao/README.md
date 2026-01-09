# Modelo Estatístico de Séries Temporais para Previsão de Inflação - Brasil

**Autor:** Luiz Tiago Wilcke  
**Versão:** 1.0.0  
**Data:** Janeiro 2026

## 📋 Descrição

Este projeto implementa um modelo estatístico avançado utilizando séries temporais para prever a inflação brasileira (IPCA) com dados reais do período 2020-2025. O modelo é estruturado em 15 módulos Python e inclui múltiplos métodos de previsão, análise extensiva de componentes e mais de 30 visualizações.

## 🎯 Objetivos

1. **Prever a inflação futura** usando modelos estatísticos e de machine learning
2. **Analisar componentes** identificando quais grupos e itens mais impactam a inflação
3. **Comparar modelos** para selecionar a melhor abordagem de previsão
4. **Visualizar resultados** com gráficos detalhados e informativos

## 📊 Modelos Implementados

| Modelo | Descrição | Uso |
|--------|-----------|-----|
| **ARIMA/SARIMA** | Modelo autoregressivo integrado de médias móveis | Previsão com sazonalidade |
| **GARCH** | Heterocedasticidade condicional | Volatilidade da inflação |
| **VAR** | Vetorial autoregressivo | Interação entre grupos |
| **Prophet** | Modelo do Facebook | Tendência + sazonalidade |
| **LSTM** | Rede neural recorrente | Padrões complexos |
| **Ensemble** | Combinação de modelos | Melhor precisão |

## 📁 Estrutura do Projeto

```
ModeloInflacao/
├── main.py                    # Script principal
├── configuracao.py            # Configurações e constantes
├── coleta_dados.py            # Coleta de dados IBGE/SIDRA
├── processamento.py           # Limpeza e transformação
├── analise_exploratoria.py    # Estatísticas descritivas
├── decomposicao.py            # Decomposição temporal
├── testes_estacionariedade.py # Testes ADF, KPSS
├── arima.py                   # Modelos ARIMA/SARIMA
├── garch.py                   # Modelos de volatilidade
├── var.py                     # Modelo VAR
├── prophet_modelo.py          # Facebook Prophet
├── lstm.py                    # Rede Neural LSTM
├── ensemble.py                # Combinação de modelos
├── metricas.py                # Métricas de avaliação
├── visualizacoes.py           # Geração de gráficos
├── analise_componentes.py     # Análise de grupos/subitens
├── dados/                     # Dados coletados
├── graficos/                  # Gráficos gerados
├── resultados/                # Relatórios e resultados
└── README.md                  # Este arquivo
```

## 🚀 Como Executar

### Pré-requisitos

```bash
pip install pandas numpy scipy matplotlib seaborn
pip install statsmodels pmdarima arch
pip install prophet tensorflow scikit-learn
pip install plotly requests
```

### Execução

```bash
cd ModeloInflacao
python main.py
```

### Executar módulos individualmente

```python
# Apenas coleta de dados
from coleta_dados import ColetorDadosIPCA
coletor = ColetorDadosIPCA()
dados = coletor.coletar_todos_dados()

# Apenas visualizações
from visualizacoes import GeradorVisualizacoes
viz = GeradorVisualizacoes()
viz.gerar_todos_graficos(dados)
```

## 📈 Gráficos Gerados

O modelo gera mais de 30 tipos de gráficos:

### Séries Temporais
- Evolução do IPCA geral (2020-2025)
- IPCA por grupos (sobreposição)
- IPCA acumulado 12 meses vs meta
- Variação mensal em barras

### Decomposição
- Decomposição clássica e STL
- Padrão sazonal por mês
- Tendência com intervalos de confiança

### Análise
- ACF e PACF
- Matriz de correlação entre grupos
- Heatmap de inflação mensal/ano

### Modelos
- Previsão ARIMA/SARIMA vs real
- Volatilidade GARCH
- Resposta ao impulso (VAR)
- Previsão LSTM
- Comparação de todos os modelos

### Componentes
- Contribuição de cada grupo
- Top subitens com maior alta/queda
- Treemap de contribuição
- Waterfall de impacto

## 📊 Fontes de Dados

| Fonte | Descrição |
|-------|-----------|
| **IBGE SIDRA** | API oficial do IBGE para IPCA |
| **BCB SGS** | Meta de inflação |

## 📉 Métricas de Avaliação

- **MAE** - Erro Médio Absoluto
- **RMSE** - Raiz do Erro Quadrático Médio
- **MAPE** - Erro Percentual Médio Absoluto
- **Theil's U** - Comparação com naive forecast
- **Teste Diebold-Mariano** - Comparação entre modelos

## 🔍 Análise de Componentes

O módulo de análise identifica:

- **Grupos mais impactantes** na alta e queda da inflação
- **Subitens com maior variação** acumulada
- **Correlações** entre grupos do IPCA
- **Períodos críticos** de alta volatilidade

## 📝 Resultados Esperados

Após a execução, serão gerados:

1. **Dados processados** em `dados/`
2. **Gráficos** em `graficos/`
3. **Relatórios** em `resultados/`
   - Estatísticas descritivas
   - Comparação de modelos
   - Análise de componentes

## 🤝 Contribuições

Sugestões e melhorias são bem-vindas!

## 📄 Licença

Este projeto é de uso acadêmico e educacional.

---

**Desenvolvido por Luiz Tiago Wilcke** © 2026
