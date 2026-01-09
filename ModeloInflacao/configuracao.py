"""
Módulo de Configuração - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Constantes globais, parâmetros e configurações do projeto
"""

import os
from pathlib import Path
from datetime import datetime

# =============================================================================
# INFORMAÇÕES DO PROJETO
# =============================================================================
AUTOR = "Luiz Tiago Wilcke"
VERSAO = "1.0.0"
DATA_CRIACAO = "2026-01-09"
DESCRICAO = "Modelo Estatístico de Séries Temporais para Previsão de Inflação - Brasil"

# =============================================================================
# DIRETÓRIOS DO PROJETO
# =============================================================================
DIRETORIO_BASE = Path(__file__).parent
DIRETORIO_DADOS = DIRETORIO_BASE / "dados"
DIRETORIO_GRAFICOS = DIRETORIO_BASE / "graficos"
DIRETORIO_RESULTADOS = DIRETORIO_BASE / "resultados"
DIRETORIO_MODELOS = DIRETORIO_BASE / "modelos_salvos"
DIRETORIO_CACHE = DIRETORIO_BASE / "cache"

# Criar diretórios se não existirem
for diretorio in [DIRETORIO_DADOS, DIRETORIO_GRAFICOS, DIRETORIO_RESULTADOS, 
                   DIRETORIO_MODELOS, DIRETORIO_CACHE]:
    diretorio.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PERÍODO DE ANÁLISE
# =============================================================================
DATA_INICIO = "2020-01-01"
DATA_FIM = "2025-12-31"
ANO_INICIO = 2020
ANO_FIM = 2025

# =============================================================================
# CONFIGURAÇÕES DA API SIDRA/IBGE
# =============================================================================
SIDRA_BASE_URL = "https://apisidra.ibge.gov.br/values"

# Tabela 1737 - IPCA - Variação mensal, acumulada no ano e acumulada em 12 meses
TABELA_IPCA_GERAL = "1737"

# Tabela 7060 - IPCA - Variação mensal por grupos e subgrupos
TABELA_IPCA_GRUPOS = "7060"

# Códigos dos grupos do IPCA
GRUPOS_IPCA = {
    "1": "Índice geral",
    "2": "Alimentação e bebidas",
    "3": "Habitação",
    "4": "Artigos de residência",
    "5": "Vestuário",
    "6": "Transportes",
    "7": "Saúde e cuidados pessoais",
    "8": "Despesas pessoais",
    "9": "Educação",
    "10": "Comunicação"
}

# Pesos aproximados dos grupos (base POF 2017-2018)
PESOS_GRUPOS = {
    "Alimentação e bebidas": 19.35,
    "Habitação": 15.10,
    "Artigos de residência": 3.73,
    "Vestuário": 4.27,
    "Transportes": 20.77,
    "Saúde e cuidados pessoais": 13.51,
    "Despesas pessoais": 10.62,
    "Educação": 6.09,
    "Comunicação": 6.56
}

# =============================================================================
# CONFIGURAÇÕES DOS MODELOS
# =============================================================================

# ARIMA/SARIMA
ARIMA_CONFIG = {
    "max_p": 5,
    "max_d": 2,
    "max_q": 5,
    "max_P": 2,
    "max_D": 1,
    "max_Q": 2,
    "sazonalidade": 12,  # Mensal
    "criterio_selecao": "aic",
    "stepwise": True
}

# GARCH
GARCH_CONFIG = {
    "p": 1,
    "q": 1,
    "dist": "normal",
    "mean_model": "AR",
    "lags": 1
}

# VAR
VAR_CONFIG = {
    "maxlags": 12,
    "criterio_selecao": "aic",
    "trend": "c"
}

# Prophet
PROPHET_CONFIG = {
    "yearly_seasonality": True,
    "weekly_seasonality": False,
    "daily_seasonality": False,
    "changepoint_prior_scale": 0.05,
    "seasonality_prior_scale": 10,
    "holidays_prior_scale": 10,
    "mcmc_samples": 0
}

# LSTM
LSTM_CONFIG = {
    "janela_temporal": 12,  # 12 meses de histórico
    "unidades_lstm_1": 128,
    "unidades_lstm_2": 64,
    "dropout": 0.2,
    "epochs": 200,
    "batch_size": 16,
    "early_stopping_patience": 20,
    "validation_split": 0.15
}

# Ensemble
ENSEMBLE_CONFIG = {
    "metodo": "media_ponderada",  # media_simples, media_ponderada, stacking
    "pesos_iniciais": {
        "ARIMA": 0.20,
        "SARIMA": 0.20,
        "GARCH": 0.10,
        "VAR": 0.15,
        "Prophet": 0.20,
        "LSTM": 0.15
    }
}

# =============================================================================
# CONFIGURAÇÕES DE PREVISÃO
# =============================================================================
HORIZONTE_PREVISAO = 12  # Meses para prever
INTERVALO_CONFIANCA = 0.95  # 95%
TAMANHO_TESTE = 0.20  # 20% dos dados para teste

# =============================================================================
# PALETA DE CORES PARA VISUALIZAÇÕES
# =============================================================================
CORES = {
    # Cores principais
    "primaria": "#1E3A5F",
    "secundaria": "#3D5A80",
    "terciaria": "#98C1D9",
    "destaque": "#EE6C4D",
    "fundo": "#F7F9FC",
    
    # Cores para grupos do IPCA
    "alimentacao": "#E63946",
    "habitacao": "#457B9D",
    "residencia": "#1D3557",
    "vestuario": "#A8DADC",
    "transportes": "#F4A261",
    "saude": "#2A9D8F",
    "despesas": "#E9C46A",
    "educacao": "#264653",
    "comunicacao": "#9B2335",
    
    # Cores para modelos
    "arima": "#1f77b4",
    "sarima": "#ff7f0e",
    "garch": "#2ca02c",
    "var": "#d62728",
    "prophet": "#9467bd",
    "lstm": "#8c564b",
    "ensemble": "#e377c2",
    "real": "#7f7f7f",
    
    # Cores para indicadores
    "alta": "#dc3545",
    "queda": "#28a745",
    "neutro": "#6c757d",
    "alerta": "#ffc107"
}

# Gradientes
GRADIENTES = {
    "inflacao": ["#28a745", "#ffc107", "#dc3545"],  # Verde -> Amarelo -> Vermelho
    "volatilidade": ["#eff3ff", "#bdd7e7", "#6baed6", "#2171b5"],
    "correlacao": ["#b2182b", "#f4a582", "#ffffff", "#92c5de", "#2166ac"]
}

# =============================================================================
# CONFIGURAÇÕES DE GRÁFICOS
# =============================================================================
GRAFICOS_CONFIG = {
    "largura": 14,
    "altura": 8,
    "dpi": 150,
    "formato": "png",
    "estilo": "seaborn-v0_8-whitegrid",
    "fonte_tamanho": 12,
    "fonte_titulo": 16,
    "fonte_eixos": 12,
    "fonte_legenda": 10,
    "grid_alpha": 0.3,
    "linha_largura": 2
}

# Configurações específicas por tipo de gráfico
GRAFICOS_TIPOS = {
    "serie_temporal": {"figsize": (14, 6)},
    "decomposicao": {"figsize": (14, 12)},
    "correlacao": {"figsize": (12, 10)},
    "comparacao_modelos": {"figsize": (16, 8)},
    "heatmap": {"figsize": (12, 8)},
    "barras": {"figsize": (12, 6)},
    "pizza": {"figsize": (10, 10)},
    "treemap": {"figsize": (14, 10)},
    "waterfall": {"figsize": (14, 8)}
}

# =============================================================================
# FERIADOS BRASILEIROS (PARA PROPHET)
# =============================================================================
FERIADOS_BRASIL = [
    {"holiday": "Ano Novo", "ds": "2020-01-01"},
    {"holiday": "Carnaval", "ds": "2020-02-25"},
    {"holiday": "Sexta-feira Santa", "ds": "2020-04-10"},
    {"holiday": "Tiradentes", "ds": "2020-04-21"},
    {"holiday": "Dia do Trabalho", "ds": "2020-05-01"},
    {"holiday": "Corpus Christi", "ds": "2020-06-11"},
    {"holiday": "Independência", "ds": "2020-09-07"},
    {"holiday": "Nossa Senhora Aparecida", "ds": "2020-10-12"},
    {"holiday": "Finados", "ds": "2020-11-02"},
    {"holiday": "Proclamação da República", "ds": "2020-11-15"},
    {"holiday": "Natal", "ds": "2020-12-25"},
    # 2021
    {"holiday": "Ano Novo", "ds": "2021-01-01"},
    {"holiday": "Carnaval", "ds": "2021-02-16"},
    {"holiday": "Sexta-feira Santa", "ds": "2021-04-02"},
    {"holiday": "Tiradentes", "ds": "2021-04-21"},
    {"holiday": "Dia do Trabalho", "ds": "2021-05-01"},
    {"holiday": "Corpus Christi", "ds": "2021-06-03"},
    {"holiday": "Independência", "ds": "2021-09-07"},
    {"holiday": "Nossa Senhora Aparecida", "ds": "2021-10-12"},
    {"holiday": "Finados", "ds": "2021-11-02"},
    {"holiday": "Proclamação da República", "ds": "2021-11-15"},
    {"holiday": "Natal", "ds": "2021-12-25"},
    # 2022
    {"holiday": "Ano Novo", "ds": "2022-01-01"},
    {"holiday": "Carnaval", "ds": "2022-03-01"},
    {"holiday": "Sexta-feira Santa", "ds": "2022-04-15"},
    {"holiday": "Tiradentes", "ds": "2022-04-21"},
    {"holiday": "Dia do Trabalho", "ds": "2022-05-01"},
    {"holiday": "Corpus Christi", "ds": "2022-06-16"},
    {"holiday": "Independência", "ds": "2022-09-07"},
    {"holiday": "Nossa Senhora Aparecida", "ds": "2022-10-12"},
    {"holiday": "Finados", "ds": "2022-11-02"},
    {"holiday": "Proclamação da República", "ds": "2022-11-15"},
    {"holiday": "Natal", "ds": "2022-12-25"},
    # 2023
    {"holiday": "Ano Novo", "ds": "2023-01-01"},
    {"holiday": "Carnaval", "ds": "2023-02-21"},
    {"holiday": "Sexta-feira Santa", "ds": "2023-04-07"},
    {"holiday": "Tiradentes", "ds": "2023-04-21"},
    {"holiday": "Dia do Trabalho", "ds": "2023-05-01"},
    {"holiday": "Corpus Christi", "ds": "2023-06-08"},
    {"holiday": "Independência", "ds": "2023-09-07"},
    {"holiday": "Nossa Senhora Aparecida", "ds": "2023-10-12"},
    {"holiday": "Finados", "ds": "2023-11-02"},
    {"holiday": "Proclamação da República", "ds": "2023-11-15"},
    {"holiday": "Natal", "ds": "2023-12-25"},
    # 2024
    {"holiday": "Ano Novo", "ds": "2024-01-01"},
    {"holiday": "Carnaval", "ds": "2024-02-13"},
    {"holiday": "Sexta-feira Santa", "ds": "2024-03-29"},
    {"holiday": "Tiradentes", "ds": "2024-04-21"},
    {"holiday": "Dia do Trabalho", "ds": "2024-05-01"},
    {"holiday": "Corpus Christi", "ds": "2024-05-30"},
    {"holiday": "Independência", "ds": "2024-09-07"},
    {"holiday": "Nossa Senhora Aparecida", "ds": "2024-10-12"},
    {"holiday": "Finados", "ds": "2024-11-02"},
    {"holiday": "Proclamação da República", "ds": "2024-11-15"},
    {"holiday": "Natal", "ds": "2024-12-25"},
    # 2025
    {"holiday": "Ano Novo", "ds": "2025-01-01"},
    {"holiday": "Carnaval", "ds": "2025-03-04"},
    {"holiday": "Sexta-feira Santa", "ds": "2025-04-18"},
    {"holiday": "Tiradentes", "ds": "2025-04-21"},
    {"holiday": "Dia do Trabalho", "ds": "2025-05-01"},
    {"holiday": "Corpus Christi", "ds": "2025-06-19"},
    {"holiday": "Independência", "ds": "2025-09-07"},
    {"holiday": "Nossa Senhora Aparecida", "ds": "2025-10-12"},
    {"holiday": "Finados", "ds": "2025-11-02"},
    {"holiday": "Proclamação da República", "ds": "2025-11-15"},
    {"holiday": "Natal", "ds": "2025-12-25"},
]

# =============================================================================
# META DE INFLAÇÃO (BCB)
# =============================================================================
META_INFLACAO = {
    2020: {"meta": 4.0, "banda_inferior": 2.5, "banda_superior": 5.5},
    2021: {"meta": 3.75, "banda_inferior": 2.25, "banda_superior": 5.25},
    2022: {"meta": 3.5, "banda_inferior": 2.0, "banda_superior": 5.0},
    2023: {"meta": 3.25, "banda_inferior": 1.75, "banda_superior": 4.75},
    2024: {"meta": 3.0, "banda_inferior": 1.5, "banda_superior": 4.5},
    2025: {"meta": 3.0, "banda_inferior": 1.5, "banda_superior": 4.5}
}

# =============================================================================
# CONFIGURAÇÕES DE LOGGING
# =============================================================================
LOGGING_CONFIG = {
    "nivel": "INFO",
    "formato": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "arquivo": DIRETORIO_RESULTADOS / "modelo_inflacao.log"
}

# =============================================================================
# SEED PARA REPRODUTIBILIDADE
# =============================================================================
SEED_ALEATORIO = 42

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================
def obter_caminho_grafico(nome: str) -> Path:
    """Retorna o caminho completo para salvar um gráfico."""
    return DIRETORIO_GRAFICOS / f"{nome}.{GRAFICOS_CONFIG['formato']}"

def obter_caminho_dados(nome: str, extensao: str = "csv") -> Path:
    """Retorna o caminho completo para salvar dados."""
    return DIRETORIO_DADOS / f"{nome}.{extensao}"

def obter_caminho_modelo(nome: str) -> Path:
    """Retorna o caminho completo para salvar um modelo."""
    return DIRETORIO_MODELOS / f"{nome}.pkl"

def obter_caminho_resultado(nome: str, extensao: str = "csv") -> Path:
    """Retorna o caminho completo para salvar resultados."""
    return DIRETORIO_RESULTADOS / f"{nome}.{extensao}"

def obter_timestamp() -> str:
    """Retorna timestamp atual formatado."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"  {DESCRICAO}")
    print(f"  Autor: {AUTOR}")
    print(f"  Versão: {VERSAO}")
    print(f"{'='*60}")
    print(f"\nDiretórios configurados:")
    print(f"  - Dados: {DIRETORIO_DADOS}")
    print(f"  - Gráficos: {DIRETORIO_GRAFICOS}")
    print(f"  - Resultados: {DIRETORIO_RESULTADOS}")
    print(f"  - Modelos: {DIRETORIO_MODELOS}")
    print(f"\nPeríodo de análise: {DATA_INICIO} a {DATA_FIM}")
    print(f"Horizonte de previsão: {HORIZONTE_PREVISAO} meses")
