#!/usr/bin/env python3
"""
Modelo Estatístico de Séries Temporais para Previsão de Inflação - Brasil
Autor: Luiz Tiago Wilcke
Descrição: Script principal que orquestra todos os módulos do modelo
"""

import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import datetime

# Importar módulos do projeto
from configuracao import (
    AUTOR, VERSAO, DESCRICAO, HORIZONTE_PREVISAO,
    DIRETORIO_GRAFICOS, DIRETORIO_RESULTADOS
)
from coleta_dados import ColetorDadosIPCA
from processamento import ProcessadorDados
from analise_exploratoria import AnalisadorExploratorio
from decomposicao import DecompositorSeriesTemporal
from testes_estacionariedade import TestadorEstacionariedade
from arima import ModeloARIMA
from garch import ModeloGARCH
from var import ModeloVAR
from prophet_modelo import ModeloProphet
from lstm import ModeloLSTM
from ensemble import ModeloEnsemble
from metricas import AvaliadorModelos
from visualizacoes import GeradorVisualizacoes
from analise_componentes import AnalisadorComponentes


def imprimir_cabecalho():
    """Imprime cabeçalho do projeto."""
    print("\n" + "="*70)
    print("  █▀▄▀█ █▀█ █▀▄ █▀▀ █   █▀█   █ █▄ █ █▀▀ █   ▄▀█ █▀▀ ▄▀█ █▀█")
    print("  █ ▀ █ █▄█ █▄▀ ██▄ █▄▄ █▄█   █ █ ▀█ █▀  █▄▄ █▀█ █▄▄ █▀█ █▄█")
    print("="*70)
    print(f"  {DESCRICAO}")
    print(f"  Autor: {AUTOR}")
    print(f"  Versão: {VERSAO}")
    print(f"  Data: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("="*70 + "\n")


def etapa_coleta_dados():
    """Etapa 1: Coleta de dados."""
    print("\n" + "▓"*70)
    print("  ETAPA 1: COLETA DE DADOS")
    print("▓"*70)
    
    coletor = ColetorDadosIPCA()
    dados = coletor.coletar_todos_dados()
    
    return dados


def etapa_processamento(dados: dict):
    """Etapa 2: Processamento de dados."""
    print("\n" + "▓"*70)
    print("  ETAPA 2: PROCESSAMENTO DE DADOS")
    print("▓"*70)
    
    processador = ProcessadorDados()
    dados_proc = processador.processar_todos(dados)
    
    return dados_proc


def etapa_analise_exploratoria(dados: dict):
    """Etapa 3: Análise exploratória."""
    print("\n" + "▓"*70)
    print("  ETAPA 3: ANÁLISE EXPLORATÓRIA")
    print("▓"*70)
    
    analisador = AnalisadorExploratorio()
    resultados = analisador.executar_analise_completa(dados)
    
    return resultados


def etapa_decomposicao(dados: dict):
    """Etapa 4: Decomposição da série temporal."""
    print("\n" + "▓"*70)
    print("  ETAPA 4: DECOMPOSIÇÃO TEMPORAL")
    print("▓"*70)
    
    decompositor = DecompositorSeriesTemporal()
    resultados = decompositor.executar_decomposicao_completa(
        dados["ipca_geral"],
        coluna_valor="variacao_mensal"
    )
    
    return resultados


def etapa_testes_estacionariedade(dados: dict):
    """Etapa 5: Testes de estacionariedade."""
    print("\n" + "▓"*70)
    print("  ETAPA 5: TESTES DE ESTACIONARIEDADE")
    print("▓"*70)
    
    testador = TestadorEstacionariedade()
    resultados = testador.resumo_testes(dados["ipca_geral"]["variacao_mensal"])
    
    return resultados


def etapa_modelos_previsao(dados: dict):
    """Etapa 6: Ajuste dos modelos de previsão."""
    print("\n" + "▓"*70)
    print("  ETAPA 6: MODELOS DE PREVISÃO")
    print("▓"*70)
    
    serie = dados["ipca_geral"]["variacao_mensal"]
    previsoes = {}
    modelos = {}
    
    # 6.1 ARIMA/SARIMA
    print("\n" + "-"*50)
    print("  6.1 ARIMA/SARIMA")
    print("-"*50)
    
    modelo_arima = ModeloARIMA()
    resultado_arima = modelo_arima.auto_arima(serie, sazonal=True)
    
    if resultado_arima:
        prev_arima = modelo_arima.prever(horizonte=HORIZONTE_PREVISAO)
        if prev_arima:
            previsoes["SARIMA"] = prev_arima
            modelos["SARIMA"] = modelo_arima
    
    # 6.2 GARCH
    print("\n" + "-"*50)
    print("  6.2 GARCH")
    print("-"*50)
    
    modelo_garch = ModeloGARCH()
    resultado_garch = modelo_garch.ajustar_garch(serie)
    
    if resultado_garch:
        prev_garch = modelo_garch.prever_volatilidade(horizonte=HORIZONTE_PREVISAO)
        modelos["GARCH"] = modelo_garch
    
    # 6.3 VAR
    print("\n" + "-"*50)
    print("  6.3 VAR")
    print("-"*50)
    
    modelo_var = ModeloVAR()
    df_grupos = dados["ipca_grupos"]
    resultado_var = modelo_var.analisar_impacto_grupos(df_grupos)
    
    if resultado_var:
        modelos["VAR"] = modelo_var
    
    # 6.4 Prophet
    print("\n" + "-"*50)
    print("  6.4 PROPHET")
    print("-"*50)
    
    modelo_prophet = ModeloProphet()
    resultado_prophet = modelo_prophet.ajustar(dados["ipca_geral"])
    
    if resultado_prophet:
        prev_prophet = modelo_prophet.prever(horizonte=HORIZONTE_PREVISAO)
        if prev_prophet:
            previsoes["Prophet"] = prev_prophet
            modelos["Prophet"] = modelo_prophet
    
    # 6.5 LSTM
    print("\n" + "-"*50)
    print("  6.5 LSTM")
    print("-"*50)
    
    modelo_lstm = ModeloLSTM()
    resultado_lstm = modelo_lstm.ajustar(serie, tipo="stacked")
    
    if resultado_lstm:
        prev_lstm = modelo_lstm.prever(serie, horizonte=HORIZONTE_PREVISAO)
        if prev_lstm:
            previsoes["LSTM"] = prev_lstm
            modelos["LSTM"] = modelo_lstm
    
    return {
        "previsoes": previsoes,
        "modelos": modelos,
        "garch": resultado_garch,
        "var": resultado_var
    }


def etapa_ensemble(previsoes: dict, y_real: np.ndarray = None):
    """Etapa 7: Ensemble de modelos."""
    print("\n" + "▓"*70)
    print("  ETAPA 7: ENSEMBLE DE MODELOS")
    print("▓"*70)
    
    ensemble = ModeloEnsemble()
    
    for nome, prev in previsoes.items():
        if "valores" in prev:
            ensemble.adicionar_modelo(nome, prev["valores"])
    
    if len(ensemble.previsoes) > 0:
        resultado = ensemble.gerar_ensemble(metodo="media_ponderada")
        return resultado
    
    return None


def etapa_avaliacao(previsoes: dict, y_real: np.ndarray):
    """Etapa 8: Avaliação dos modelos."""
    print("\n" + "▓"*70)
    print("  ETAPA 8: AVALIAÇÃO DOS MODELOS")
    print("▓"*70)
    
    avaliador = AvaliadorModelos()
    
    previsoes_array = {}
    for nome, prev in previsoes.items():
        if "valores" in prev:
            previsoes_array[nome] = prev["valores"]
    
    if previsoes_array:
        df_comparacao = avaliador.comparar_modelos(y_real, previsoes_array)
        relatorio = avaliador.gerar_relatorio_metricas(y_real, previsoes_array)
        
        return {
            "comparacao": df_comparacao,
            "relatorio": relatorio
        }
    
    return None


def etapa_visualizacoes(dados_completos: dict):
    """Etapa 9: Geração de visualizações."""
    print("\n" + "▓"*70)
    print("  ETAPA 9: GERAÇÃO DE VISUALIZAÇÕES")
    print("▓"*70)
    
    visualizador = GeradorVisualizacoes()
    graficos = visualizador.gerar_todos_graficos(dados_completos)
    
    return graficos


def etapa_analise_componentes(dados: dict):
    """Etapa 10: Análise de componentes da inflação."""
    print("\n" + "▓"*70)
    print("  ETAPA 10: ANÁLISE DE COMPONENTES")
    print("▓"*70)
    
    analisador = AnalisadorComponentes()
    relatorio = analisador.gerar_relatorio_componentes(
        dados["ipca_grupos"],
        dados.get("ipca_subitens")
    )
    
    return analisador.resultados


def main():
    """Função principal que executa todo o pipeline."""
    imprimir_cabecalho()
    
    try:
        # Etapa 1: Coleta
        dados_brutos = etapa_coleta_dados()
        
        # Etapa 2: Processamento
        dados_proc = etapa_processamento(dados_brutos)
        
        # Etapa 3: Análise exploratória
        result_exploratoria = etapa_analise_exploratoria(dados_proc)
        
        # Etapa 4: Decomposição
        result_decomposicao = etapa_decomposicao(dados_proc)
        
        # Etapa 5: Testes de estacionariedade
        result_estacionariedade = etapa_testes_estacionariedade(dados_proc)
        
        # Etapa 6: Modelos de previsão
        result_modelos = etapa_modelos_previsao(dados_proc)
        
        # Etapa 7: Ensemble
        result_ensemble = etapa_ensemble(result_modelos["previsoes"])
        
        if result_ensemble:
            result_modelos["previsoes"]["Ensemble"] = result_ensemble
        
        # Etapa 8: Avaliação (usando últimos valores como teste)
        serie = dados_proc["ipca_geral"]["variacao_mensal"]
        n_teste = min(12, len(serie) // 5)
        y_teste = serie.iloc[-n_teste:].values
        
        # Ajustar previsões ao tamanho do teste
        previsoes_teste = {}
        for nome, prev in result_modelos["previsoes"].items():
            if "valores" in prev:
                vals = prev["valores"][:n_teste]
                if len(vals) == n_teste:
                    previsoes_teste[nome] = {"valores": vals}
        
        if previsoes_teste:
            result_avaliacao = etapa_avaliacao(previsoes_teste, y_teste)
        else:
            result_avaliacao = None
        
        # Etapa 9: Visualizações
        dados_completos = {
            **dados_proc,
            "decomposicao": result_decomposicao.get("stl") if result_decomposicao else None,
            "acf_pacf": result_estacionariedade.get("acf_pacf") if result_estacionariedade else None,
            "previsoes": result_modelos["previsoes"],
            "metricas": result_avaliacao["comparacao"] if result_avaliacao else None,
            "volatilidade": result_modelos.get("garch", {}).get("volatilidade") if result_modelos.get("garch") else None
        }
        
        graficos = etapa_visualizacoes(dados_completos)
        
        # Etapa 10: Análise de componentes
        result_componentes = etapa_analise_componentes(dados_proc)
        
        # Resumo final
        print("\n" + "="*70)
        print("  █▀▀ █▀█ █▄ █ █▀▀ █   █ █ █ █▀ ▄▀█ █▀█")
        print("  █▄▄ █▄█ █ ▀█ █▄▄ █▄▄ █▄█ █ ▄█ █▀█ █▄█")
        print("="*70)
        print(f"""
  ✅ Modelo de Previsão de Inflação executado com sucesso!
  
  📊 RESUMO DA EXECUÇÃO:
  ─────────────────────────────────────────────────────────
  • Período analisado: 2020 a 2025
  • Meses de dados: {len(dados_proc['ipca_geral'])}
  • Grupos do IPCA: {len([c for c in dados_proc['ipca_grupos'].columns if c not in ['data', 'ano', 'mes']])}
  • Subitens analisados: {dados_proc['ipca_subitens']['subitem'].nunique() if 'subitem' in dados_proc['ipca_subitens'].columns else 'N/A'}
  
  🔮 MODELOS TREINADOS:
  • SARIMA (Auto-ARIMA com sazonalidade)
  • GARCH (Volatilidade condicional)
  • VAR (Vetorial Autoregressivo)
  • Prophet (Facebook)
  • LSTM (Rede Neural)
  • Ensemble (Combinação de modelos)
  
  📈 GRÁFICOS GERADOS: {len(graficos)}
  📁 Diretório: {DIRETORIO_GRAFICOS}
  
  📋 RELATÓRIOS GERADOS:
  📁 Diretório: {DIRETORIO_RESULTADOS}
  ─────────────────────────────────────────────────────────
  
  Autor: {AUTOR}
""")
        
        return {
            "dados": dados_proc,
            "modelos": result_modelos,
            "avaliacao": result_avaliacao,
            "graficos": graficos,
            "componentes": result_componentes
        }
        
    except Exception as e:
        print(f"\n❌ Erro durante a execução: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    resultado = main()
