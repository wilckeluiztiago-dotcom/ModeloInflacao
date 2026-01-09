"""
Módulo VAR - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Modelo Vetorial Autoregressivo para análise multivariada
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.api import VAR
    from statsmodels.tsa.stattools import grangercausalitytests, adfuller
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    STATSMODELS_VAR_DISPONIVEL = True
except ImportError:
    STATSMODELS_VAR_DISPONIVEL = False
    print("⚠ statsmodels VAR não disponível")

from scipy import stats

from configuracao import (
    VAR_CONFIG, HORIZONTE_PREVISAO, INTERVALO_CONFIANCA,
    obter_caminho_modelo, PESOS_GRUPOS
)


class ModeloVAR:
    """
    Classe para Modelo Vetorial Autoregressivo (VAR).
    
    Implementa:
    - VAR(p) multivariado
    - Causalidade de Granger
    - Funções de Resposta ao Impulso (IRF)
    - Decomposição da Variância
    - Teste de Cointegração de Johansen
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or VAR_CONFIG
        self.modelo = None
        self.modelo_ajustado = None
        self.parametros = {}
        self.irf = None
        self.fevd = None
    
    def preparar_dados(self, df: pd.DataFrame,
                       colunas: List[str] = None) -> pd.DataFrame:
        """
        Prepara dados para modelo VAR.
        
        Args:
            df: DataFrame com múltiplas séries
            colunas: Colunas a incluir (None = todas numéricas)
        
        Returns:
            DataFrame preparado
        """
        if colunas is None:
            colunas = [col for col in df.select_dtypes(include=[np.number]).columns
                      if col not in ["ano", "mes", "tendencia", "tendencia_norm"]]
        
        df_var = df[colunas].copy()
        
        # Remover linhas com NA
        df_var = df_var.dropna()
        
        return df_var
    
    def ajustar(self, df: pd.DataFrame,
                maxlags: int = None,
                criterio: str = None) -> Dict:
        """
        Ajusta modelo VAR aos dados.
        
        Args:
            df: DataFrame com múltiplas séries
            maxlags: Número máximo de lags a considerar
            criterio: Critério de seleção ('aic', 'bic', 'hqic', 'fpe')
        
        Returns:
            Dicionário com resultados
        """
        print("\n📈 Ajustando modelo VAR...")
        
        maxlags = maxlags or self.config.get("maxlags", 12)
        criterio = criterio or self.config.get("criterio_selecao", "aic")
        
        if not STATSMODELS_VAR_DISPONIVEL:
            print("  ⚠ statsmodels VAR não disponível")
            return None
        
        try:
            # Criar modelo
            self.modelo = VAR(df)
            
            # Selecionar ordem ótima
            selecao = self.modelo.select_order(maxlags=maxlags)
            lags_otimos = getattr(selecao, criterio)
            
            print(f"  📊 Lags ótimos ({criterio.upper()}): {lags_otimos}")
            
            # Ajustar modelo
            self.modelo_ajustado = self.modelo.fit(lags_otimos)
            
            self.parametros = {
                "lags": lags_otimos,
                "criterio": criterio,
                "aic": self.modelo_ajustado.aic,
                "bic": self.modelo_ajustado.bic,
                "hqic": self.modelo_ajustado.hqic,
                "fpe": self.modelo_ajustado.fpe,
                "variaveis": list(df.columns),
                "n_observacoes": len(df)
            }
            
            print(f"  ✓ Modelo VAR({lags_otimos}) ajustado")
            print(f"  📊 Variáveis: {', '.join(self.parametros['variaveis'])}")
            print(f"  📊 AIC: {self.parametros['aic']:.2f}")
            
            return {
                "modelo": self.modelo_ajustado,
                "parametros": self.parametros,
                "resumo": self.modelo_ajustado.summary()
            }
            
        except Exception as e:
            print(f"  ⚠ Erro ao ajustar VAR: {e}")
            return None
    
    def teste_causalidade_granger(self, df: pd.DataFrame,
                                   causa: str,
                                   efeito: str,
                                   maxlag: int = 12) -> Dict:
        """
        Testa causalidade de Granger entre duas variáveis.
        
        H0: causa NÃO Granger-causa efeito
        H1: causa Granger-causa efeito
        
        Args:
            df: DataFrame com as variáveis
            causa: Nome da variável que potencialmente causa
            efeito: Nome da variável potencialmente causada
            maxlag: Máximo de lags a testar
        
        Returns:
            Dicionário com resultados dos testes
        """
        print(f"\n🔬 Teste de Causalidade de Granger: {causa} → {efeito}")
        
        if not STATSMODELS_VAR_DISPONIVEL:
            return None
        
        try:
            dados_teste = df[[efeito, causa]].dropna()
            
            resultado = grangercausalitytests(dados_teste, maxlag=maxlag, verbose=False)
            
            # Extrair p-valores do teste F
            p_valores = {}
            tem_causalidade = False
            
            for lag in range(1, maxlag + 1):
                tests = resultado[lag][0]
                p_valor = tests["ssr_ftest"][1]
                p_valores[lag] = p_valor
                
                if p_valor < 0.05:
                    tem_causalidade = True
            
            # Melhor lag (menor p-valor)
            melhor_lag = min(p_valores, key=p_valores.get)
            melhor_p = p_valores[melhor_lag]
            
            resultado_dict = {
                "causa": causa,
                "efeito": efeito,
                "p_valores": p_valores,
                "melhor_lag": melhor_lag,
                "melhor_p_valor": melhor_p,
                "tem_causalidade": tem_causalidade,
                "interpretacao": f"{causa} Granger-causa {efeito}" if tem_causalidade 
                                else f"{causa} não Granger-causa {efeito}"
            }
            
            print(f"  📊 Melhor lag: {melhor_lag} (p-valor: {melhor_p:.4f})")
            print(f"  ✓ {resultado_dict['interpretacao']} (α = 0.05)")
            
            return resultado_dict
            
        except Exception as e:
            print(f"  ⚠ Erro no teste de Granger: {e}")
            return None
    
    def matriz_causalidade_granger(self, df: pd.DataFrame,
                                    colunas: List[str] = None,
                                    maxlag: int = 4) -> pd.DataFrame:
        """
        Cria matriz de causalidade de Granger entre todas as variáveis.
        
        Args:
            df: DataFrame com variáveis
            colunas: Lista de colunas (None = todas)
            maxlag: Máximo de lags
        
        Returns:
            DataFrame com p-valores
        """
        print("\n📊 Construindo matriz de causalidade de Granger...")
        
        if colunas is None:
            colunas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        n = len(colunas)
        matriz = np.zeros((n, n))
        
        for i, causa in enumerate(colunas):
            for j, efeito in enumerate(colunas):
                if i != j:
                    resultado = self.teste_causalidade_granger(
                        df, causa, efeito, maxlag
                    )
                    if resultado:
                        matriz[i, j] = resultado["melhor_p_valor"]
                    else:
                        matriz[i, j] = np.nan
                else:
                    matriz[i, j] = np.nan
        
        df_matriz = pd.DataFrame(matriz, index=colunas, columns=colunas)
        
        print(f"  ✓ Matriz {n}x{n} calculada")
        
        return df_matriz
    
    def funcao_resposta_impulso(self, periodos: int = 12,
                                 impulso: str = None,
                                 resposta: str = None) -> Dict:
        """
        Calcula Funções de Resposta ao Impulso (IRF).
        
        Mostra como um choque em uma variável afeta as outras.
        
        Args:
            periodos: Número de períodos para calcular
            impulso: Variável de impulso (None = todas)
            resposta: Variável de resposta (None = todas)
        
        Returns:
            Dicionário com IRF
        """
        if self.modelo_ajustado is None:
            print("  ⚠ Modelo não ajustado")
            return None
        
        print(f"\n📈 Calculando Funções de Resposta ao Impulso...")
        
        try:
            self.irf = self.modelo_ajustado.irf(periodos)
            
            # IRF cumulativa
            irf_cumulativo = self.modelo_ajustado.irf(periodos).orth_irfs.cumsum(axis=0)
            
            resultado = {
                "irf": self.irf.irfs,
                "irf_ortogonalizada": self.irf.orth_irfs,
                "irf_cumulativa": irf_cumulativo,
                "periodos": periodos,
                "variaveis": self.parametros.get("variaveis", [])
            }
            
            print(f"  ✓ IRF calculada para {periodos} períodos")
            
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro no cálculo da IRF: {e}")
            return None
    
    def decomposicao_variancia(self, periodos: int = 12) -> Dict:
        """
        Calcula a Decomposição da Variância do Erro de Previsão (FEVD).
        
        Mostra a contribuição de cada variável para a variância
        do erro de previsão de cada outra variável.
        
        Args:
            periodos: Número de períodos
        
        Returns:
            Dicionário com FEVD
        """
        if self.modelo_ajustado is None:
            print("  ⚠ Modelo não ajustado")
            return None
        
        print(f"\n📈 Calculando Decomposição da Variância...")
        
        try:
            self.fevd = self.modelo_ajustado.fevd(periodos)
            
            resultado = {
                "fevd": self.fevd.decomp,
                "periodos": periodos,
                "variaveis": self.parametros.get("variaveis", [])
            }
            
            print(f"  ✓ FEVD calculada para {periodos} períodos")
            
            # Mostrar contribuições no período final
            print(f"\n  📊 Contribuições no período {periodos}:")
            for i, var in enumerate(resultado["variaveis"]):
                contribuicoes = self.fevd.decomp[periodos-1, i, :]
                print(f"    {var}:")
                for j, contrib in enumerate(contribuicoes):
                    print(f"      ← {resultado['variaveis'][j]}: {contrib*100:.1f}%")
            
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro na decomposição da variância: {e}")
            return None
    
    def teste_cointegracao_johansen(self, df: pd.DataFrame,
                                     det_order: int = 0,
                                     k_ar_diff: int = 1) -> Dict:
        """
        Realiza teste de cointegração de Johansen.
        
        Verifica se existem relações de longo prazo entre as variáveis.
        
        Args:
            df: DataFrame com variáveis
            det_order: Ordem determinística (-1=sem constante, 0=constante)
            k_ar_diff: Número de lags em diferenças
        
        Returns:
            Dicionário com resultados do teste
        """
        print("\n🔬 Teste de Cointegração de Johansen...")
        
        if not STATSMODELS_VAR_DISPONIVEL:
            return None
        
        try:
            resultado = coint_johansen(df.dropna(), det_order, k_ar_diff)
            
            # Estatísticas de traço
            trace_stat = resultado.lr1
            trace_cv = resultado.cvt  # Valores críticos
            
            # Estatísticas de máximo autovalor
            max_eig_stat = resultado.lr2
            max_eig_cv = resultado.cvm
            
            # Determinar número de relações de cointegração
            n_coint = 0
            for i, (stat, cv) in enumerate(zip(trace_stat, trace_cv[:, 1])):
                if stat > cv:  # 5% de significância
                    n_coint = len(trace_stat) - i
                    break
            
            resultado_dict = {
                "estatistica_traco": trace_stat,
                "valores_criticos_traco": trace_cv,
                "estatistica_max_autovalor": max_eig_stat,
                "valores_criticos_max_autovalor": max_eig_cv,
                "n_relacoes_cointegracao": n_coint,
                "tem_cointegracao": n_coint > 0
            }
            
            print(f"  📊 Estatísticas de traço: {trace_stat}")
            print(f"  📊 Relações de cointegração: {n_coint}")
            
            if n_coint > 0:
                print(f"  ✓ Cointegração detectada ({n_coint} relação(ões))")
            else:
                print(f"  ⚠ Sem evidência de cointegração")
            
            return resultado_dict
            
        except Exception as e:
            print(f"  ⚠ Erro no teste de Johansen: {e}")
            return None
    
    def prever(self, horizonte: int = None) -> Dict:
        """
        Gera previsões multivariadas.
        
        Args:
            horizonte: Número de períodos para prever
        
        Returns:
            Dicionário com previsões
        """
        if self.modelo_ajustado is None:
            print("  ⚠ Modelo não ajustado")
            return None
        
        horizonte = horizonte or HORIZONTE_PREVISAO
        
        print(f"\n🔮 Gerando previsões VAR para {horizonte} períodos...")
        
        try:
            # Previsões pontuais
            forecast = self.modelo_ajustado.forecast(
                self.modelo_ajustado.endog[-self.modelo_ajustado.k_ar:],
                horizonte
            )
            
            # Intervalos de confiança
            forecast_ci = self.modelo_ajustado.forecast_interval(
                self.modelo_ajustado.endog[-self.modelo_ajustado.k_ar:],
                horizonte,
                alpha=1 - INTERVALO_CONFIANCA
            )
            
            previsoes = {
                "valores": pd.DataFrame(
                    forecast,
                    columns=self.parametros["variaveis"]
                ),
                "limite_inferior": pd.DataFrame(
                    forecast_ci[1],
                    columns=self.parametros["variaveis"]
                ),
                "limite_superior": pd.DataFrame(
                    forecast_ci[2],
                    columns=self.parametros["variaveis"]
                ),
                "horizonte": horizonte
            }
            
            print(f"  ✓ Previsões geradas para {len(self.parametros['variaveis'])} variáveis")
            
            return previsoes
            
        except Exception as e:
            print(f"  ⚠ Erro nas previsões: {e}")
            return None
    
    def analisar_impacto_grupos(self, df_grupos: pd.DataFrame) -> Dict:
        """
        Analisa o impacto entre grupos do IPCA.
        
        Args:
            df_grupos: DataFrame com IPCA por grupos
        
        Returns:
            Dicionário com análise de impacto
        """
        print("\n📊 Analisando impacto entre grupos do IPCA...")
        
        # Preparar dados
        colunas_grupos = [col for col in df_grupos.columns 
                         if col in PESOS_GRUPOS]
        
        if len(colunas_grupos) < 2:
            print("  ⚠ Necessário pelo menos 2 grupos para análise VAR")
            return None
        
        df_analise = df_grupos[colunas_grupos].dropna()
        
        # Ajustar VAR
        resultado_var = self.ajustar(df_analise, maxlags=4)
        
        if resultado_var is None:
            return None
        
        # Causalidade de Granger
        matriz_granger = self.matriz_causalidade_granger(df_analise, maxlag=4)
        
        # IRF
        irf = self.funcao_resposta_impulso(periodos=12)
        
        # FEVD
        fevd = self.decomposicao_variancia(periodos=12)
        
        return {
            "var": resultado_var,
            "causalidade_granger": matriz_granger,
            "irf": irf,
            "fevd": fevd
        }


def main():
    """Função principal para teste do módulo."""
    from coleta_dados import ColetorDadosIPCA
    from processamento import ProcessadorDados
    
    # Coletar e processar dados
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    # Modelo VAR
    modelo_var = ModeloVAR()
    
    df_grupos = dados_processados["ipca_grupos"]
    
    resultado = modelo_var.analisar_impacto_grupos(df_grupos)
    
    if resultado:
        print("\n📊 Análise VAR concluída com sucesso!")


if __name__ == "__main__":
    main()
