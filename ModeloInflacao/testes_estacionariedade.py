"""
Módulo de Testes de Estacionariedade - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Testes estatísticos para verificar estacionariedade das séries temporais
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.stats.diagnostic import acorr_ljungbox
    STATSMODELS_DISPONIVEL = True
except ImportError:
    STATSMODELS_DISPONIVEL = False
    print("⚠ statsmodels não disponível")

from scipy import stats

from configuracao import (
    DIRETORIO_RESULTADOS, obter_caminho_resultado
)


class TestadorEstacionariedade:
    """
    Classe para testes de estacionariedade em séries temporais.
    
    Implementa:
    - Teste ADF (Augmented Dickey-Fuller)
    - Teste KPSS (Kwiatkowski-Phillips-Schmidt-Shin)
    - Teste Phillips-Perron
    - Análise de ACF e PACF
    """
    
    def __init__(self):
        self.resultados = {}
    
    def teste_adf(self, serie: pd.Series,
                  maxlag: Optional[int] = None,
                  autolag: str = "AIC") -> Dict:
        """
        Realiza o teste Augmented Dickey-Fuller.
        
        H0: A série possui raiz unitária (não é estacionária)
        H1: A série não possui raiz unitária (é estacionária)
        
        Args:
            serie: Série temporal
            maxlag: Número máximo de lags
            autolag: Critério para seleção de lags ('AIC', 'BIC', 't-stat')
        
        Returns:
            Dicionário com resultados do teste
        """
        print("\n🔬 Teste ADF (Augmented Dickey-Fuller)...")
        
        serie_limpa = serie.dropna()
        
        if len(serie_limpa) < 20:
            print("  ⚠ Série muito curta para teste ADF")
            return None
        
        if not STATSMODELS_DISPONIVEL:
            return self._teste_adf_simplificado(serie_limpa)
        
        try:
            resultado = adfuller(
                serie_limpa,
                maxlag=maxlag,
                autolag=autolag,
                regression="c"  # Constante incluída
            )
            
            estatistica, p_valor, lags, nobs, valores_criticos, icbest = resultado
            
            # Interpretação
            estacionaria = p_valor < 0.05
            
            resultado_dict = {
                "estatistica": estatistica,
                "p_valor": p_valor,
                "lags_utilizados": lags,
                "observacoes": nobs,
                "valores_criticos": valores_criticos,
                "criterio_informacao": icbest,
                "estacionaria": estacionaria,
                "interpretacao": "Estacionária" if estacionaria else "Não estacionária"
            }
            
            print(f"  📊 Estatística ADF: {estatistica:.4f}")
            print(f"  📊 P-valor: {p_valor:.4f}")
            print(f"  📊 Valores críticos:")
            for nivel, valor in valores_criticos.items():
                print(f"      {nivel}: {valor:.4f}")
            print(f"  ✓ Resultado: {resultado_dict['interpretacao']} (α = 0.05)")
            
            return resultado_dict
            
        except Exception as e:
            print(f"  ⚠ Erro no teste ADF: {e}")
            return None
    
    def _teste_adf_simplificado(self, serie: pd.Series) -> Dict:
        """Versão simplificada do teste ADF sem statsmodels."""
        # Regressão: Δy_t = α + βy_{t-1} + ε_t
        y = serie.values
        dy = np.diff(y)
        y_lag = y[:-1]
        
        # Regressão simples
        X = np.column_stack([np.ones(len(y_lag)), y_lag])
        try:
            beta = np.linalg.lstsq(X, dy, rcond=None)[0]
            residuos = dy - X @ beta
            
            # Estatística t para β
            var_residuos = np.var(residuos)
            var_beta = var_residuos * np.linalg.inv(X.T @ X)
            t_stat = beta[1] / np.sqrt(var_beta[1, 1])
            
            # Valores críticos aproximados
            valores_criticos = {"1%": -3.5, "5%": -2.9, "10%": -2.6}
            
            estacionaria = t_stat < valores_criticos["5%"]
            
            return {
                "estatistica": t_stat,
                "p_valor": None,
                "valores_criticos": valores_criticos,
                "estacionaria": estacionaria,
                "interpretacao": "Estacionária (aprox.)" if estacionaria else "Não estacionária (aprox.)"
            }
        except:
            return None
    
    def teste_kpss(self, serie: pd.Series,
                   regression: str = "c",
                   nlags: str = "auto") -> Dict:
        """
        Realiza o teste KPSS.
        
        H0: A série é estacionária (ao redor de uma média ou tendência determinística)
        H1: A série possui raiz unitária
        
        Args:
            serie: Série temporal
            regression: 'c' (constante) ou 'ct' (constante e tendência)
            nlags: Número de lags ou 'auto'
        
        Returns:
            Dicionário com resultados do teste
        """
        print("\n🔬 Teste KPSS (Kwiatkowski-Phillips-Schmidt-Shin)...")
        
        serie_limpa = serie.dropna()
        
        if len(serie_limpa) < 20:
            print("  ⚠ Série muito curta para teste KPSS")
            return None
        
        if not STATSMODELS_DISPONIVEL:
            print("  ⚠ Teste KPSS requer statsmodels")
            return None
        
        try:
            estatistica, p_valor, lags, valores_criticos = kpss(
                serie_limpa,
                regression=regression,
                nlags=nlags
            )
            
            # No KPSS, p_valor baixo indica NÃO estacionariedade
            estacionaria = p_valor > 0.05
            
            resultado = {
                "estatistica": estatistica,
                "p_valor": p_valor,
                "lags_utilizados": lags,
                "valores_criticos": valores_criticos,
                "estacionaria": estacionaria,
                "interpretacao": "Estacionária" if estacionaria else "Não estacionária"
            }
            
            print(f"  📊 Estatística KPSS: {estatistica:.4f}")
            print(f"  📊 P-valor: {p_valor:.4f}")
            print(f"  📊 Valores críticos:")
            for nivel, valor in valores_criticos.items():
                print(f"      {nivel}: {valor:.4f}")
            print(f"  ✓ Resultado: {resultado['interpretacao']} (α = 0.05)")
            
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro no teste KPSS: {e}")
            return None
    
    def teste_phillips_perron(self, serie: pd.Series) -> Dict:
        """
        Realiza teste Phillips-Perron (usando ADF com correção).
        
        Similar ao ADF mas robusto a autocorrelação serial.
        
        Args:
            serie: Série temporal
        
        Returns:
            Dicionário com resultados do teste
        """
        print("\n🔬 Teste Phillips-Perron...")
        
        # Phillips-Perron é similar ao ADF com correção Newey-West
        # Usamos ADF com regressão 'ct' como aproximação
        
        serie_limpa = serie.dropna()
        
        if not STATSMODELS_DISPONIVEL:
            print("  ⚠ Teste PP requer statsmodels")
            return None
        
        try:
            resultado = adfuller(
                serie_limpa,
                autolag="AIC",
                regression="ct"  # Constante e tendência
            )
            
            estatistica, p_valor, lags, nobs, valores_criticos, icbest = resultado
            
            estacionaria = p_valor < 0.05
            
            resultado_dict = {
                "estatistica": estatistica,
                "p_valor": p_valor,
                "lags_utilizados": lags,
                "valores_criticos": valores_criticos,
                "estacionaria": estacionaria,
                "interpretacao": "Estacionária" if estacionaria else "Não estacionária"
            }
            
            print(f"  📊 Estatística PP (aprox.): {estatistica:.4f}")
            print(f"  📊 P-valor: {p_valor:.4f}")
            print(f"  ✓ Resultado: {resultado_dict['interpretacao']} (α = 0.05)")
            
            return resultado_dict
            
        except Exception as e:
            print(f"  ⚠ Erro no teste PP: {e}")
            return None
    
    def calcular_acf_pacf(self, serie: pd.Series,
                          nlags: int = 24) -> Dict:
        """
        Calcula funções de autocorrelação (ACF) e autocorrelação parcial (PACF).
        
        Args:
            serie: Série temporal
            nlags: Número de lags
        
        Returns:
            Dicionário com ACF e PACF
        """
        print("\n🔬 Calculando ACF e PACF...")
        
        serie_limpa = serie.dropna()
        
        if len(serie_limpa) <= nlags:
            nlags = len(serie_limpa) - 1
        
        if not STATSMODELS_DISPONIVEL:
            return self._calcular_acf_manual(serie_limpa, nlags)
        
        try:
            # ACF com intervalos de confiança
            valores_acf = acf(serie_limpa, nlags=nlags, fft=True)
            
            # PACF
            valores_pacf = pacf(serie_limpa, nlags=nlags)
            
            # Intervalo de confiança (95%)
            ic = 1.96 / np.sqrt(len(serie_limpa))
            
            # Identificar lags significativos
            lags_significativos_acf = [
                i for i, v in enumerate(valores_acf) 
                if abs(v) > ic and i > 0
            ]
            
            lags_significativos_pacf = [
                i for i, v in enumerate(valores_pacf) 
                if abs(v) > ic and i > 0
            ]
            
            resultado = {
                "acf": valores_acf,
                "pacf": valores_pacf,
                "intervalo_confianca": ic,
                "lags": list(range(nlags + 1)),
                "lags_significativos_acf": lags_significativos_acf,
                "lags_significativos_pacf": lags_significativos_pacf
            }
            
            print(f"  ✓ ACF e PACF calculados para {nlags} lags")
            print(f"  📊 Lags significativos ACF: {lags_significativos_acf[:5]}...")
            print(f"  📊 Lags significativos PACF: {lags_significativos_pacf[:5]}...")
            
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro no cálculo ACF/PACF: {e}")
            return None
    
    def _calcular_acf_manual(self, serie: pd.Series, nlags: int) -> Dict:
        """Calcula ACF manualmente."""
        n = len(serie)
        media = serie.mean()
        var = serie.var()
        
        acf_valores = []
        for k in range(nlags + 1):
            if k == 0:
                acf_valores.append(1.0)
            else:
                cov = np.sum((serie.values[k:] - media) * (serie.values[:-k] - media)) / n
                acf_valores.append(cov / var)
        
        return {
            "acf": np.array(acf_valores),
            "pacf": None,
            "intervalo_confianca": 1.96 / np.sqrt(n),
            "lags": list(range(nlags + 1))
        }
    
    def teste_ljung_box(self, serie: pd.Series,
                        lags: List[int] = [12, 24]) -> Dict:
        """
        Realiza teste de Ljung-Box para autocorrelação serial.
        
        H0: Não há autocorrelação até o lag especificado
        H1: Há autocorrelação
        
        Args:
            serie: Série temporal
            lags: Lista de lags para testar
        
        Returns:
            Dicionário com resultados
        """
        print("\n🔬 Teste Ljung-Box...")
        
        serie_limpa = serie.dropna()
        
        if not STATSMODELS_DISPONIVEL:
            print("  ⚠ Teste Ljung-Box requer statsmodels")
            return None
        
        try:
            resultado = acorr_ljungbox(serie_limpa, lags=lags, return_df=True)
            
            # Verificar se há autocorrelação significativa
            tem_autocorrelacao = any(resultado["lb_pvalue"] < 0.05)
            
            resultado_dict = {
                "estatisticas": resultado["lb_stat"].to_dict(),
                "p_valores": resultado["lb_pvalue"].to_dict(),
                "tem_autocorrelacao": tem_autocorrelacao,
                "interpretacao": "Autocorrelação significativa" if tem_autocorrelacao else "Sem autocorrelação significativa"
            }
            
            print(f"  📊 Resultados por lag:")
            for lag in lags:
                p_val = resultado.loc[lag, "lb_pvalue"]
                print(f"      Lag {lag}: p-valor = {p_val:.4f}")
            print(f"  ✓ Resultado: {resultado_dict['interpretacao']}")
            
            return resultado_dict
            
        except Exception as e:
            print(f"  ⚠ Erro no teste Ljung-Box: {e}")
            return None
    
    def determinar_ordem_diferenciacao(self, serie: pd.Series,
                                        max_d: int = 2) -> int:
        """
        Determina a ordem de diferenciação necessária para estacionariedade.
        
        Args:
            serie: Série temporal
            max_d: Máximo de diferenciações
        
        Returns:
            Ordem de diferenciação (d)
        """
        print("\n🔬 Determinando ordem de diferenciação...")
        
        serie_atual = serie.dropna()
        
        for d in range(max_d + 1):
            if d > 0:
                serie_atual = serie_atual.diff().dropna()
            
            # Testar estacionariedade
            resultado_adf = self.teste_adf(serie_atual)
            
            if resultado_adf and resultado_adf["estacionaria"]:
                print(f"\n  ✓ Ordem de diferenciação: d = {d}")
                return d
        
        print(f"\n  ⚠ Série não se torna estacionária com até {max_d} diferenciações")
        return max_d
    
    def sugerir_parametros_arima(self, serie: pd.Series) -> Dict:
        """
        Sugere parâmetros iniciais para modelos ARIMA baseado em ACF/PACF.
        
        Args:
            serie: Série temporal
        
        Returns:
            Dicionário com parâmetros sugeridos
        """
        print("\n🔬 Sugerindo parâmetros ARIMA...")
        
        # Determinar d
        d = self.determinar_ordem_diferenciacao(serie, max_d=2)
        
        # Diferenciar série
        serie_diff = serie.dropna()
        for _ in range(d):
            serie_diff = serie_diff.diff().dropna()
        
        # Calcular ACF/PACF
        acf_pacf = self.calcular_acf_pacf(serie_diff, nlags=12)
        
        if acf_pacf is None:
            return {"p": 1, "d": d, "q": 1}
        
        # Regras de Box-Jenkins simplificadas
        # p: número de lags significativos em PACF
        # q: número de lags significativos em ACF
        
        lags_pacf = acf_pacf.get("lags_significativos_pacf", [])
        lags_acf = acf_pacf.get("lags_significativos_acf", [])
        
        p = min(len(lags_pacf[:3]), 3) if lags_pacf else 1
        q = min(len(lags_acf[:3]), 3) if lags_acf else 1
        
        # Parâmetros sazonais (período 12)
        P = 1 if 12 in lags_pacf else 0
        D = 0  # Geralmente não precisa diferenciação sazonal
        Q = 1 if 12 in lags_acf else 0
        
        sugestao = {
            "p": p,
            "d": d,
            "q": q,
            "P": P,
            "D": D,
            "Q": Q,
            "s": 12
        }
        
        print(f"\n  📊 Parâmetros sugeridos:")
        print(f"      ARIMA({p}, {d}, {q})")
        print(f"      SARIMA({p}, {d}, {q})x({P}, {D}, {Q})₁₂")
        
        return sugestao
    
    def resumo_testes(self, serie: pd.Series) -> Dict:
        """
        Executa todos os testes e retorna um resumo consolidado.
        
        Args:
            serie: Série temporal
        
        Returns:
            Dicionário com resumo dos testes
        """
        print("\n" + "="*60)
        print("  TESTES DE ESTACIONARIEDADE")
        print("="*60)
        
        resultados = {}
        
        # Teste ADF
        resultados["adf"] = self.teste_adf(serie)
        
        # Teste KPSS
        resultados["kpss"] = self.teste_kpss(serie)
        
        # Teste Phillips-Perron
        resultados["phillips_perron"] = self.teste_phillips_perron(serie)
        
        # ACF/PACF
        resultados["acf_pacf"] = self.calcular_acf_pacf(serie)
        
        # Ljung-Box
        resultados["ljung_box"] = self.teste_ljung_box(serie)
        
        # Sugestão de parâmetros
        resultados["sugestao_arima"] = self.sugerir_parametros_arima(serie)
        
        # Conclusão geral
        adf_estac = resultados["adf"]["estacionaria"] if resultados["adf"] else None
        kpss_estac = resultados["kpss"]["estacionaria"] if resultados["kpss"] else None
        
        if adf_estac and kpss_estac:
            conclusao = "Série ESTACIONÁRIA (confirmado por ADF e KPSS)"
        elif adf_estac and not kpss_estac:
            conclusao = "Série possivelmente ESTACIONÁRIA COM TENDÊNCIA"
        elif not adf_estac and kpss_estac:
            conclusao = "Resultados CONFLITANTES (diferenciação pode ser necessária)"
        else:
            conclusao = "Série NÃO ESTACIONÁRIA (diferenciação necessária)"
        
        resultados["conclusao"] = conclusao
        
        print("\n" + "="*60)
        print(f"  CONCLUSÃO: {conclusao}")
        print("="*60)
        
        self.resultados = resultados
        return resultados


def main():
    """Função principal para teste do módulo."""
    from coleta_dados import ColetorDadosIPCA
    from processamento import ProcessadorDados
    
    # Coletar e processar dados
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    # Testes de estacionariedade
    testador = TestadorEstacionariedade()
    
    df_geral = dados_processados["ipca_geral"]
    resultados = testador.resumo_testes(df_geral["variacao_mensal"])


if __name__ == "__main__":
    main()
