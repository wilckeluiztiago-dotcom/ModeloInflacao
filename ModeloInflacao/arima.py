"""
Módulo ARIMA/SARIMA - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Modelos ARIMA e SARIMA para previsão de séries temporais
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_DISPONIVEL = True
except ImportError:
    STATSMODELS_DISPONIVEL = False
    print("⚠ statsmodels não disponível para ARIMA")

try:
    import pmdarima as pm
    PMDARIMA_DISPONIVEL = True
except ImportError:
    PMDARIMA_DISPONIVEL = False
    print("⚠ pmdarima não disponível para Auto-ARIMA")

from configuracao import (
    ARIMA_CONFIG, HORIZONTE_PREVISAO, INTERVALO_CONFIANCA,
    DIRETORIO_MODELOS, obter_caminho_modelo
)


class ModeloARIMA:
    """
    Classe para modelos ARIMA e SARIMA.
    
    Implementa:
    - ARIMA(p,d,q)
    - SARIMA(p,d,q)(P,D,Q)s
    - Auto-ARIMA para seleção automática de parâmetros
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or ARIMA_CONFIG
        self.modelo = None
        self.modelo_ajustado = None
        self.parametros = {}
        self.diagnostico = {}
        self.previsoes = None
    
    def ajustar_arima(self, serie: pd.Series,
                      ordem: Tuple[int, int, int] = None) -> Dict:
        """
        Ajusta modelo ARIMA à série temporal.
        
        Args:
            serie: Série temporal
            ordem: Tupla (p, d, q) ou None para auto-seleção
        
        Returns:
            Dicionário com resultados do ajuste
        """
        print("\n📈 Ajustando modelo ARIMA...")
        
        serie_limpa = serie.dropna()
        
        if not STATSMODELS_DISPONIVEL:
            print("  ⚠ statsmodels necessário para ARIMA")
            return None
        
        # Auto-seleção de ordem se não especificada
        if ordem is None:
            ordem = self._selecionar_ordem_arima(serie_limpa)
        
        p, d, q = ordem
        print(f"  📊 Ordem: ARIMA({p}, {d}, {q})")
        
        try:
            self.modelo = ARIMA(
                serie_limpa,
                order=ordem
            )
            
            self.modelo_ajustado = self.modelo.fit()
            
            self.parametros = {
                "ordem": ordem,
                "p": p,
                "d": d,
                "q": q,
                "aic": self.modelo_ajustado.aic,
                "bic": self.modelo_ajustado.bic,
                "log_likelihood": self.modelo_ajustado.llf,
                "n_observacoes": len(serie_limpa)
            }
            
            # Diagnóstico dos resíduos
            self.diagnostico = self._diagnosticar_residuos(self.modelo_ajustado.resid)
            
            print(f"  ✓ Modelo ajustado")
            print(f"  📊 AIC: {self.parametros['aic']:.2f}")
            print(f"  📊 BIC: {self.parametros['bic']:.2f}")
            
            return {
                "modelo": self.modelo_ajustado,
                "parametros": self.parametros,
                "diagnostico": self.diagnostico,
                "resumo": self.modelo_ajustado.summary()
            }
            
        except Exception as e:
            print(f"  ⚠ Erro ao ajustar ARIMA: {e}")
            return None
    
    def ajustar_sarima(self, serie: pd.Series,
                       ordem: Tuple[int, int, int] = None,
                       ordem_sazonal: Tuple[int, int, int, int] = None) -> Dict:
        """
        Ajusta modelo SARIMA à série temporal.
        
        Args:
            serie: Série temporal
            ordem: Tupla (p, d, q)
            ordem_sazonal: Tupla (P, D, Q, s)
        
        Returns:
            Dicionário com resultados do ajuste
        """
        print("\n📈 Ajustando modelo SARIMA...")
        
        serie_limpa = serie.dropna()
        
        if not STATSMODELS_DISPONIVEL:
            print("  ⚠ statsmodels necessário para SARIMA")
            return None
        
        # Auto-seleção se não especificada
        if ordem is None or ordem_sazonal is None:
            params = self._selecionar_ordem_sarima(serie_limpa)
            ordem = params["ordem"]
            ordem_sazonal = params["ordem_sazonal"]
        
        p, d, q = ordem
        P, D, Q, s = ordem_sazonal
        
        print(f"  📊 Ordem: SARIMA({p},{d},{q})({P},{D},{Q})_{s}")
        
        try:
            self.modelo = SARIMAX(
                serie_limpa,
                order=ordem,
                seasonal_order=ordem_sazonal,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            
            self.modelo_ajustado = self.modelo.fit(disp=False)
            
            self.parametros = {
                "ordem": ordem,
                "ordem_sazonal": ordem_sazonal,
                "p": p, "d": d, "q": q,
                "P": P, "D": D, "Q": Q, "s": s,
                "aic": self.modelo_ajustado.aic,
                "bic": self.modelo_ajustado.bic,
                "log_likelihood": self.modelo_ajustado.llf,
                "n_observacoes": len(serie_limpa)
            }
            
            self.diagnostico = self._diagnosticar_residuos(self.modelo_ajustado.resid)
            
            print(f"  ✓ Modelo ajustado")
            print(f"  📊 AIC: {self.parametros['aic']:.2f}")
            print(f"  📊 BIC: {self.parametros['bic']:.2f}")
            
            return {
                "modelo": self.modelo_ajustado,
                "parametros": self.parametros,
                "diagnostico": self.diagnostico,
                "resumo": self.modelo_ajustado.summary()
            }
            
        except Exception as e:
            print(f"  ⚠ Erro ao ajustar SARIMA: {e}")
            return None
    
    def auto_arima(self, serie: pd.Series,
                   sazonal: bool = True) -> Dict:
        """
        Seleção automática de parâmetros ARIMA/SARIMA.
        
        Args:
            serie: Série temporal
            sazonal: Se True, ajusta SARIMA
        
        Returns:
            Dicionário com melhor modelo
        """
        print("\n📈 Auto-ARIMA (seleção automática de parâmetros)...")
        
        serie_limpa = serie.dropna()
        
        if PMDARIMA_DISPONIVEL:
            return self._auto_arima_pmdarima(serie_limpa, sazonal)
        else:
            print("  ⚠ pmdarima não disponível. Usando busca em grade simplificada.")
            return self._auto_arima_grid_search(serie_limpa, sazonal)
    
    def _auto_arima_pmdarima(self, serie: pd.Series, sazonal: bool) -> Dict:
        """Auto-ARIMA usando pmdarima."""
        try:
            modelo = pm.auto_arima(
                serie,
                start_p=0, max_p=self.config.get("max_p", 3),
                start_q=0, max_q=self.config.get("max_q", 3),
                d=None, max_d=self.config.get("max_d", 2),
                start_P=0, max_P=self.config.get("max_P", 2) if sazonal else 0,
                start_Q=0, max_Q=self.config.get("max_Q", 2) if sazonal else 0,
                D=None, max_D=self.config.get("max_D", 1) if sazonal else 0,
                m=self.config.get("sazonalidade", 12) if sazonal else 1,
                seasonal=sazonal,
                stepwise=self.config.get("stepwise", True),
                suppress_warnings=True,
                error_action="ignore",
                trace=False,
                information_criterion=self.config.get("criterio_selecao", "aic")
            )
            
            self.modelo_ajustado = modelo
            
            ordem = modelo.order
            ordem_sazonal = modelo.seasonal_order if sazonal else None
            
            self.parametros = {
                "ordem": ordem,
                "ordem_sazonal": ordem_sazonal,
                "p": ordem[0], "d": ordem[1], "q": ordem[2],
                "aic": modelo.aic(),
                "bic": modelo.bic(),
                "n_observacoes": len(serie)
            }
            
            if sazonal and ordem_sazonal:
                self.parametros.update({
                    "P": ordem_sazonal[0], "D": ordem_sazonal[1],
                    "Q": ordem_sazonal[2], "s": ordem_sazonal[3]
                })
            
            self.diagnostico = self._diagnosticar_residuos(modelo.resid())
            
            print(f"  ✓ Melhor modelo encontrado:")
            if sazonal:
                print(f"    SARIMA{ordem}x{ordem_sazonal}")
            else:
                print(f"    ARIMA{ordem}")
            print(f"  📊 AIC: {self.parametros['aic']:.2f}")
            
            return {
                "modelo": modelo,
                "parametros": self.parametros,
                "diagnostico": self.diagnostico,
                "resumo": modelo.summary()
            }
            
        except Exception as e:
            print(f"  ⚠ Erro no Auto-ARIMA: {e}")
            return None
    
    def _auto_arima_grid_search(self, serie: pd.Series, sazonal: bool) -> Dict:
        """Busca em grade simplificada para seleção de parâmetros."""
        melhor_aic = np.inf
        melhor_ordem = (1, 0, 1)
        melhor_ordem_sazonal = (0, 0, 0, 12)
        melhor_modelo = None
        
        # Determinar d
        d = self._determinar_d(serie)
        
        # Grades de busca
        p_range = range(0, 3)
        q_range = range(0, 3)
        
        if sazonal:
            P_range = range(0, 2)
            Q_range = range(0, 2)
        else:
            P_range = [0]
            Q_range = [0]
        
        for p in p_range:
            for q in q_range:
                for P in P_range:
                    for Q in Q_range:
                        try:
                            ordem = (p, d, q)
                            ordem_sazonal = (P, 0, Q, 12) if sazonal else None
                            
                            if sazonal:
                                modelo = SARIMAX(
                                    serie, order=ordem,
                                    seasonal_order=ordem_sazonal,
                                    enforce_stationarity=False,
                                    enforce_invertibility=False
                                ).fit(disp=False)
                            else:
                                modelo = ARIMA(serie, order=ordem).fit()
                            
                            if modelo.aic < melhor_aic:
                                melhor_aic = modelo.aic
                                melhor_ordem = ordem
                                melhor_ordem_sazonal = ordem_sazonal
                                melhor_modelo = modelo
                                
                        except:
                            continue
        
        if melhor_modelo:
            self.modelo_ajustado = melhor_modelo
            self.parametros = {
                "ordem": melhor_ordem,
                "ordem_sazonal": melhor_ordem_sazonal,
                "aic": melhor_aic
            }
            
            print(f"  ✓ Melhor modelo: SARIMA{melhor_ordem}x{melhor_ordem_sazonal}")
            print(f"  📊 AIC: {melhor_aic:.2f}")
            
            return {
                "modelo": melhor_modelo,
                "parametros": self.parametros
            }
        
        return None
    
    def _selecionar_ordem_arima(self, serie: pd.Series) -> Tuple[int, int, int]:
        """Seleciona ordem ARIMA baseada em critérios simples."""
        d = self._determinar_d(serie)
        p = 1  # Padrão
        q = 1  # Padrão
        return (p, d, q)
    
    def _selecionar_ordem_sarima(self, serie: pd.Series) -> Dict:
        """Seleciona ordem SARIMA baseada em critérios simples."""
        d = self._determinar_d(serie)
        return {
            "ordem": (1, d, 1),
            "ordem_sazonal": (1, 0, 1, 12)
        }
    
    def _determinar_d(self, serie: pd.Series) -> int:
        """Determina ordem de diferenciação."""
        for d in range(3):
            serie_diff = serie.copy()
            for _ in range(d):
                serie_diff = serie_diff.diff().dropna()
            
            if len(serie_diff) < 10:
                return d
            
            try:
                resultado = adfuller(serie_diff)
                if resultado[1] < 0.05:  # Estacionária
                    return d
            except:
                continue
        
        return 1  # Padrão
    
    def _diagnosticar_residuos(self, residuos: pd.Series) -> Dict:
        """Diagnostica os resíduos do modelo."""
        from scipy import stats
        
        residuos_limpos = residuos.dropna()
        
        diagnostico = {
            "media": residuos_limpos.mean(),
            "desvio_padrao": residuos_limpos.std(),
            "assimetria": stats.skew(residuos_limpos),
            "curtose": stats.kurtosis(residuos_limpos)
        }
        
        # Teste de normalidade
        if len(residuos_limpos) >= 8:
            stat, p_valor = stats.jarque_bera(residuos_limpos)
            diagnostico["normalidade_jb_stat"] = stat
            diagnostico["normalidade_jb_pvalor"] = p_valor
            diagnostico["residuos_normais"] = p_valor > 0.05
        
        # Teste de autocorrelação (Ljung-Box)
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            lb_result = acorr_ljungbox(residuos_limpos, lags=[12], return_df=True)
            diagnostico["ljungbox_stat"] = lb_result["lb_stat"].values[0]
            diagnostico["ljungbox_pvalor"] = lb_result["lb_pvalue"].values[0]
            diagnostico["sem_autocorrelacao"] = lb_result["lb_pvalue"].values[0] > 0.05
        except:
            pass
        
        return diagnostico
    
    def prever(self, horizonte: int = None,
               intervalo_confianca: float = None) -> Dict:
        """
        Gera previsões para o horizonte especificado.
        
        Args:
            horizonte: Número de períodos para prever
            intervalo_confianca: Nível de confiança (0 a 1)
        
        Returns:
            Dicionário com previsões e intervalos
        """
        if self.modelo_ajustado is None:
            print("  ⚠ Modelo não ajustado. Execute ajustar_arima() primeiro.")
            return None
        
        horizonte = horizonte or HORIZONTE_PREVISAO
        intervalo_confianca = intervalo_confianca or INTERVALO_CONFIANCA
        
        print(f"\n🔮 Gerando previsões para {horizonte} períodos...")
        
        try:
            # Verificar se é modelo pmdarima ou statsmodels
            if hasattr(self.modelo_ajustado, 'predict'):
                if PMDARIMA_DISPONIVEL and hasattr(self.modelo_ajustado, 'predict_in_sample'):
                    # pmdarima
                    previsao, ic = self.modelo_ajustado.predict(
                        n_periods=horizonte,
                        return_conf_int=True,
                        alpha=1 - intervalo_confianca
                    )
                    
                    self.previsoes = {
                        "valores": previsao,
                        "limite_inferior": ic[:, 0],
                        "limite_superior": ic[:, 1],
                        "horizonte": horizonte,
                        "intervalo_confianca": intervalo_confianca
                    }
                else:
                    # statsmodels
                    forecast = self.modelo_ajustado.get_forecast(steps=horizonte)
                    previsao = forecast.predicted_mean
                    ic = forecast.conf_int(alpha=1 - intervalo_confianca)
                    
                    self.previsoes = {
                        "valores": previsao.values,
                        "limite_inferior": ic.iloc[:, 0].values,
                        "limite_superior": ic.iloc[:, 1].values,
                        "horizonte": horizonte,
                        "intervalo_confianca": intervalo_confianca
                    }
            
            print(f"  ✓ Previsões geradas")
            print(f"  📊 Intervalo de confiança: {intervalo_confianca*100:.0f}%")
            
            return self.previsoes
            
        except Exception as e:
            print(f"  ⚠ Erro ao gerar previsões: {e}")
            return None
    
    def obter_valores_ajustados(self) -> pd.Series:
        """Retorna os valores ajustados (in-sample)."""
        if self.modelo_ajustado is None:
            return None
        
        try:
            if hasattr(self.modelo_ajustado, 'fittedvalues'):
                return self.modelo_ajustado.fittedvalues
            elif hasattr(self.modelo_ajustado, 'predict_in_sample'):
                return pd.Series(self.modelo_ajustado.predict_in_sample())
        except:
            pass
        
        return None


def main():
    """Função principal para teste do módulo."""
    from coleta_dados import ColetorDadosIPCA
    from processamento import ProcessadorDados
    
    # Coletar e processar dados
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    # Ajustar modelos ARIMA
    modelo_arima = ModeloARIMA()
    
    serie = dados_processados["ipca_geral"]["variacao_mensal"]
    
    # Auto-ARIMA
    resultado = modelo_arima.auto_arima(serie, sazonal=True)
    
    if resultado:
        # Previsões
        previsoes = modelo_arima.prever(horizonte=12)
        
        if previsoes:
            print("\n📊 Previsões:")
            for i, (val, li, ls) in enumerate(zip(
                previsoes["valores"],
                previsoes["limite_inferior"],
                previsoes["limite_superior"]
            ), 1):
                print(f"  Mês {i}: {val:.2f}% [{li:.2f}%, {ls:.2f}%]")


if __name__ == "__main__":
    main()
