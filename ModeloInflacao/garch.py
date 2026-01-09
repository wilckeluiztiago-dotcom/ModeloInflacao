"""
Módulo GARCH - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Modelos GARCH para volatilidade condicional
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")

try:
    from arch import arch_model
    from arch.univariate import GARCH, EGARCH, ConstantMean, ZeroMean, ARX
    ARCH_DISPONIVEL = True
except ImportError:
    ARCH_DISPONIVEL = False
    print("⚠ arch não disponível para modelos GARCH")

from scipy import stats

from configuracao import (
    GARCH_CONFIG, HORIZONTE_PREVISAO, INTERVALO_CONFIANCA,
    obter_caminho_modelo
)


class ModeloGARCH:
    """
    Classe para modelos GARCH de volatilidade.
    
    Implementa:
    - GARCH(p,q)
    - EGARCH (exponential GARCH)
    - GJR-GARCH (assimétrico)
    - Previsão de volatilidade
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or GARCH_CONFIG
        self.modelo = None
        self.modelo_ajustado = None
        self.parametros = {}
        self.diagnostico = {}
        self.previsoes = None
    
    def ajustar_garch(self, serie: pd.Series,
                      p: int = 1, q: int = 1,
                      media: str = "AR",
                      lags_media: int = 1,
                      distribuicao: str = "normal") -> Dict:
        """
        Ajusta modelo GARCH à série temporal.
        
        Args:
            serie: Série de retornos/variações
            p: Ordem do componente GARCH (volatilidade passada)
            q: Ordem do componente ARCH (choques passados)
            media: Modelo para a média ('Zero', 'Constant', 'AR')
            lags_media: Lags para modelo AR na média
            distribuicao: Distribuição dos erros ('normal', 't', 'skewt')
        
        Returns:
            Dicionário com resultados do ajuste
        """
        print(f"\n📈 Ajustando modelo GARCH({p},{q})...")
        
        serie_limpa = serie.dropna()
        
        if not ARCH_DISPONIVEL:
            print("  ⚠ Biblioteca arch não disponível")
            return self._garch_simplificado(serie_limpa, p, q)
        
        try:
            # Criar modelo
            self.modelo = arch_model(
                serie_limpa * 100,  # Escalar para melhor ajuste
                mean=media,
                lags=lags_media if media == "AR" else 0,
                vol="GARCH",
                p=p, q=q,
                dist=distribuicao
            )
            
            # Ajustar
            self.modelo_ajustado = self.modelo.fit(disp="off")
            
            # Parâmetros
            self.parametros = {
                "tipo": "GARCH",
                "p": p,
                "q": q,
                "media": media,
                "distribuicao": distribuicao,
                "aic": self.modelo_ajustado.aic,
                "bic": self.modelo_ajustado.bic,
                "log_likelihood": self.modelo_ajustado.loglikelihood,
                "parametros_estimados": dict(self.modelo_ajustado.params)
            }
            
            # Volatilidade condicional
            volatilidade = self.modelo_ajustado.conditional_volatility / 100
            
            # Diagnóstico
            self.diagnostico = self._diagnosticar(self.modelo_ajustado)
            
            print(f"  ✓ Modelo ajustado")
            print(f"  📊 AIC: {self.parametros['aic']:.2f}")
            print(f"  📊 Volatilidade média: {volatilidade.mean()*100:.2f}%")
            
            return {
                "modelo": self.modelo_ajustado,
                "parametros": self.parametros,
                "volatilidade": volatilidade,
                "diagnostico": self.diagnostico,
                "resumo": self.modelo_ajustado.summary()
            }
            
        except Exception as e:
            print(f"  ⚠ Erro ao ajustar GARCH: {e}")
            return None
    
    def ajustar_egarch(self, serie: pd.Series,
                       p: int = 1, q: int = 1) -> Dict:
        """
        Ajusta modelo EGARCH (Exponential GARCH).
        
        EGARCH captura efeitos assimétricos onde choques negativos
        têm impacto diferente de choques positivos na volatilidade.
        
        Args:
            serie: Série de retornos/variações
            p: Ordem do componente GARCH
            q: Ordem do componente ARCH
        
        Returns:
            Dicionário com resultados
        """
        print(f"\n📈 Ajustando modelo EGARCH({p},{q})...")
        
        serie_limpa = serie.dropna()
        
        if not ARCH_DISPONIVEL:
            print("  ⚠ Biblioteca arch não disponível")
            return None
        
        try:
            self.modelo = arch_model(
                serie_limpa * 100,
                mean="AR",
                lags=1,
                vol="EGARCH",
                p=p, q=q
            )
            
            self.modelo_ajustado = self.modelo.fit(disp="off")
            
            # Verificar assimetria
            params = dict(self.modelo_ajustado.params)
            gamma = params.get("gamma[1]", 0)
            
            self.parametros = {
                "tipo": "EGARCH",
                "p": p,
                "q": q,
                "aic": self.modelo_ajustado.aic,
                "bic": self.modelo_ajustado.bic,
                "parametros_estimados": params,
                "gamma": gamma,
                "efeito_assimetrico": gamma != 0
            }
            
            volatilidade = self.modelo_ajustado.conditional_volatility / 100
            
            print(f"  ✓ Modelo ajustado")
            print(f"  📊 Parâmetro gamma (assimetria): {gamma:.4f}")
            if gamma < 0:
                print("    → Choques negativos aumentam mais a volatilidade")
            elif gamma > 0:
                print("    → Choques positivos aumentam mais a volatilidade")
            
            return {
                "modelo": self.modelo_ajustado,
                "parametros": self.parametros,
                "volatilidade": volatilidade
            }
            
        except Exception as e:
            print(f"  ⚠ Erro ao ajustar EGARCH: {e}")
            return None
    
    def ajustar_gjr_garch(self, serie: pd.Series,
                          p: int = 1, o: int = 1, q: int = 1) -> Dict:
        """
        Ajusta modelo GJR-GARCH (Glosten-Jagannathan-Runkle).
        
        Similar ao EGARCH, captura efeitos assimétricos.
        
        Args:
            serie: Série de retornos/variações
            p: Ordem GARCH
            o: Ordem do termo assimétrico
            q: Ordem ARCH
        
        Returns:
            Dicionário com resultados
        """
        print(f"\n📈 Ajustando modelo GJR-GARCH({p},{o},{q})...")
        
        serie_limpa = serie.dropna()
        
        if not ARCH_DISPONIVEL:
            print("  ⚠ Biblioteca arch não disponível")
            return None
        
        try:
            self.modelo = arch_model(
                serie_limpa * 100,
                mean="AR",
                lags=1,
                vol="GARCH",
                p=p, o=o, q=q
            )
            
            self.modelo_ajustado = self.modelo.fit(disp="off")
            
            self.parametros = {
                "tipo": "GJR-GARCH",
                "p": p, "o": o, "q": q,
                "aic": self.modelo_ajustado.aic,
                "bic": self.modelo_ajustado.bic,
                "parametros_estimados": dict(self.modelo_ajustado.params)
            }
            
            volatilidade = self.modelo_ajustado.conditional_volatility / 100
            
            print(f"  ✓ Modelo ajustado")
            print(f"  📊 AIC: {self.parametros['aic']:.2f}")
            
            return {
                "modelo": self.modelo_ajustado,
                "parametros": self.parametros,
                "volatilidade": volatilidade
            }
            
        except Exception as e:
            print(f"  ⚠ Erro ao ajustar GJR-GARCH: {e}")
            return None
    
    def _garch_simplificado(self, serie: pd.Series, p: int, q: int) -> Dict:
        """Implementação simplificada de GARCH sem biblioteca arch."""
        print("  📊 Usando estimativa de volatilidade simplificada...")
        
        # Volatilidade como desvio padrão móvel
        volatilidade = serie.rolling(window=12).std()
        
        return {
            "modelo": None,
            "parametros": {"tipo": "GARCH_simplificado", "p": p, "q": q},
            "volatilidade": volatilidade
        }
    
    def _diagnosticar(self, modelo_ajustado) -> Dict:
        """Diagnóstico do modelo GARCH."""
        residuos = modelo_ajustado.std_resid
        
        diagnostico = {
            "media_residuos": residuos.mean(),
            "std_residuos": residuos.std(),
            "assimetria_residuos": stats.skew(residuos.dropna()),
            "curtose_residuos": stats.kurtosis(residuos.dropna())
        }
        
        # Teste de Ljung-Box nos resíduos padronizados ao quadrado
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            resid_sq = residuos ** 2
            lb = acorr_ljungbox(resid_sq.dropna(), lags=[12], return_df=True)
            diagnostico["lb_stat_resid_sq"] = lb["lb_stat"].values[0]
            diagnostico["lb_pvalor_resid_sq"] = lb["lb_pvalue"].values[0]
            diagnostico["arch_efeitos_removidos"] = lb["lb_pvalue"].values[0] > 0.05
        except:
            pass
        
        return diagnostico
    
    def selecionar_melhor_modelo(self, serie: pd.Series,
                                  modelos: List[str] = None) -> Dict:
        """
        Seleciona o melhor modelo GARCH baseado em critérios de informação.
        
        Args:
            serie: Série temporal
            modelos: Lista de modelos a testar ['GARCH', 'EGARCH', 'GJR']
        
        Returns:
            Dicionário com o melhor modelo
        """
        print("\n🔍 Selecionando melhor modelo GARCH...")
        
        modelos = modelos or ["GARCH", "EGARCH", "GJR"]
        resultados = {}
        
        for tipo in modelos:
            try:
                if tipo == "GARCH":
                    resultado = self.ajustar_garch(serie)
                elif tipo == "EGARCH":
                    resultado = self.ajustar_egarch(serie)
                elif tipo == "GJR":
                    resultado = self.ajustar_gjr_garch(serie)
                
                if resultado:
                    resultados[tipo] = resultado
            except:
                continue
        
        if not resultados:
            return None
        
        # Selecionar por menor AIC
        melhor = min(resultados.items(), 
                    key=lambda x: x[1]["parametros"]["aic"])
        
        print(f"\n  ✓ Melhor modelo: {melhor[0]}")
        print(f"    AIC: {melhor[1]['parametros']['aic']:.2f}")
        
        return melhor[1]
    
    def prever_volatilidade(self, horizonte: int = None) -> Dict:
        """
        Prevê a volatilidade futura.
        
        Args:
            horizonte: Número de períodos para prever
        
        Returns:
            Dicionário com previsões de volatilidade
        """
        if self.modelo_ajustado is None:
            print("  ⚠ Modelo não ajustado")
            return None
        
        horizonte = horizonte or HORIZONTE_PREVISAO
        
        print(f"\n🔮 Prevendo volatilidade para {horizonte} períodos...")
        
        try:
            forecast = self.modelo_ajustado.forecast(horizon=horizonte)
            
            # Volatilidade prevista (desvio padrão)
            volatilidade_prevista = np.sqrt(forecast.variance.iloc[-1].values) / 100
            
            # Variância prevista
            variancia_prevista = forecast.variance.iloc[-1].values / 10000
            
            self.previsoes = {
                "volatilidade": volatilidade_prevista,
                "variancia": variancia_prevista,
                "horizonte": horizonte
            }
            
            print(f"  ✓ Previsões geradas")
            print(f"  📊 Volatilidade média prevista: {volatilidade_prevista.mean()*100:.2f}%")
            
            return self.previsoes
            
        except Exception as e:
            print(f"  ⚠ Erro na previsão: {e}")
            return None
    
    def identificar_clusters_volatilidade(self, volatilidade: pd.Series,
                                          limiar_alto: float = None) -> Dict:
        """
        Identifica clusters de alta volatilidade.
        
        Args:
            volatilidade: Série de volatilidade condicional
            limiar_alto: Limite para alta volatilidade
        
        Returns:
            Dicionário com períodos de clusters
        """
        if limiar_alto is None:
            limiar_alto = volatilidade.mean() + volatilidade.std()
        
        alta_vol = volatilidade > limiar_alto
        
        # Identificar clusters (períodos consecutivos de alta volatilidade)
        clusters = []
        inicio_cluster = None
        
        for i, (idx, alta) in enumerate(alta_vol.items()):
            if alta and inicio_cluster is None:
                inicio_cluster = idx
            elif not alta and inicio_cluster is not None:
                clusters.append({
                    "inicio": inicio_cluster,
                    "fim": idx,
                    "duracao": i - list(alta_vol.index).index(inicio_cluster)
                })
                inicio_cluster = None
        
        # Período mais volátil
        if len(volatilidade) > 0:
            idx_max = volatilidade.idxmax()
            periodo_pico = {
                "data": idx_max,
                "volatilidade": volatilidade.loc[idx_max]
            }
        else:
            periodo_pico = None
        
        return {
            "limiar_alto": limiar_alto,
            "clusters": clusters,
            "n_clusters": len(clusters),
            "periodo_pico": periodo_pico,
            "percentual_alta_vol": alta_vol.mean() * 100
        }
    
    def calcular_var(self, serie: pd.Series,
                     nivel_confianca: float = 0.95,
                     horizonte: int = 1) -> Dict:
        """
        Calcula Value at Risk (VaR) usando volatilidade GARCH.
        
        Args:
            serie: Série de retornos
            nivel_confianca: Nível de confiança (ex: 0.95 para 95%)
            horizonte: Horizonte em dias/períodos
        
        Returns:
            Dicionário com VaR
        """
        if self.modelo_ajustado is None:
            return None
        
        vol = self.modelo_ajustado.conditional_volatility.iloc[-1] / 100
        media = serie.mean()
        
        z = stats.norm.ppf(1 - nivel_confianca)
        
        var = media + z * vol * np.sqrt(horizonte)
        
        return {
            "var": var,
            "nivel_confianca": nivel_confianca,
            "horizonte": horizonte,
            "volatilidade_atual": vol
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
    
    # Ajustar modelos GARCH
    modelo_garch = ModeloGARCH()
    
    serie = dados_processados["ipca_geral"]["variacao_mensal"]
    
    # Selecionar melhor modelo
    resultado = modelo_garch.selecionar_melhor_modelo(serie)
    
    if resultado:
        # Previsão de volatilidade
        previsoes = modelo_garch.prever_volatilidade(horizonte=12)
        
        # Identificar clusters
        if "volatilidade" in resultado:
            clusters = modelo_garch.identificar_clusters_volatilidade(
                resultado["volatilidade"]
            )
            print(f"\n  📊 Clusters de alta volatilidade: {clusters['n_clusters']}")


if __name__ == "__main__":
    main()
