"""
Módulo Prophet - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Modelo Prophet do Facebook para séries temporais
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

try:
    from prophet import Prophet
    from prophet.diagnostics import cross_validation, performance_metrics
    PROPHET_DISPONIVEL = True
except ImportError:
    try:
        from fbprophet import Prophet
        from fbprophet.diagnostics import cross_validation, performance_metrics
        PROPHET_DISPONIVEL = True
    except ImportError:
        PROPHET_DISPONIVEL = False
        print("⚠ Prophet não disponível")

from configuracao import (
    PROPHET_CONFIG, FERIADOS_BRASIL, HORIZONTE_PREVISAO,
    INTERVALO_CONFIANCA, obter_caminho_modelo
)


class ModeloProphet:
    """
    Classe para modelo Prophet do Facebook.
    
    Prophet é eficaz para séries com:
    - Forte sazonalidade
    - Feriados
    - Mudanças de tendência
    - Dados ausentes
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or PROPHET_CONFIG
        self.modelo = None
        self.modelo_ajustado = None
        self.parametros = {}
        self.previsoes = None
        self.metricas_cv = None
    
    def preparar_dados(self, df: pd.DataFrame,
                       coluna_data: str = "data",
                       coluna_valor: str = "variacao_mensal") -> pd.DataFrame:
        """
        Prepara dados no formato esperado pelo Prophet.
        
        Prophet requer colunas 'ds' (data) e 'y' (valor).
        
        Args:
            df: DataFrame original
            coluna_data: Nome da coluna de data
            coluna_valor: Nome da coluna de valor
        
        Returns:
            DataFrame no formato Prophet
        """
        df_prophet = pd.DataFrame({
            "ds": pd.to_datetime(df[coluna_data]),
            "y": df[coluna_valor].values
        })
        
        return df_prophet.dropna()
    
    def criar_modelo(self, feriados: bool = True) -> None:
        """
        Cria instância do modelo Prophet.
        
        Args:
            feriados: Se True, inclui feriados brasileiros
        """
        if not PROPHET_DISPONIVEL:
            print("  ⚠ Prophet não disponível")
            return
        
        # Criar DataFrame de feriados
        if feriados and FERIADOS_BRASIL:
            df_feriados = pd.DataFrame(FERIADOS_BRASIL)
            df_feriados["ds"] = pd.to_datetime(df_feriados["ds"])
        else:
            df_feriados = None
        
        self.modelo = Prophet(
            yearly_seasonality=self.config.get("yearly_seasonality", True),
            weekly_seasonality=self.config.get("weekly_seasonality", False),
            daily_seasonality=self.config.get("daily_seasonality", False),
            changepoint_prior_scale=self.config.get("changepoint_prior_scale", 0.05),
            seasonality_prior_scale=self.config.get("seasonality_prior_scale", 10),
            holidays_prior_scale=self.config.get("holidays_prior_scale", 10),
            mcmc_samples=self.config.get("mcmc_samples", 0),
            interval_width=INTERVALO_CONFIANCA,
            holidays=df_feriados
        )
        
        # Adicionar sazonalidade mensal customizada
        self.modelo.add_seasonality(
            name="monthly",
            period=30.5,
            fourier_order=5
        )
    
    def ajustar(self, df: pd.DataFrame,
                coluna_data: str = "data",
                coluna_valor: str = "variacao_mensal") -> Dict:
        """
        Ajusta modelo Prophet aos dados.
        
        Args:
            df: DataFrame com dados
            coluna_data: Coluna de data
            coluna_valor: Coluna de valor
        
        Returns:
            Dicionário com resultados
        """
        print("\n📈 Ajustando modelo Prophet...")
        
        if not PROPHET_DISPONIVEL:
            print("  ⚠ Prophet não disponível")
            return self._prophet_simplificado(df, coluna_data, coluna_valor)
        
        # Preparar dados
        df_prophet = self.preparar_dados(df, coluna_data, coluna_valor)
        
        # Criar modelo
        self.criar_modelo()
        
        try:
            # Ajustar
            self.modelo_ajustado = self.modelo.fit(df_prophet)
            
            # Componentes
            componentes = self._extrair_componentes(df_prophet)
            
            # Changepoints
            changepoints = self.modelo.changepoints
            
            self.parametros = {
                "n_observacoes": len(df_prophet),
                "n_changepoints": len(changepoints),
                "periodo_inicio": df_prophet["ds"].min(),
                "periodo_fim": df_prophet["ds"].max(),
                "changepoints": changepoints.tolist() if len(changepoints) > 0 else []
            }
            
            print(f"  ✓ Modelo ajustado")
            print(f"  📊 Observações: {self.parametros['n_observacoes']}")
            print(f"  📊 Changepoints detectados: {self.parametros['n_changepoints']}")
            
            return {
                "modelo": self.modelo,
                "parametros": self.parametros,
                "componentes": componentes
            }
            
        except Exception as e:
            print(f"  ⚠ Erro ao ajustar Prophet: {e}")
            return None
    
    def _prophet_simplificado(self, df: pd.DataFrame,
                               coluna_data: str,
                               coluna_valor: str) -> Dict:
        """Previsão simplificada sem Prophet."""
        print("  📊 Usando modelo de tendência + sazonalidade simplificado...")
        
        df_temp = df[[coluna_data, coluna_valor]].copy()
        df_temp = df_temp.sort_values(coluna_data)
        
        # Tendência (média móvel)
        tendencia = df_temp[coluna_valor].rolling(12, center=True).mean()
        
        # Sazonalidade (média por mês)
        df_temp["mes"] = pd.to_datetime(df_temp[coluna_data]).dt.month
        sazonal = df_temp.groupby("mes")[coluna_valor].mean()
        
        return {
            "modelo": None,
            "parametros": {"tipo": "simplificado"},
            "componentes": {
                "tendencia": tendencia,
                "sazonalidade": sazonal
            }
        }
    
    def _extrair_componentes(self, df_prophet: pd.DataFrame) -> Dict:
        """Extrai componentes do modelo Prophet."""
        forecast = self.modelo.predict(df_prophet)
        
        componentes = {
            "tendencia": forecast["trend"],
            "sazonalidade_anual": forecast.get("yearly", pd.Series()),
            "sazonalidade_mensal": forecast.get("monthly", pd.Series()),
            "feriados": forecast.get("holidays", pd.Series()),
            "yhat": forecast["yhat"],
            "yhat_lower": forecast["yhat_lower"],
            "yhat_upper": forecast["yhat_upper"]
        }
        
        return componentes
    
    def prever(self, horizonte: int = None,
               freq: str = "MS") -> Dict:
        """
        Gera previsões para períodos futuros.
        
        Args:
            horizonte: Número de períodos para prever
            freq: Frequência ('MS' = início do mês)
        
        Returns:
            Dicionário com previsões
        """
        if self.modelo is None:
            print("  ⚠ Modelo não ajustado")
            return None
        
        horizonte = horizonte or HORIZONTE_PREVISAO
        
        print(f"\n🔮 Gerando previsões Prophet para {horizonte} períodos...")
        
        try:
            # Criar DataFrame futuro
            futuro = self.modelo.make_future_dataframe(
                periods=horizonte,
                freq=freq
            )
            
            # Prever
            forecast = self.modelo.predict(futuro)
            
            # Extrair apenas previsões futuras
            previsoes_futuras = forecast.tail(horizonte)
            
            self.previsoes = {
                "datas": previsoes_futuras["ds"].values,
                "valores": previsoes_futuras["yhat"].values,
                "limite_inferior": previsoes_futuras["yhat_lower"].values,
                "limite_superior": previsoes_futuras["yhat_upper"].values,
                "tendencia": previsoes_futuras["trend"].values,
                "horizonte": horizonte,
                "forecast_completo": forecast
            }
            
            print(f"  ✓ Previsões geradas")
            
            # Mostrar previsões
            print(f"\n  📊 Previsões:")
            for i in range(min(6, horizonte)):
                data = pd.Timestamp(self.previsoes["datas"][i])
                val = self.previsoes["valores"][i]
                li = self.previsoes["limite_inferior"][i]
                ls = self.previsoes["limite_superior"][i]
                print(f"    {data.strftime('%Y-%m')}: {val:.2f}% [{li:.2f}%, {ls:.2f}%]")
            
            if horizonte > 6:
                print(f"    ... e mais {horizonte - 6} períodos")
            
            return self.previsoes
            
        except Exception as e:
            print(f"  ⚠ Erro nas previsões: {e}")
            return None
    
    def validacao_cruzada(self, initial: str = "365 days",
                          period: str = "30 days",
                          horizon: str = "90 days") -> Dict:
        """
        Realiza validação cruzada temporal.
        
        Args:
            initial: Período inicial de treino
            period: Intervalo entre cutoffs
            horizon: Horizonte de previsão
        
        Returns:
            Dicionário com métricas de validação
        """
        if self.modelo is None or not PROPHET_DISPONIVEL:
            return None
        
        print(f"\n🔄 Executando validação cruzada...")
        
        try:
            df_cv = cross_validation(
                self.modelo,
                initial=initial,
                period=period,
                horizon=horizon
            )
            
            # Calcular métricas
            metricas = performance_metrics(df_cv)
            
            self.metricas_cv = {
                "mae": metricas["mae"].mean(),
                "mape": metricas["mape"].mean() * 100,
                "rmse": metricas["rmse"].mean(),
                "coverage": metricas["coverage"].mean() * 100,
                "metricas_detalhadas": metricas
            }
            
            print(f"  ✓ Validação cruzada concluída")
            print(f"  📊 MAE: {self.metricas_cv['mae']:.4f}")
            print(f"  📊 MAPE: {self.metricas_cv['mape']:.2f}%")
            print(f"  📊 RMSE: {self.metricas_cv['rmse']:.4f}")
            print(f"  📊 Coverage: {self.metricas_cv['coverage']:.1f}%")
            
            return self.metricas_cv
            
        except Exception as e:
            print(f"  ⚠ Erro na validação cruzada: {e}")
            return None
    
    def detectar_changepoints(self) -> Dict:
        """
        Analisa os changepoints detectados pelo modelo.
        
        Returns:
            Dicionário com informações sobre changepoints
        """
        if self.modelo is None:
            return None
        
        changepoints = self.modelo.changepoints
        
        if len(changepoints) == 0:
            return {"n_changepoints": 0, "changepoints": []}
        
        # Magnitude das mudanças
        deltas = self.modelo.params.get("delta", np.array([]))
        
        changepoint_info = []
        for i, cp in enumerate(changepoints):
            info = {
                "data": cp,
                "magnitude": deltas[0][i] if len(deltas) > 0 else None
            }
            changepoint_info.append(info)
        
        # Ordenar por magnitude absoluta
        if deltas.size > 0:
            changepoint_info.sort(key=lambda x: abs(x["magnitude"] or 0), reverse=True)
        
        return {
            "n_changepoints": len(changepoints),
            "changepoints": changepoint_info[:5],  # Top 5
            "todas_datas": changepoints.tolist()
        }
    
    def obter_componentes(self) -> pd.DataFrame:
        """
        Retorna os componentes do modelo (tendência, sazonalidade).
        
        Returns:
            DataFrame com componentes
        """
        if self.previsoes is None or "forecast_completo" not in self.previsoes:
            return None
        
        forecast = self.previsoes["forecast_completo"]
        
        componentes = forecast[["ds", "trend", "yhat"]].copy()
        
        if "yearly" in forecast.columns:
            componentes["sazonalidade_anual"] = forecast["yearly"]
        
        if "monthly" in forecast.columns:
            componentes["sazonalidade_mensal"] = forecast["monthly"]
        
        if "holidays" in forecast.columns:
            componentes["feriados"] = forecast["holidays"]
        
        return componentes


def main():
    """Função principal para teste do módulo."""
    from coleta_dados import ColetorDadosIPCA
    from processamento import ProcessadorDados
    
    # Coletar e processar dados
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    # Modelo Prophet
    modelo_prophet = ModeloProphet()
    
    df_geral = dados_processados["ipca_geral"]
    
    # Ajustar
    resultado = modelo_prophet.ajustar(df_geral)
    
    if resultado:
        # Previsões
        previsoes = modelo_prophet.prever(horizonte=12)
        
        # Changepoints
        changepoints = modelo_prophet.detectar_changepoints()
        if changepoints:
            print(f"\n  📊 Principais changepoints:")
            for cp in changepoints.get("changepoints", [])[:3]:
                print(f"    - {cp['data']}: magnitude {cp.get('magnitude', 'N/A')}")


if __name__ == "__main__":
    main()
