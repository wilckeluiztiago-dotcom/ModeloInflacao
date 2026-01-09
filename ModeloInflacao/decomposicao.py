"""
Módulo de Decomposição - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Decomposição de séries temporais em tendência, sazonalidade e resíduo
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from scipy import signal
from scipy.fft import fft, fftfreq
import warnings
warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.seasonal import seasonal_decompose, STL
    from statsmodels.tsa.filters.hp_filter import hpfilter
    STATSMODELS_DISPONIVEL = True
except ImportError:
    STATSMODELS_DISPONIVEL = False
    print("⚠ statsmodels não disponível. Usando decomposição simplificada.")

from configuracao import (
    DIRETORIO_RESULTADOS, DIRETORIO_GRAFICOS,
    obter_caminho_resultado
)


class DecompositorSeriesTemporal:
    """
    Classe para decomposição de séries temporais.
    
    Implementa múltiplos métodos de decomposição:
    - Decomposição clássica (aditiva/multiplicativa)
    - STL (Seasonal-Trend decomposition using LOESS)
    - Filtro Hodrick-Prescott
    - Análise de Fourier
    """
    
    def __init__(self):
        self.resultados = {}
    
    def decomposicao_classica(self, serie: pd.Series,
                               periodo: int = 12,
                               modelo: str = "additive") -> Dict:
        """
        Realiza decomposição clássica da série temporal.
        
        Args:
            serie: Série temporal
            periodo: Período da sazonalidade (12 para mensal)
            modelo: 'additive' ou 'multiplicative'
        
        Returns:
            Dicionário com componentes
        """
        print(f"\n📈 Decomposição Clássica ({modelo})...")
        
        # Remover NaN
        serie_limpa = serie.dropna()
        
        if len(serie_limpa) < 2 * periodo:
            print("  ⚠ Série muito curta para decomposição")
            return None
        
        if STATSMODELS_DISPONIVEL:
            try:
                decomposicao = seasonal_decompose(
                    serie_limpa,
                    model=modelo,
                    period=periodo,
                    extrapolate_trend="freq"
                )
                
                resultado = {
                    "tendencia": decomposicao.trend,
                    "sazonalidade": decomposicao.seasonal,
                    "residuo": decomposicao.resid,
                    "observado": decomposicao.observed,
                    "modelo": modelo,
                    "periodo": periodo
                }
                
                print("  ✓ Decomposição clássica concluída")
                return resultado
                
            except Exception as e:
                print(f"  ⚠ Erro na decomposição: {e}")
        
        # Fallback: decomposição manual simplificada
        return self._decomposicao_manual(serie_limpa, periodo, modelo)
    
    def _decomposicao_manual(self, serie: pd.Series,
                              periodo: int,
                              modelo: str) -> Dict:
        """Decomposição manual simplificada."""
        
        # Tendência via média móvel
        tendencia = serie.rolling(window=periodo, center=True).mean()
        
        # Sazonalidade
        if modelo == "additive":
            dessazonalizado = serie - tendencia
        else:
            dessazonalizado = serie / tendencia
        
        # Média sazonal por período
        indices = np.arange(len(serie)) % periodo
        sazonalidade = pd.Series(index=serie.index, dtype=float)
        
        for i in range(periodo):
            mascara = indices == i
            media_sazonal = dessazonalizado[mascara].mean()
            sazonalidade.iloc[mascara] = media_sazonal
        
        # Resíduo
        if modelo == "additive":
            residuo = serie - tendencia - sazonalidade
        else:
            residuo = serie / (tendencia * sazonalidade)
        
        return {
            "tendencia": tendencia,
            "sazonalidade": sazonalidade,
            "residuo": residuo,
            "observado": serie,
            "modelo": modelo,
            "periodo": periodo
        }
    
    def decomposicao_stl(self, serie: pd.Series,
                         periodo: int = 12,
                         robusto: bool = True) -> Dict:
        """
        Realiza decomposição STL (Seasonal-Trend using LOESS).
        
        STL é mais robusto a outliers que a decomposição clássica.
        
        Args:
            serie: Série temporal
            periodo: Período da sazonalidade
            robusto: Se True, usa estimação robusta
        
        Returns:
            Dicionário com componentes
        """
        print("\n📈 Decomposição STL...")
        
        serie_limpa = serie.dropna()
        
        if len(serie_limpa) < 2 * periodo:
            print("  ⚠ Série muito curta para decomposição STL")
            return None
        
        if not STATSMODELS_DISPONIVEL:
            print("  ⚠ STL requer statsmodels. Usando decomposição clássica.")
            return self.decomposicao_classica(serie, periodo)
        
        try:
            stl = STL(
                serie_limpa,
                period=periodo,
                robust=robusto
            )
            decomposicao = stl.fit()
            
            resultado = {
                "tendencia": decomposicao.trend,
                "sazonalidade": decomposicao.seasonal,
                "residuo": decomposicao.resid,
                "observado": serie_limpa,
                "pesos": decomposicao.weights if hasattr(decomposicao, "weights") else None,
                "periodo": periodo,
                "robusto": robusto
            }
            
            print("  ✓ Decomposição STL concluída")
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro na decomposição STL: {e}")
            return self.decomposicao_classica(serie, periodo)
    
    def filtro_hodrick_prescott(self, serie: pd.Series,
                                 lamb: float = 14400) -> Dict:
        """
        Aplica filtro Hodrick-Prescott para separar tendência e ciclo.
        
        Args:
            serie: Série temporal
            lamb: Parâmetro de suavização (14400 para dados mensais)
        
        Returns:
            Dicionário com tendência e ciclo
        """
        print("\n📈 Filtro Hodrick-Prescott...")
        
        serie_limpa = serie.dropna()
        
        if not STATSMODELS_DISPONIVEL:
            print("  ⚠ Filtro HP requer statsmodels")
            return None
        
        try:
            ciclo, tendencia = hpfilter(serie_limpa, lamb=lamb)
            
            resultado = {
                "tendencia": tendencia,
                "ciclo": ciclo,
                "observado": serie_limpa,
                "lambda": lamb
            }
            
            print("  ✓ Filtro HP aplicado")
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro no filtro HP: {e}")
            return None
    
    def analise_fourier(self, serie: pd.Series,
                        frequencias_principais: int = 5) -> Dict:
        """
        Realiza análise de Fourier para identificar ciclos.
        
        Args:
            serie: Série temporal
            frequencias_principais: Número de frequências principais a retornar
        
        Returns:
            Dicionário com análise espectral
        """
        print("\n📈 Análise de Fourier...")
        
        serie_limpa = serie.dropna()
        n = len(serie_limpa)
        
        if n < 12:
            print("  ⚠ Série muito curta para análise de Fourier")
            return None
        
        # FFT
        valores_fft = fft(serie_limpa.values)
        frequencias = fftfreq(n, d=1)  # d=1 para dados mensais
        
        # Magnitude (apenas frequências positivas)
        magnitude = np.abs(valores_fft[:n//2])
        freq_positivas = frequencias[:n//2]
        
        # Converter frequência para período
        periodos = np.zeros_like(freq_positivas)
        mascara_nao_zero = freq_positivas != 0
        periodos[mascara_nao_zero] = 1 / freq_positivas[mascara_nao_zero]
        
        # Ordenar por magnitude
        indices_ordenados = np.argsort(magnitude)[::-1]
        
        # Principais frequências (ignorando DC component)
        principais = []
        for idx in indices_ordenados[1:frequencias_principais + 1]:
            if freq_positivas[idx] > 0:
                principais.append({
                    "frequencia": freq_positivas[idx],
                    "periodo_meses": periodos[idx],
                    "magnitude": magnitude[idx],
                    "potencia_relativa": (magnitude[idx] ** 2) / (np.sum(magnitude ** 2))
                })
        
        resultado = {
            "frequencias": freq_positivas,
            "magnitudes": magnitude,
            "periodos": periodos,
            "principais": principais,
            "potencia_total": np.sum(magnitude ** 2)
        }
        
        print(f"  ✓ Análise de Fourier concluída")
        print(f"  📊 Principais ciclos identificados:")
        for i, p in enumerate(principais[:3], 1):
            print(f"    {i}. Período: {p['periodo_meses']:.1f} meses (potência: {p['potencia_relativa']*100:.1f}%)")
        
        return resultado
    
    def media_movel(self, serie: pd.Series,
                    janelas: list = [3, 6, 12]) -> pd.DataFrame:
        """
        Calcula médias móveis com diferentes janelas.
        
        Args:
            serie: Série temporal
            janelas: Lista de tamanhos de janela
        
        Returns:
            DataFrame com médias móveis
        """
        df = pd.DataFrame({"original": serie})
        
        for janela in janelas:
            # Média móvel simples
            df[f"mm_{janela}"] = serie.rolling(window=janela).mean()
            
            # Média móvel exponencial
            df[f"mme_{janela}"] = serie.ewm(span=janela, adjust=False).mean()
        
        return df
    
    def extrair_tendencia(self, serie: pd.Series,
                          metodo: str = "hp") -> pd.Series:
        """
        Extrai apenas a tendência da série.
        
        Args:
            serie: Série temporal
            metodo: 'hp' (Hodrick-Prescott), 'mm' (média móvel), 'stl'
        
        Returns:
            Série com a tendência
        """
        if metodo == "hp":
            resultado = self.filtro_hodrick_prescott(serie)
            if resultado:
                return resultado["tendencia"]
        
        elif metodo == "stl":
            resultado = self.decomposicao_stl(serie)
            if resultado:
                return resultado["tendencia"]
        
        elif metodo == "mm":
            return serie.rolling(window=12, center=True).mean()
        
        # Fallback
        return serie.rolling(window=12, center=True).mean()
    
    def extrair_sazonalidade(self, serie: pd.Series,
                              periodo: int = 12) -> pd.DataFrame:
        """
        Extrai componente sazonal e calcula índices sazonais.
        
        Args:
            serie: Série temporal
            periodo: Período da sazonalidade
        
        Returns:
            DataFrame com índices sazonais por mês
        """
        resultado = self.decomposicao_stl(serie, periodo)
        
        if resultado is None:
            resultado = self.decomposicao_classica(serie, periodo)
        
        if resultado is None:
            return None
        
        sazonalidade = resultado["sazonalidade"]
        
        # Calcular índice sazonal médio por mês
        if hasattr(sazonalidade.index, 'month'):
            meses = sazonalidade.index.month
        else:
            meses = np.arange(len(sazonalidade)) % 12 + 1
        
        indices_sazonais = pd.DataFrame({
            "mes": meses,
            "sazonal": sazonalidade.values
        })
        
        indice_medio = indices_sazonais.groupby("mes")["sazonal"].agg(["mean", "std"]).reset_index()
        indice_medio.columns = ["mes", "indice_sazonal_medio", "desvio_padrao"]
        
        # Normalizar para média = 0 (aditivo) ou média = 1 (multiplicativo)
        indice_medio["indice_normalizado"] = (
            indice_medio["indice_sazonal_medio"] - indice_medio["indice_sazonal_medio"].mean()
        )
        
        return indice_medio
    
    def avaliar_componentes(self, decomposicao: Dict) -> Dict:
        """
        Avalia a qualidade e importância dos componentes.
        
        Args:
            decomposicao: Resultado da decomposição
        
        Returns:
            Dicionário com métricas de avaliação
        """
        if decomposicao is None:
            return None
        
        observado = decomposicao["observado"]
        tendencia = decomposicao["tendencia"]
        sazonalidade = decomposicao["sazonalidade"]
        residuo = decomposicao["residuo"]
        
        # Variância de cada componente
        var_total = observado.var()
        var_tendencia = tendencia.dropna().var()
        var_sazonalidade = sazonalidade.dropna().var()
        var_residuo = residuo.dropna().var()
        
        # Proporção da variância explicada
        if var_total > 0:
            prop_tendencia = var_tendencia / var_total
            prop_sazonalidade = var_sazonalidade / var_total
            prop_residuo = var_residuo / var_total
        else:
            prop_tendencia = prop_sazonalidade = prop_residuo = 0
        
        # Força da sazonalidade
        # FS = max(0, 1 - Var(R) / Var(S + R))
        var_saz_res = (sazonalidade + residuo).dropna().var()
        if var_saz_res > 0:
            forca_sazonalidade = max(0, 1 - var_residuo / var_saz_res)
        else:
            forca_sazonalidade = 0
        
        # Força da tendência
        var_tend_res = (tendencia + residuo).dropna().var()
        if var_tend_res > 0:
            forca_tendencia = max(0, 1 - var_residuo / var_tend_res)
        else:
            forca_tendencia = 0
        
        return {
            "variancia_total": var_total,
            "variancia_tendencia": var_tendencia,
            "variancia_sazonalidade": var_sazonalidade,
            "variancia_residuo": var_residuo,
            "proporcao_tendencia": prop_tendencia,
            "proporcao_sazonalidade": prop_sazonalidade,
            "proporcao_residuo": prop_residuo,
            "forca_sazonalidade": forca_sazonalidade,
            "forca_tendencia": forca_tendencia
        }
    
    def executar_decomposicao_completa(self, df: pd.DataFrame,
                                        coluna_valor: str = "variacao_mensal",
                                        coluna_data: str = "data") -> Dict:
        """
        Executa decomposição completa com múltiplos métodos.
        
        Args:
            df: DataFrame com dados
            coluna_valor: Coluna com valores
            coluna_data: Coluna com datas
        
        Returns:
            Dicionário com todos os resultados
        """
        print("\n" + "="*60)
        print("  DECOMPOSIÇÃO DE SÉRIES TEMPORAIS")
        print("="*60)
        
        # Preparar série
        serie = df.set_index(coluna_data)[coluna_valor].sort_index()
        
        resultados = {}
        
        # 1. Decomposição Clássica Aditiva
        resultados["classica_aditiva"] = self.decomposicao_classica(
            serie, periodo=12, modelo="additive"
        )
        
        # 2. Decomposição Clássica Multiplicativa
        if (serie > 0).all():  # Multiplicativo requer valores positivos
            resultados["classica_multiplicativa"] = self.decomposicao_classica(
                serie, periodo=12, modelo="multiplicative"
            )
        
        # 3. Decomposição STL
        resultados["stl"] = self.decomposicao_stl(serie, periodo=12)
        
        # 4. Filtro Hodrick-Prescott
        resultados["hodrick_prescott"] = self.filtro_hodrick_prescott(serie)
        
        # 5. Análise de Fourier
        resultados["fourier"] = self.analise_fourier(serie)
        
        # 6. Médias móveis
        resultados["medias_moveis"] = self.media_movel(serie)
        
        # 7. Índices sazonais
        resultados["indices_sazonais"] = self.extrair_sazonalidade(serie)
        
        # 8. Avaliação dos componentes (usando STL como referência)
        if resultados["stl"]:
            resultados["avaliacao"] = self.avaliar_componentes(resultados["stl"])
            
            print("\n📊 Avaliação dos Componentes:")
            aval = resultados["avaliacao"]
            print(f"  - Força da tendência: {aval['forca_tendencia']*100:.1f}%")
            print(f"  - Força da sazonalidade: {aval['forca_sazonalidade']*100:.1f}%")
            print(f"  - Variância explicada pela tendência: {aval['proporcao_tendencia']*100:.1f}%")
            print(f"  - Variância explicada pela sazonalidade: {aval['proporcao_sazonalidade']*100:.1f}%")
        
        self.resultados = resultados
        
        print("\n" + "="*60)
        print("  DECOMPOSIÇÃO CONCLUÍDA")
        print("="*60)
        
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
    
    # Decomposição
    decompositor = DecompositorSeriesTemporal()
    resultados = decompositor.executar_decomposicao_completa(
        dados_processados["ipca_geral"],
        coluna_valor="variacao_mensal"
    )


if __name__ == "__main__":
    main()
