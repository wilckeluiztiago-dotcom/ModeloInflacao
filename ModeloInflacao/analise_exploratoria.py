"""
Módulo de Análise Exploratória - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Análise exploratória e estatísticas descritivas dos dados do IPCA
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats
from scipy.stats import shapiro, normaltest, jarque_bera, kurtosis, skew
import warnings
warnings.filterwarnings("ignore")

from configuracao import (
    DIRETORIO_RESULTADOS, PESOS_GRUPOS, META_INFLACAO,
    obter_caminho_resultado
)


class AnalisadorExploratorio:
    """
    Classe para análise exploratória dos dados do IPCA.
    
    Realiza estatísticas descritivas, testes de normalidade,
    análise de correlação e identificação de padrões.
    """
    
    def __init__(self):
        self.resultados = {}
    
    def estatisticas_descritivas(self, df: pd.DataFrame, 
                                  colunas: List[str] = None) -> pd.DataFrame:
        """
        Calcula estatísticas descritivas para as colunas especificadas.
        
        Args:
            df: DataFrame com dados
            colunas: Lista de colunas (None = todas numéricas)
        
        Returns:
            DataFrame com estatísticas
        """
        if colunas is None:
            colunas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        estatisticas = []
        
        for coluna in colunas:
            serie = df[coluna].dropna()
            
            if len(serie) == 0:
                continue
            
            estatisticas.append({
                "variavel": coluna,
                "contagem": len(serie),
                "media": serie.mean(),
                "mediana": serie.median(),
                "desvio_padrao": serie.std(),
                "variancia": serie.var(),
                "minimo": serie.min(),
                "maximo": serie.max(),
                "amplitude": serie.max() - serie.min(),
                "quartil_25": serie.quantile(0.25),
                "quartil_75": serie.quantile(0.75),
                "iqr": serie.quantile(0.75) - serie.quantile(0.25),
                "assimetria": skew(serie),
                "curtose": kurtosis(serie),
                "coef_variacao": serie.std() / serie.mean() * 100 if serie.mean() != 0 else np.nan
            })
        
        return pd.DataFrame(estatisticas)
    
    def testes_normalidade(self, serie: pd.Series, 
                           nome: str = "variavel") -> Dict:
        """
        Realiza testes de normalidade em uma série.
        
        Args:
            serie: Série de dados
            nome: Nome da variável
        
        Returns:
            Dicionário com resultados dos testes
        """
        serie_limpa = serie.dropna()
        
        resultados = {"variavel": nome}
        
        # Teste Shapiro-Wilk (melhor para amostras pequenas)
        if len(serie_limpa) >= 3 and len(serie_limpa) <= 5000:
            stat_sw, p_sw = shapiro(serie_limpa)
            resultados["shapiro_wilk_estatistica"] = stat_sw
            resultados["shapiro_wilk_p_valor"] = p_sw
            resultados["shapiro_wilk_normal"] = p_sw > 0.05
        
        # Teste D'Agostino-Pearson (melhor para amostras grandes)
        if len(serie_limpa) >= 20:
            stat_dp, p_dp = normaltest(serie_limpa)
            resultados["dagostino_pearson_estatistica"] = stat_dp
            resultados["dagostino_pearson_p_valor"] = p_dp
            resultados["dagostino_pearson_normal"] = p_dp > 0.05
        
        # Teste Jarque-Bera
        if len(serie_limpa) >= 8:
            stat_jb, p_jb = jarque_bera(serie_limpa)
            resultados["jarque_bera_estatistica"] = stat_jb
            resultados["jarque_bera_p_valor"] = p_jb
            resultados["jarque_bera_normal"] = p_jb > 0.05
        
        return resultados
    
    def matriz_correlacao(self, df: pd.DataFrame, 
                          colunas: List[str] = None,
                          metodo: str = "pearson") -> pd.DataFrame:
        """
        Calcula matriz de correlação.
        
        Args:
            df: DataFrame com dados
            colunas: Lista de colunas
            metodo: 'pearson', 'spearman' ou 'kendall'
        
        Returns:
            Matriz de correlação
        """
        if colunas is None:
            colunas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        return df[colunas].corr(method=metodo)
    
    def analise_tendencia(self, df: pd.DataFrame, 
                          coluna_valor: str,
                          coluna_data: str = "data") -> Dict:
        """
        Analisa a tendência de uma série temporal.
        
        Args:
            df: DataFrame com dados
            coluna_valor: Coluna com valores
            coluna_data: Coluna com datas
        
        Returns:
            Dicionário com análise de tendência
        """
        df_sorted = df.sort_values(coluna_data).reset_index(drop=True)
        
        x = np.arange(len(df_sorted))
        y = df_sorted[coluna_valor].values
        
        # Regressão linear para tendência
        mask = ~np.isnan(y)
        if mask.sum() < 2:
            return {"erro": "Dados insuficientes"}
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x[mask], y[mask])
        
        # Tendência mensal média
        tendencia_mensal = slope
        
        # Tendência anual
        tendencia_anual = slope * 12
        
        # Classificação da tendência
        if p_value > 0.05:
            classificacao = "Sem tendência significativa"
        elif slope > 0.05:
            classificacao = "Tendência de alta forte"
        elif slope > 0:
            classificacao = "Tendência de alta leve"
        elif slope < -0.05:
            classificacao = "Tendência de baixa forte"
        else:
            classificacao = "Tendência de baixa leve"
        
        return {
            "inclinacao": slope,
            "intercepto": intercept,
            "r_quadrado": r_value ** 2,
            "p_valor": p_value,
            "erro_padrao": std_err,
            "tendencia_mensal": tendencia_mensal,
            "tendencia_anual": tendencia_anual,
            "classificacao": classificacao
        }
    
    def analise_sazonalidade(self, df: pd.DataFrame,
                             coluna_valor: str,
                             coluna_data: str = "data") -> Dict:
        """
        Analisa padrões sazonais.
        
        Args:
            df: DataFrame com dados
            coluna_valor: Coluna com valores
            coluna_data: Coluna com datas
        
        Returns:
            Dicionário com análise sazonal
        """
        df_temp = df.copy()
        df_temp["mes"] = df_temp[coluna_data].dt.month
        df_temp["trimestre"] = df_temp[coluna_data].dt.quarter
        
        # Média por mês
        media_mensal = df_temp.groupby("mes")[coluna_valor].agg(["mean", "std"]).reset_index()
        media_mensal.columns = ["mes", "media", "desvio_padrao"]
        
        # Média por trimestre
        media_trimestral = df_temp.groupby("trimestre")[coluna_valor].agg(["mean", "std"]).reset_index()
        media_trimestral.columns = ["trimestre", "media", "desvio_padrao"]
        
        # Identificar meses de alta e baixa
        mes_maior = media_mensal.loc[media_mensal["media"].idxmax(), "mes"]
        mes_menor = media_mensal.loc[media_mensal["media"].idxmin(), "mes"]
        
        # Índice de sazonalidade
        media_geral = df_temp[coluna_valor].mean()
        if media_geral != 0:
            media_mensal["indice_sazonal"] = media_mensal["media"] / media_geral
        else:
            media_mensal["indice_sazonal"] = 1
        
        # Teste de sazonalidade (ANOVA)
        grupos = [grupo[coluna_valor].dropna().values for nome, grupo in df_temp.groupby("mes")]
        grupos_validos = [g for g in grupos if len(g) > 0]
        
        if len(grupos_validos) >= 2:
            f_stat, p_anova = stats.f_oneway(*grupos_validos)
            sazonalidade_significativa = p_anova < 0.05
        else:
            f_stat, p_anova = np.nan, np.nan
            sazonalidade_significativa = False
        
        meses_nomes = {
            1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
            5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
            9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"
        }
        
        return {
            "media_mensal": media_mensal,
            "media_trimestral": media_trimestral,
            "mes_maior_inflacao": meses_nomes.get(mes_maior, "N/A"),
            "mes_menor_inflacao": meses_nomes.get(mes_menor, "N/A"),
            "f_estatistica": f_stat,
            "p_valor_anova": p_anova,
            "sazonalidade_significativa": sazonalidade_significativa
        }
    
    def analise_volatilidade(self, df: pd.DataFrame,
                             coluna_valor: str,
                             janelas: List[int] = [3, 6, 12]) -> pd.DataFrame:
        """
        Analisa a volatilidade ao longo do tempo.
        
        Args:
            df: DataFrame com dados
            coluna_valor: Coluna com valores
            janelas: Tamanhos de janela para cálculo
        
        Returns:
            DataFrame com métricas de volatilidade
        """
        df_vol = df[["data", coluna_valor]].copy()
        
        for janela in janelas:
            df_vol[f"volatilidade_{janela}m"] = df_vol[coluna_valor].rolling(janela).std()
            df_vol[f"media_movel_{janela}m"] = df_vol[coluna_valor].rolling(janela).mean()
        
        return df_vol
    
    def comparacao_com_meta(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compara o IPCA realizado com a meta do BCB.
        
        Args:
            df: DataFrame com IPCA geral
        
        Returns:
            DataFrame com comparação
        """
        df_comp = df[["data"]].copy()
        
        # Identificar coluna de inflação acumulada 12 meses
        col_acum = None
        for col in df.columns:
            if "acumulada_12" in col.lower() or "acum_12" in col.lower():
                col_acum = col
                break
        
        if col_acum is None:
            # Calcular a partir da variação mensal
            if "variacao_mensal" in df.columns:
                df_comp["ipca_12m"] = df["variacao_mensal"].rolling(12).apply(
                    lambda x: (1 + x/100).prod() * 100 - 100, raw=True
                )
            else:
                print("  ⚠ Não foi possível calcular IPCA 12 meses")
                return df_comp
        else:
            df_comp["ipca_12m"] = df[col_acum]
        
        # Adicionar ano e meta
        df_comp["ano"] = df_comp["data"].dt.year
        df_comp["meta"] = df_comp["ano"].map(lambda x: META_INFLACAO.get(x, {}).get("meta", np.nan))
        df_comp["banda_inferior"] = df_comp["ano"].map(lambda x: META_INFLACAO.get(x, {}).get("banda_inferior", np.nan))
        df_comp["banda_superior"] = df_comp["ano"].map(lambda x: META_INFLACAO.get(x, {}).get("banda_superior", np.nan))
        
        # Desvio da meta
        df_comp["desvio_meta"] = df_comp["ipca_12m"] - df_comp["meta"]
        
        # Dentro/fora da banda
        df_comp["dentro_banda"] = (
            (df_comp["ipca_12m"] >= df_comp["banda_inferior"]) & 
            (df_comp["ipca_12m"] <= df_comp["banda_superior"])
        )
        
        return df_comp
    
    def analise_grupos(self, df_grupos: pd.DataFrame) -> Dict:
        """
        Analisa a performance dos grupos do IPCA.
        
        Args:
            df_grupos: DataFrame com IPCA por grupos
        
        Returns:
            Dicionário com análises por grupo
        """
        colunas_grupos = [col for col in df_grupos.columns 
                         if col not in ["data", "ano", "mes", "ipca_ponderado"]]
        
        analises = {}
        
        for grupo in colunas_grupos:
            serie = df_grupos[grupo].dropna()
            
            if len(serie) == 0:
                continue
            
            analises[grupo] = {
                "media": serie.mean(),
                "mediana": serie.median(),
                "desvio_padrao": serie.std(),
                "minimo": serie.min(),
                "maximo": serie.max(),
                "amplitude": serie.max() - serie.min(),
                "coef_variacao": serie.std() / serie.mean() * 100 if serie.mean() != 0 else np.nan,
                "acumulado_total": (1 + serie / 100).prod() * 100 - 100,
                "peso": PESOS_GRUPOS.get(grupo, np.nan)
            }
        
        return analises
    
    def identificar_periodos_criticos(self, df: pd.DataFrame,
                                       coluna_valor: str,
                                       limiar_alto: float = None,
                                       limiar_baixo: float = None) -> Dict:
        """
        Identifica períodos com inflação crítica (alta ou baixa).
        
        Args:
            df: DataFrame com dados
            coluna_valor: Coluna com valores
            limiar_alto: Limite superior (None = média + 2*std)
            limiar_baixo: Limite inferior (None = média - 2*std)
        
        Returns:
            Dicionário com períodos críticos
        """
        serie = df[coluna_valor].dropna()
        
        if limiar_alto is None:
            limiar_alto = serie.mean() + 2 * serie.std()
        if limiar_baixo is None:
            limiar_baixo = serie.mean() - 2 * serie.std()
        
        periodos_alta = df[df[coluna_valor] > limiar_alto][["data", coluna_valor]]
        periodos_baixa = df[df[coluna_valor] < limiar_baixo][["data", coluna_valor]]
        
        return {
            "limiar_alto": limiar_alto,
            "limiar_baixo": limiar_baixo,
            "periodos_alta": periodos_alta,
            "periodos_baixa": periodos_baixa,
            "n_periodos_alta": len(periodos_alta),
            "n_periodos_baixa": len(periodos_baixa),
            "percentual_alta": len(periodos_alta) / len(df) * 100,
            "percentual_baixa": len(periodos_baixa) / len(df) * 100
        }
    
    def executar_analise_completa(self, dados: Dict[str, pd.DataFrame]) -> Dict:
        """
        Executa análise exploratória completa.
        
        Args:
            dados: Dicionário com DataFrames processados
        
        Returns:
            Dicionário com todos os resultados
        """
        print("\n" + "="*60)
        print("  ANÁLISE EXPLORATÓRIA DE DADOS")
        print("="*60)
        
        resultados = {}
        
        # Análise do IPCA Geral
        print("\n📊 Analisando IPCA Geral...")
        
        df_geral = dados.get("ipca_geral")
        if df_geral is not None:
            # Estatísticas descritivas
            estat_desc = self.estatisticas_descritivas(
                df_geral, 
                ["variacao_mensal", "variacao_acumulada_ano", "variacao_acumulada_12_meses"]
            )
            resultados["estatisticas_descritivas"] = estat_desc
            print("  ✓ Estatísticas descritivas calculadas")
            
            # Testes de normalidade
            if "variacao_mensal" in df_geral.columns:
                norm_test = self.testes_normalidade(df_geral["variacao_mensal"], "variacao_mensal")
                resultados["teste_normalidade"] = norm_test
                if norm_test.get("shapiro_wilk_normal"):
                    print("  ✓ Dados seguem distribuição normal (Shapiro-Wilk)")
                else:
                    print("  ⚠ Dados não seguem distribuição normal")
            
            # Análise de tendência
            if "variacao_mensal" in df_geral.columns:
                tendencia = self.analise_tendencia(df_geral, "variacao_mensal")
                resultados["analise_tendencia"] = tendencia
                print(f"  ✓ Tendência: {tendencia.get('classificacao', 'N/A')}")
            
            # Análise de sazonalidade
            if "variacao_mensal" in df_geral.columns:
                sazonalidade = self.analise_sazonalidade(df_geral, "variacao_mensal")
                resultados["analise_sazonalidade"] = sazonalidade
                if sazonalidade.get("sazonalidade_significativa"):
                    print(f"  ✓ Sazonalidade significativa detectada")
                    print(f"    - Maior inflação: {sazonalidade.get('mes_maior_inflacao')}")
                    print(f"    - Menor inflação: {sazonalidade.get('mes_menor_inflacao')}")
            
            # Análise de volatilidade
            if "variacao_mensal" in df_geral.columns:
                volatilidade = self.analise_volatilidade(df_geral, "variacao_mensal")
                resultados["analise_volatilidade"] = volatilidade
                print("  ✓ Análise de volatilidade concluída")
            
            # Comparação com meta
            comparacao_meta = self.comparacao_com_meta(df_geral)
            resultados["comparacao_meta"] = comparacao_meta
            
            dentro_banda = comparacao_meta["dentro_banda"].sum()
            total = len(comparacao_meta.dropna(subset=["dentro_banda"]))
            print(f"  ✓ Comparação com meta: {dentro_banda}/{total} meses dentro da banda")
            
            # Períodos críticos
            if "variacao_mensal" in df_geral.columns:
                periodos = self.identificar_periodos_criticos(df_geral, "variacao_mensal")
                resultados["periodos_criticos"] = periodos
                print(f"  ✓ {periodos['n_periodos_alta']} períodos de alta crítica identificados")
        
        # Análise dos Grupos
        print("\n📊 Analisando IPCA por Grupos...")
        
        df_grupos = dados.get("ipca_grupos")
        if df_grupos is not None:
            analise_grupos = self.analise_grupos(df_grupos)
            resultados["analise_grupos"] = analise_grupos
            
            # Ranking de grupos por inflação média
            ranking = sorted(analise_grupos.items(), 
                           key=lambda x: x[1].get("media", 0), 
                           reverse=True)
            
            print("  ✓ Ranking de inflação média por grupo:")
            for i, (grupo, metricas) in enumerate(ranking[:5], 1):
                print(f"    {i}. {grupo}: {metricas['media']:.2f}%")
            
            # Correlação entre grupos
            colunas_grupos = [col for col in df_grupos.columns 
                             if col not in ["data", "ano", "mes", "ipca_ponderado"]]
            if len(colunas_grupos) > 1:
                correlacao_grupos = self.matriz_correlacao(df_grupos, colunas_grupos)
                resultados["correlacao_grupos"] = correlacao_grupos
                print("  ✓ Matriz de correlação entre grupos calculada")
        
        # Análise dos Subitens
        print("\n📊 Analisando IPCA por Subitens...")
        
        df_subitens = dados.get("ipca_subitens")
        if df_subitens is not None:
            # Subitens com maior inflação acumulada
            if "variacao_mensal" in df_subitens.columns and "subitem" in df_subitens.columns:
                acumulado = df_subitens.groupby("subitem")["variacao_mensal"].apply(
                    lambda x: (1 + x / 100).prod() * 100 - 100
                ).sort_values(ascending=False)
                
                resultados["subitens_maior_alta"] = acumulado.head(10)
                resultados["subitens_maior_queda"] = acumulado.tail(10)
                
                print("  ✓ Top 5 subitens com maior alta:")
                for subitem, valor in acumulado.head(5).items():
                    print(f"    - {subitem}: +{valor:.1f}%")
                
                print("  ✓ Top 5 subitens com maior queda:")
                for subitem, valor in acumulado.tail(5).items():
                    print(f"    - {subitem}: {valor:.1f}%")
        
        # Salvar resultados
        self.resultados = resultados
        self._salvar_resultados()
        
        print("\n" + "="*60)
        print("  ANÁLISE EXPLORATÓRIA CONCLUÍDA")
        print("="*60)
        
        return resultados
    
    def _salvar_resultados(self) -> None:
        """Salva os resultados da análise em arquivos."""
        
        # Estatísticas descritivas
        if "estatisticas_descritivas" in self.resultados:
            caminho = obter_caminho_resultado("estatisticas_descritivas")
            self.resultados["estatisticas_descritivas"].to_csv(caminho, index=False)
            print(f"  💾 Estatísticas salvas: {caminho}")
        
        # Comparação com meta
        if "comparacao_meta" in self.resultados:
            caminho = obter_caminho_resultado("comparacao_meta")
            self.resultados["comparacao_meta"].to_csv(caminho, index=False)
        
        # Análise de grupos
        if "analise_grupos" in self.resultados:
            df_grupos = pd.DataFrame(self.resultados["analise_grupos"]).T
            caminho = obter_caminho_resultado("analise_grupos")
            df_grupos.to_csv(caminho)
        
        # Correlação entre grupos
        if "correlacao_grupos" in self.resultados:
            caminho = obter_caminho_resultado("correlacao_grupos")
            self.resultados["correlacao_grupos"].to_csv(caminho)


def main():
    """Função principal para teste do módulo."""
    from coleta_dados import ColetorDadosIPCA
    from processamento import ProcessadorDados
    
    # Coletar e processar dados
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    # Análise exploratória
    analisador = AnalisadorExploratorio()
    resultados = analisador.executar_analise_completa(dados_processados)


if __name__ == "__main__":
    main()
