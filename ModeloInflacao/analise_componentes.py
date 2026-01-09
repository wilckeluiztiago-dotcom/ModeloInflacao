"""
Módulo de Análise de Componentes - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Análise detalhada dos componentes da inflação
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

from scipy import stats

from configuracao import (
    PESOS_GRUPOS, DIRETORIO_RESULTADOS, obter_caminho_resultado
)


class AnalisadorComponentes:
    """
    Classe para análise detalhada dos componentes da inflação.
    
    Analisa quais grupos e subitens mais contribuíram para
    altas e quedas da inflação.
    """
    
    def __init__(self):
        self.resultados = {}
    
    def calcular_contribuicao_grupos(self, df_grupos: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula a contribuição de cada grupo para a inflação total.
        
        A contribuição é calculada como: variação × peso / 100
        
        Args:
            df_grupos: DataFrame com variações por grupo
        
        Returns:
            DataFrame com contribuições
        """
        print("\n📊 Calculando contribuições por grupo...")
        
        df_contrib = df_grupos[["data"]].copy()
        
        grupos_disponiveis = [col for col in df_grupos.columns if col in PESOS_GRUPOS]
        
        for grupo in grupos_disponiveis:
            peso = PESOS_GRUPOS[grupo]
            df_contrib[f"{grupo}_variacao"] = df_grupos[grupo]
            df_contrib[f"{grupo}_contribuicao"] = df_grupos[grupo] * peso / 100
        
        # Soma das contribuições (IPCA estimado)
        colunas_contrib = [col for col in df_contrib.columns if "_contribuicao" in col]
        df_contrib["ipca_estimado"] = df_contrib[colunas_contrib].sum(axis=1)
        
        print(f"  ✓ Contribuições calculadas para {len(grupos_disponiveis)} grupos")
        
        return df_contrib
    
    def ranking_contribuicao_mensal(self, df_contribuicoes: pd.DataFrame) -> pd.DataFrame:
        """
        Cria ranking mensal de contribuição por grupo.
        
        Args:
            df_contribuicoes: DataFrame com contribuições
        
        Returns:
            DataFrame com rankings
        """
        print("\n📊 Gerando ranking mensal de contribuições...")
        
        colunas_contrib = [col for col in df_contribuicoes.columns 
                          if "_contribuicao" in col and col != "ipca_estimado"]
        
        rankings = []
        
        for idx, row in df_contribuicoes.iterrows():
            contribuicoes = {col.replace("_contribuicao", ""): row[col] 
                            for col in colunas_contrib}
            
            # Ordenar por valor absoluto
            ordenado = sorted(contribuicoes.items(), 
                             key=lambda x: abs(x[1]), reverse=True)
            
            for rank, (grupo, valor) in enumerate(ordenado, 1):
                rankings.append({
                    "data": row["data"],
                    "grupo": grupo,
                    "contribuicao": valor,
                    "ranking": rank
                })
        
        df_ranking = pd.DataFrame(rankings)
        
        return df_ranking
    
    def identificar_maiores_impactos(self, df_contribuicoes: pd.DataFrame,
                                      top_n: int = 5) -> Dict:
        """
        Identifica os grupos com maiores impactos em alta e queda.
        
        Args:
            df_contribuicoes: DataFrame com contribuições
            top_n: Número de grupos para retornar
        
        Returns:
            Dicionário com análise de impactos
        """
        print("\n📊 Identificando maiores impactos...")
        
        colunas_contrib = [col for col in df_contribuicoes.columns 
                          if "_contribuicao" in col and col != "ipca_estimado"]
        
        # Contribuição total por grupo
        totais = {}
        for col in colunas_contrib:
            nome_grupo = col.replace("_contribuicao", "")
            totais[nome_grupo] = {
                "total": df_contribuicoes[col].sum(),
                "media": df_contribuicoes[col].mean(),
                "max": df_contribuicoes[col].max(),
                "min": df_contribuicoes[col].min(),
                "volatilidade": df_contribuicoes[col].std()
            }
        
        # Ordenar
        por_total = sorted(totais.items(), key=lambda x: x[1]["total"], reverse=True)
        por_volatilidade = sorted(totais.items(), key=lambda x: x[1]["volatilidade"], reverse=True)
        
        resultado = {
            "maiores_contribuintes_alta": por_total[:top_n],
            "maiores_contribuintes_queda": por_total[-top_n:],
            "mais_volateis": por_volatilidade[:top_n],
            "totais_por_grupo": totais
        }
        
        print(f"\n  🔺 Top {top_n} maiores contribuintes para ALTA:")
        for grupo, metricas in resultado["maiores_contribuintes_alta"]:
            print(f"    - {grupo}: {metricas['total']:.3f} p.p.")
        
        print(f"\n  🔻 Top {top_n} maiores contribuintes para QUEDA:")
        for grupo, metricas in resultado["maiores_contribuintes_queda"]:
            print(f"    - {grupo}: {metricas['total']:.3f} p.p.")
        
        return resultado
    
    def analise_subitens(self, df_subitens: pd.DataFrame) -> Dict:
        """
        Análise detalhada dos subitens mais afetados.
        
        Args:
            df_subitens: DataFrame com dados por subitem
        
        Returns:
            Dicionário com análise
        """
        print("\n📊 Analisando subitens...")
        
        if "subitem" not in df_subitens.columns:
            print("  ⚠ Coluna 'subitem' não encontrada")
            return {}
        
        # Calcular métricas por subitem
        metricas_subitens = df_subitens.groupby("subitem").agg({
            "variacao_mensal": ["mean", "std", "min", "max", "sum"],
            "peso": "first"
        }).reset_index()
        
        metricas_subitens.columns = [
            "subitem", "media", "volatilidade", "minimo", "maximo", "soma", "peso"
        ]
        
        # Inflação acumulada
        acumulado = df_subitens.groupby("subitem")["variacao_mensal"].apply(
            lambda x: (1 + x / 100).prod() * 100 - 100
        ).reset_index()
        acumulado.columns = ["subitem", "inflacao_acumulada"]
        
        metricas_subitens = metricas_subitens.merge(acumulado, on="subitem")
        
        # Contribuição para inflação
        metricas_subitens["contribuicao_media"] = (
            metricas_subitens["media"] * metricas_subitens["peso"] / 100
        )
        
        # Rankings
        top_alta = metricas_subitens.nlargest(10, "inflacao_acumulada")
        top_queda = metricas_subitens.nsmallest(10, "inflacao_acumulada")
        mais_volateis = metricas_subitens.nlargest(10, "volatilidade")
        maior_contribuicao = metricas_subitens.nlargest(10, "contribuicao_media")
        
        resultado = {
            "metricas_completas": metricas_subitens,
            "top_alta": top_alta,
            "top_queda": top_queda,
            "mais_volateis": mais_volateis,
            "maior_contribuicao": maior_contribuicao
        }
        
        print("\n  🔺 Top 5 subitens com MAIOR ALTA acumulada:")
        for _, row in top_alta.head().iterrows():
            print(f"    - {row['subitem']}: +{row['inflacao_acumulada']:.1f}%")
        
        print("\n  🔻 Top 5 subitens com MAIOR QUEDA acumulada:")
        for _, row in top_queda.head().iterrows():
            print(f"    - {row['subitem']}: {row['inflacao_acumulada']:.1f}%")
        
        return resultado
    
    def analise_temporal_grupos(self, df_grupos: pd.DataFrame) -> Dict:
        """
        Análise temporal da evolução dos grupos.
        
        Args:
            df_grupos: DataFrame com variações por grupo
        
        Returns:
            Dicionário com análise temporal
        """
        print("\n📊 Análise temporal por grupo...")
        
        grupos = [col for col in df_grupos.columns if col in PESOS_GRUPOS]
        
        analise = {}
        
        for grupo in grupos:
            serie = df_grupos[grupo].dropna()
            
            # Tendência (regressão linear)
            x = np.arange(len(serie))
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, serie)
            
            # Sazonalidade
            df_grupos["mes"] = df_grupos["data"].dt.month
            sazonal = df_grupos.groupby("mes")[grupo].mean()
            
            # Períodos de pico
            max_idx = serie.idxmax()
            min_idx = serie.idxmin()
            
            analise[grupo] = {
                "tendencia_mensal": slope,
                "tendencia_anual": slope * 12,
                "r_quadrado": r_value ** 2,
                "tendencia_significativa": p_value < 0.05,
                "pico_alta": {
                    "data": df_grupos.loc[max_idx, "data"] if pd.notna(max_idx) else None,
                    "valor": serie[max_idx] if pd.notna(max_idx) else None
                },
                "pico_queda": {
                    "data": df_grupos.loc[min_idx, "data"] if pd.notna(min_idx) else None,
                    "valor": serie[min_idx] if pd.notna(min_idx) else None
                },
                "mes_maior_inflacao": sazonal.idxmax(),
                "mes_menor_inflacao": sazonal.idxmin(),
                "sazonalidade": sazonal.to_dict()
            }
        
        print("\n  📊 Tendências identificadas:")
        for grupo, info in sorted(analise.items(), 
                                   key=lambda x: abs(x[1]["tendencia_anual"]), 
                                   reverse=True)[:5]:
            direcao = "↑" if info["tendencia_anual"] > 0 else "↓"
            sig = "*" if info["tendencia_significativa"] else ""
            print(f"    {direcao} {grupo}: {info['tendencia_anual']:.3f}% ao ano{sig}")
        
        return analise
    
    def correlacao_componentes(self, df_grupos: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula correlação entre componentes.
        
        Args:
            df_grupos: DataFrame com variações por grupo
        
        Returns:
            Matriz de correlação
        """
        print("\n📊 Calculando correlações entre grupos...")
        
        grupos = [col for col in df_grupos.columns if col in PESOS_GRUPOS]
        
        if len(grupos) < 2:
            return pd.DataFrame()
        
        corr = df_grupos[grupos].corr()
        
        # Identificar correlações fortes
        print("\n  📊 Correlações fortes (|r| > 0.5):")
        for i, g1 in enumerate(grupos):
            for j, g2 in enumerate(grupos):
                if i < j and abs(corr.loc[g1, g2]) > 0.5:
                    r = corr.loc[g1, g2]
                    sinal = "positiva" if r > 0 else "negativa"
                    print(f"    {g1[:20]} ↔ {g2[:20]}: {r:.2f} ({sinal})")
        
        return corr
    
    def impacto_por_periodo(self, df_grupos: pd.DataFrame) -> pd.DataFrame:
        """
        Analisa o impacto por período (ano, trimestre).
        
        Args:
            df_grupos: DataFrame com variações por grupo
        
        Returns:
            DataFrame com análise por período
        """
        print("\n📊 Analisando impacto por período...")
        
        df = df_grupos.copy()
        df["ano"] = df["data"].dt.year
        df["trimestre"] = df["data"].dt.quarter
        
        grupos = [col for col in df.columns if col in PESOS_GRUPOS]
        
        # Por ano
        impacto_anual = df.groupby("ano")[grupos].agg(["mean", "sum", "std"])
        
        # Maior impacto por ano
        resultados = []
        for ano in df["ano"].unique():
            dados_ano = df[df["ano"] == ano]
            
            for grupo in grupos:
                peso = PESOS_GRUPOS.get(grupo, 0)
                variacao_total = (1 + dados_ano[grupo] / 100).prod() * 100 - 100
                contribuicao = dados_ano[grupo].sum() * peso / 100
                
                resultados.append({
                    "ano": ano,
                    "grupo": grupo,
                    "inflacao_ano": variacao_total,
                    "contribuicao_pp": contribuicao,
                    "peso": peso
                })
        
        df_impacto = pd.DataFrame(resultados)
        
        # Pivot para visualização
        pivot = df_impacto.pivot(index="grupo", columns="ano", values="contribuicao_pp")
        
        print("\n  📊 Contribuição por grupo e ano (p.p.):")
        print(pivot.round(3).to_string())
        
        return df_impacto
    
    def identificar_periodos_criticos(self, df_grupos: pd.DataFrame,
                                       limiar_alta: float = None,
                                       limiar_queda: float = None) -> Dict:
        """
        Identifica períodos com inflação crítica por grupo.
        
        Args:
            df_grupos: DataFrame com variações
            limiar_alta: Limite para alta crítica
            limiar_queda: Limite para queda crítica
        
        Returns:
            Dicionário com períodos críticos
        """
        print("\n📊 Identificando períodos críticos...")
        
        grupos = [col for col in df_grupos.columns if col in PESOS_GRUPOS]
        
        periodos_criticos = {}
        
        for grupo in grupos:
            serie = df_grupos[grupo]
            
            if limiar_alta is None:
                limiar_alta = serie.mean() + 2 * serie.std()
            if limiar_queda is None:
                limiar_queda = serie.mean() - 2 * serie.std()
            
            alta_critica = df_grupos[serie > limiar_alta][["data", grupo]]
            queda_critica = df_grupos[serie < limiar_queda][["data", grupo]]
            
            periodos_criticos[grupo] = {
                "n_periodos_alta": len(alta_critica),
                "n_periodos_queda": len(queda_critica),
                "periodos_alta": alta_critica.to_dict("records"),
                "periodos_queda": queda_critica.to_dict("records"),
                "limiar_alta": limiar_alta,
                "limiar_queda": limiar_queda
            }
        
        # Resumo
        print("\n  📊 Períodos críticos por grupo:")
        for grupo, info in periodos_criticos.items():
            if info["n_periodos_alta"] > 0 or info["n_periodos_queda"] > 0:
                print(f"    {grupo}: {info['n_periodos_alta']} altas, {info['n_periodos_queda']} quedas")
        
        return periodos_criticos
    
    def gerar_relatorio_componentes(self, df_grupos: pd.DataFrame,
                                     df_subitens: pd.DataFrame = None) -> str:
        """
        Gera relatório completo de análise de componentes.
        
        Args:
            df_grupos: DataFrame com grupos
            df_subitens: DataFrame com subitens
        
        Returns:
            String com relatório
        """
        print("\n" + "="*60)
        print("  GERANDO RELATÓRIO DE COMPONENTES")
        print("="*60)
        
        # Calcular contribuições
        contribuicoes = self.calcular_contribuicao_grupos(df_grupos)
        
        # Identificar impactos
        impactos = self.identificar_maiores_impactos(contribuicoes)
        
        # Análise temporal
        temporal = self.analise_temporal_grupos(df_grupos)
        
        # Correlações
        correlacoes = self.correlacao_componentes(df_grupos)
        
        # Subitens
        if df_subitens is not None:
            subitens = self.analise_subitens(df_subitens)
        else:
            subitens = {}
        
        # Construir relatório
        linhas = []
        linhas.append("=" * 70)
        linhas.append("RELATÓRIO DE ANÁLISE DE COMPONENTES DA INFLAÇÃO")
        linhas.append("=" * 70)
        linhas.append("")
        linhas.append("-" * 70)
        linhas.append("1. CONTRIBUIÇÃO POR GRUPO")
        linhas.append("-" * 70)
        
        for grupo, metricas in impactos.get("totais_por_grupo", {}).items():
            linhas.append(f"\n{grupo}:")
            linhas.append(f"  - Contribuição total: {metricas['total']:.3f} p.p.")
            linhas.append(f"  - Contribuição média: {metricas['media']:.3f} p.p./mês")
            linhas.append(f"  - Volatilidade: {metricas['volatilidade']:.3f}")
        
        linhas.append("")
        linhas.append("-" * 70)
        linhas.append("2. GRUPOS MAIS IMPACTANTES")
        linhas.append("-" * 70)
        
        linhas.append("\nMaiores contribuintes para ALTA:")
        for grupo, metricas in impactos.get("maiores_contribuintes_alta", [])[:5]:
            linhas.append(f"  • {grupo}: +{metricas['total']:.3f} p.p.")
        
        linhas.append("\nMaiores contribuintes para QUEDA:")
        for grupo, metricas in impactos.get("maiores_contribuintes_queda", [])[:5]:
            linhas.append(f"  • {grupo}: {metricas['total']:.3f} p.p.")
        
        if subitens.get("top_alta") is not None:
            linhas.append("")
            linhas.append("-" * 70)
            linhas.append("3. SUBITENS MAIS AFETADOS")
            linhas.append("-" * 70)
            
            linhas.append("\nMaior ALTA acumulada:")
            for _, row in subitens["top_alta"].head(5).iterrows():
                linhas.append(f"  • {row['subitem']}: +{row['inflacao_acumulada']:.1f}%")
            
            linhas.append("\nMaior QUEDA acumulada:")
            for _, row in subitens["top_queda"].head(5).iterrows():
                linhas.append(f"  • {row['subitem']}: {row['inflacao_acumulada']:.1f}%")
        
        linhas.append("")
        linhas.append("=" * 70)
        
        relatorio = "\n".join(linhas)
        
        # Salvar
        caminho = obter_caminho_resultado("relatorio_componentes", "txt")
        with open(caminho, "w") as f:
            f.write(relatorio)
        
        print(f"\n  💾 Relatório salvo: {caminho}")
        
        self.resultados = {
            "contribuicoes": contribuicoes,
            "impactos": impactos,
            "temporal": temporal,
            "correlacoes": correlacoes,
            "subitens": subitens
        }
        
        return relatorio


def main():
    """Função principal para teste do módulo."""
    from coleta_dados import ColetorDadosIPCA
    from processamento import ProcessadorDados
    
    # Coletar e processar dados
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    # Análise de componentes
    analisador = AnalisadorComponentes()
    
    relatorio = analisador.gerar_relatorio_componentes(
        dados_processados["ipca_grupos"],
        dados_processados["ipca_subitens"]
    )
    
    print(relatorio)


if __name__ == "__main__":
    main()
