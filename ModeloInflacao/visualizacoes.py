"""
Módulo de Visualizações - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Geração de gráficos e visualizações para análise
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_DISPONIVEL = True
except ImportError:
    PLOTLY_DISPONIVEL = False

from configuracao import (
    CORES, GRADIENTES, GRAFICOS_CONFIG, GRAFICOS_TIPOS,
    META_INFLACAO, PESOS_GRUPOS, DIRETORIO_GRAFICOS,
    obter_caminho_grafico, AUTOR
)


class GeradorVisualizacoes:
    """
    Classe para geração de visualizações.
    
    Gera mais de 30 tipos de gráficos para análise da inflação.
    """
    
    def __init__(self):
        self.config = GRAFICOS_CONFIG
        self._configurar_estilo()
        self.graficos_gerados = []
    
    def _configurar_estilo(self):
        """Configura estilo padrão dos gráficos."""
        plt.style.use("seaborn-v0_8-whitegrid")
        plt.rcParams.update({
            "figure.figsize": (self.config["largura"], self.config["altura"]),
            "figure.dpi": self.config["dpi"],
            "font.size": self.config["fonte_tamanho"],
            "axes.titlesize": self.config["fonte_titulo"],
            "axes.labelsize": self.config["fonte_eixos"],
            "legend.fontsize": self.config["fonte_legenda"],
            "axes.grid": True,
            "grid.alpha": self.config["grid_alpha"]
        })
    
    def _salvar_grafico(self, nome: str, fig=None):
        """Salva o gráfico atual."""
        caminho = obter_caminho_grafico(nome)
        if fig:
            fig.savefig(caminho, bbox_inches="tight", facecolor="white")
        else:
            plt.savefig(caminho, bbox_inches="tight", facecolor="white")
        plt.close()
        self.graficos_gerados.append(str(caminho))
        print(f"  ✓ Gráfico salvo: {nome}")
    
    def _adicionar_marca_dagua(self, ax):
        """Adiciona marca d'água com autor."""
        ax.text(0.99, 0.01, f"© {AUTOR}",
                transform=ax.transAxes,
                fontsize=8, color="gray", alpha=0.5,
                ha="right", va="bottom")
    
    # =========================================================================
    # GRÁFICOS DE SÉRIES TEMPORAIS
    # =========================================================================
    
    def grafico_ipca_geral(self, df: pd.DataFrame,
                           coluna_valor: str = "variacao_mensal"):
        """Gráfico 1: Evolução do IPCA geral."""
        print("\n📊 Gráfico: Evolução do IPCA Geral...")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(df["data"], df[coluna_valor],
                color=CORES["primaria"], linewidth=2, label="IPCA Mensal")
        
        # Linha de referência em 0
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        
        # Destacar deflação
        ax.fill_between(df["data"], df[coluna_valor], 0,
                        where=(df[coluna_valor] < 0),
                        color=CORES["queda"], alpha=0.3, label="Deflação")
        
        ax.set_title("Evolução do IPCA - Variação Mensal (2020-2025)", fontsize=16, fontweight="bold")
        ax.set_xlabel("Data")
        ax.set_ylabel("Variação (%)")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        plt.xticks(rotation=45)
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("01_ipca_geral_evolucao")
    
    def grafico_ipca_grupos(self, df: pd.DataFrame):
        """Gráfico 2: IPCA por grupos sobrepostos."""
        print("\n📊 Gráfico: IPCA por Grupos...")
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        cores_grupos = {
            "Alimentação e bebidas": CORES["alimentacao"],
            "Habitação": CORES["habitacao"],
            "Transportes": CORES["transportes"],
            "Saúde e cuidados pessoais": CORES["saude"],
            "Educação": CORES["educacao"],
            "Comunicação": CORES["comunicacao"]
        }
        
        for coluna in df.columns:
            if coluna in cores_grupos:
                ax.plot(df["data"], df[coluna],
                        color=cores_grupos[coluna],
                        linewidth=1.5, alpha=0.8, label=coluna)
        
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("IPCA por Grupos - Variação Mensal", fontsize=16, fontweight="bold")
        ax.set_xlabel("Data")
        ax.set_ylabel("Variação (%)")
        ax.legend(loc="upper left", ncol=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
        plt.xticks(rotation=45)
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("02_ipca_grupos_sobrepostos")
    
    def grafico_ipca_acumulado_12m(self, df: pd.DataFrame):
        """Gráfico 3: IPCA acumulado 12 meses vs Meta."""
        print("\n📊 Gráfico: IPCA Acumulado 12 Meses vs Meta...")
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Calcular IPCA 12m se não existir
        if "variacao_acumulada_12_meses" in df.columns:
            ipca_12m = df["variacao_acumulada_12_meses"]
        else:
            ipca_12m = df["variacao_mensal"].rolling(12).apply(
                lambda x: (1 + x/100).prod() * 100 - 100, raw=True
            )
        
        ax.plot(df["data"], ipca_12m,
                color=CORES["primaria"], linewidth=2.5, label="IPCA 12 meses")
        
        # Meta de inflação por ano
        for ano, meta in META_INFLACAO.items():
            inicio = pd.Timestamp(f"{ano}-01-01")
            fim = pd.Timestamp(f"{ano}-12-31")
            
            ax.axhspan(meta["banda_inferior"], meta["banda_superior"],
                       xmin=0, xmax=1, alpha=0.1, color="green")
            ax.hlines(meta["meta"], inicio, fim,
                      colors=CORES["destaque"], linestyles="--", linewidth=1.5)
        
        ax.set_title("IPCA Acumulado 12 Meses vs Meta de Inflação", fontsize=16, fontweight="bold")
        ax.set_xlabel("Data")
        ax.set_ylabel("Inflação (%)")
        ax.legend(["IPCA 12m", "Meta BCB", "Banda de tolerância"])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
        plt.xticks(rotation=45)
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("03_ipca_acumulado_12m_meta")
    
    def grafico_variacao_mensal_barras(self, df: pd.DataFrame):
        """Gráfico 4: Variação mensal em barras coloridas."""
        print("\n📊 Gráfico: Variação Mensal (Barras)...")
        
        fig, ax = plt.subplots(figsize=(16, 6))
        
        cores = [CORES["alta"] if v > 0 else CORES["queda"] 
                 for v in df["variacao_mensal"]]
        
        ax.bar(df["data"], df["variacao_mensal"], color=cores, width=20)
        ax.axhline(y=0, color="black", linewidth=0.5)
        
        ax.set_title("Variação Mensal do IPCA", fontsize=16, fontweight="bold")
        ax.set_xlabel("Data")
        ax.set_ylabel("Variação (%)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        plt.xticks(rotation=45)
        
        # Legenda
        legend_elements = [Patch(facecolor=CORES["alta"], label="Inflação"),
                          Patch(facecolor=CORES["queda"], label="Deflação")]
        ax.legend(handles=legend_elements)
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("04_variacao_mensal_barras")
    
    # =========================================================================
    # GRÁFICOS DE DECOMPOSIÇÃO
    # =========================================================================
    
    def grafico_decomposicao(self, decomposicao: Dict):
        """Gráfico 5: Decomposição da série temporal."""
        print("\n📊 Gráfico: Decomposição Temporal...")
        
        if decomposicao is None:
            print("  ⚠ Dados de decomposição não disponíveis")
            return
        
        fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
        
        componentes = [
            ("observado", "Série Original", CORES["primaria"]),
            ("tendencia", "Tendência", CORES["destaque"]),
            ("sazonalidade", "Sazonalidade", CORES["terciaria"]),
            ("residuo", "Resíduo", CORES["neutro"])
        ]
        
        for ax, (chave, titulo, cor) in zip(axes, componentes):
            if chave in decomposicao and decomposicao[chave] is not None:
                dados = decomposicao[chave]
                ax.plot(dados.index if hasattr(dados, 'index') else range(len(dados)),
                        dados, color=cor, linewidth=1.5)
            ax.set_ylabel(titulo)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
        
        axes[0].set_title("Decomposição da Série Temporal do IPCA", fontsize=16, fontweight="bold")
        axes[3].set_xlabel("Data")
        
        plt.tight_layout()
        self._adicionar_marca_dagua(axes[0])
        self._salvar_grafico("05_decomposicao_temporal")
    
    def grafico_sazonalidade_mensal(self, df: pd.DataFrame):
        """Gráfico 6: Padrão sazonal por mês."""
        print("\n📊 Gráfico: Sazonalidade Mensal...")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        df_temp = df.copy()
        df_temp["mes"] = df["data"].dt.month
        
        media_mensal = df_temp.groupby("mes")["variacao_mensal"].agg(["mean", "std"])
        
        meses = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
                 "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
        
        cores = [CORES["alta"] if m > 0 else CORES["queda"] 
                 for m in media_mensal["mean"]]
        
        bars = ax.bar(range(1, 13), media_mensal["mean"], color=cores,
                      yerr=media_mensal["std"], capsize=5, alpha=0.8)
        
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(meses)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.axhline(y=media_mensal["mean"].mean(), color=CORES["destaque"],
                   linestyle="--", label="Média geral")
        
        ax.set_title("Padrão Sazonal do IPCA - Média por Mês", fontsize=16, fontweight="bold")
        ax.set_xlabel("Mês")
        ax.set_ylabel("Variação Média (%)")
        ax.legend()
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("06_sazonalidade_mensal")
    
    # =========================================================================
    # GRÁFICOS DE ANÁLISE
    # =========================================================================
    
    def grafico_acf_pacf(self, acf_pacf: Dict):
        """Gráfico 7-8: ACF e PACF."""
        print("\n📊 Gráficos: ACF e PACF...")
        
        if acf_pacf is None:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # ACF
        lags = acf_pacf.get("lags", range(len(acf_pacf.get("acf", []))))
        acf_vals = acf_pacf.get("acf", [])
        ic = acf_pacf.get("intervalo_confianca", 0.2)
        
        axes[0].bar(lags, acf_vals, color=CORES["primaria"], alpha=0.7)
        axes[0].axhline(y=ic, color="red", linestyle="--", alpha=0.5)
        axes[0].axhline(y=-ic, color="red", linestyle="--", alpha=0.5)
        axes[0].axhline(y=0, color="black", linewidth=0.5)
        axes[0].set_title("Função de Autocorrelação (ACF)", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Lag")
        axes[0].set_ylabel("Autocorrelação")
        
        # PACF
        pacf_vals = acf_pacf.get("pacf", [])
        if pacf_vals is not None and len(pacf_vals) > 0:
            axes[1].bar(lags[:len(pacf_vals)], pacf_vals, color=CORES["secundaria"], alpha=0.7)
            axes[1].axhline(y=ic, color="red", linestyle="--", alpha=0.5)
            axes[1].axhline(y=-ic, color="red", linestyle="--", alpha=0.5)
            axes[1].axhline(y=0, color="black", linewidth=0.5)
        axes[1].set_title("Função de Autocorrelação Parcial (PACF)", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Lag")
        axes[1].set_ylabel("Autocorrelação Parcial")
        
        plt.tight_layout()
        self._adicionar_marca_dagua(axes[0])
        self._salvar_grafico("07_acf_pacf")
    
    def grafico_correlacao_grupos(self, df_corr: pd.DataFrame):
        """Gráfico 9: Matriz de correlação entre grupos."""
        print("\n📊 Gráfico: Correlação entre Grupos...")
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        mask = np.triu(np.ones_like(df_corr, dtype=bool))
        
        sns.heatmap(df_corr, mask=mask, annot=True, fmt=".2f",
                    cmap="RdYlBu_r", center=0, square=True,
                    linewidths=0.5, ax=ax,
                    cbar_kws={"shrink": 0.8, "label": "Correlação"})
        
        ax.set_title("Correlação entre Grupos do IPCA", fontsize=16, fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("08_correlacao_grupos")
    
    def grafico_heatmap_mensal(self, df: pd.DataFrame):
        """Gráfico 10: Heatmap de inflação por mês/ano."""
        print("\n📊 Gráfico: Heatmap Mensal...")
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        df_temp = df.copy()
        df_temp["ano"] = df["data"].dt.year
        df_temp["mes"] = df["data"].dt.month
        
        pivot = df_temp.pivot_table(
            values="variacao_mensal",
            index="mes",
            columns="ano",
            aggfunc="mean"
        )
        
        meses = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
                 "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
        pivot.index = meses
        
        sns.heatmap(pivot, annot=True, fmt=".2f",
                    cmap="RdYlGn_r", center=0,
                    linewidths=0.5, ax=ax,
                    cbar_kws={"label": "Variação (%)"})
        
        ax.set_title("Inflação Mensal por Ano", fontsize=16, fontweight="bold")
        ax.set_xlabel("Ano")
        ax.set_ylabel("Mês")
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("09_heatmap_mensal_ano")
    
    # =========================================================================
    # GRÁFICOS DE MODELOS
    # =========================================================================
    
    def grafico_previsao_modelo(self, df_real: pd.DataFrame,
                                 previsoes: Dict,
                                 nome_modelo: str):
        """Gráficos 11-16: Previsão vs Real para cada modelo."""
        print(f"\n📊 Gráfico: Previsão {nome_modelo}...")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Dados reais
        ax.plot(df_real["data"], df_real["variacao_mensal"],
                color=CORES["real"], linewidth=2, label="Real", alpha=0.8)
        
        # Previsões
        if "valores" in previsoes:
            n_prev = len(previsoes["valores"])
            ultima_data = df_real["data"].iloc[-1]
            datas_prev = pd.date_range(start=ultima_data + pd.DateOffset(months=1),
                                       periods=n_prev, freq="MS")
            
            ax.plot(datas_prev, previsoes["valores"],
                    color=CORES[nome_modelo.lower()] if nome_modelo.lower() in CORES else CORES["primaria"],
                    linewidth=2, label=f"Previsão {nome_modelo}", linestyle="--")
            
            # Intervalo de confiança
            if "limite_inferior" in previsoes and "limite_superior" in previsoes:
                ax.fill_between(datas_prev,
                               previsoes["limite_inferior"],
                               previsoes["limite_superior"],
                               alpha=0.2, label="IC 95%")
        
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
        ax.set_title(f"Previsão {nome_modelo} do IPCA", fontsize=16, fontweight="bold")
        ax.set_xlabel("Data")
        ax.set_ylabel("Variação (%)")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
        plt.xticks(rotation=45)
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico(f"10_previsao_{nome_modelo.lower()}")
    
    def grafico_comparacao_modelos(self, df_real: pd.DataFrame,
                                    previsoes_modelos: Dict[str, Dict]):
        """Gráfico 17: Comparação de todos os modelos."""
        print("\n📊 Gráfico: Comparação de Modelos...")
        
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Dados reais
        ax.plot(df_real["data"], df_real["variacao_mensal"],
                color="black", linewidth=2.5, label="Real", alpha=0.9)
        
        # Previsões de cada modelo
        cores_modelos = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        
        for i, (nome, previsoes) in enumerate(previsoes_modelos.items()):
            if "valores" in previsoes:
                n_prev = len(previsoes["valores"])
                ultima_data = df_real["data"].iloc[-1]
                datas_prev = pd.date_range(start=ultima_data + pd.DateOffset(months=1),
                                           periods=n_prev, freq="MS")
                
                cor = cores_modelos[i % len(cores_modelos)]
                ax.plot(datas_prev, previsoes["valores"],
                        color=cor, linewidth=1.5, label=nome, linestyle="--", alpha=0.8)
        
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
        ax.set_title("Comparação de Previsões - Todos os Modelos", fontsize=16, fontweight="bold")
        ax.set_xlabel("Data")
        ax.set_ylabel("Variação (%)")
        ax.legend(loc="upper left", ncol=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
        plt.xticks(rotation=45)
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("11_comparacao_todos_modelos")
    
    def grafico_volatilidade_garch(self, volatilidade: pd.Series,
                                    datas: pd.Series = None):
        """Gráfico 18: Volatilidade condicional GARCH."""
        print("\n📊 Gráfico: Volatilidade GARCH...")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        x = datas if datas is not None else range(len(volatilidade))
        
        ax.fill_between(x, 0, volatilidade * 100, alpha=0.3, color=CORES["destaque"])
        ax.plot(x, volatilidade * 100, color=CORES["destaque"], linewidth=1.5)
        
        # Linha de média
        media = volatilidade.mean() * 100
        ax.axhline(y=media, color="red", linestyle="--", label=f"Média: {media:.2f}%")
        
        ax.set_title("Volatilidade Condicional do IPCA (GARCH)", fontsize=16, fontweight="bold")
        ax.set_xlabel("Data")
        ax.set_ylabel("Volatilidade (%)")
        ax.legend()
        
        if datas is not None:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
            plt.xticks(rotation=45)
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("12_volatilidade_garch")
    
    def grafico_irf_var(self, irf: Dict, variaveis: List[str]):
        """Gráfico 19: Funções de Resposta ao Impulso."""
        print("\n📊 Gráfico: Resposta ao Impulso (IRF)...")
        
        if irf is None:
            return
        
        n_vars = min(len(variaveis), 4)
        fig, axes = plt.subplots(n_vars, n_vars, figsize=(14, 12))
        
        if n_vars == 1:
            axes = np.array([[axes]])
        
        irf_data = irf.get("irf_ortogonalizada", irf.get("irf"))
        
        if irf_data is None:
            return
        
        periodos = range(len(irf_data))
        
        for i in range(n_vars):
            for j in range(n_vars):
                ax = axes[i, j] if n_vars > 1 else axes[0, 0]
                ax.plot(periodos, irf_data[:, i, j], color=CORES["primaria"])
                ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
                ax.set_title(f"{variaveis[j][:15]} → {variaveis[i][:15]}", fontsize=9)
        
        fig.suptitle("Funções de Resposta ao Impulso (IRF)", fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        self._salvar_grafico("13_irf_var")
    
    # =========================================================================
    # GRÁFICOS DE MÉTRICAS
    # =========================================================================
    
    def grafico_metricas_modelos(self, df_metricas: pd.DataFrame):
        """Gráfico 20: Métricas de erro por modelo."""
        print("\n📊 Gráfico: Métricas por Modelo...")
        
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        metricas = ["mae", "rmse", "mape"]
        titulos = ["MAE", "RMSE", "MAPE (%)"]
        
        for ax, metrica, titulo in zip(axes, metricas, titulos):
            valores = df_metricas[metrica].values
            modelos = df_metricas["modelo"].values
            
            cores = plt.cm.viridis(np.linspace(0.2, 0.8, len(modelos)))
            
            bars = ax.barh(modelos, valores, color=cores)
            ax.set_xlabel(titulo)
            ax.set_title(titulo, fontsize=14, fontweight="bold")
            
            # Destacar melhor modelo
            melhor_idx = np.argmin(valores)
            bars[melhor_idx].set_color(CORES["destaque"])
        
        plt.suptitle("Comparação de Métricas de Erro", fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        self._adicionar_marca_dagua(axes[0])
        self._salvar_grafico("14_metricas_modelos")
    
    def grafico_distribuicao_residuos(self, residuos: np.ndarray,
                                       nome_modelo: str = "Modelo"):
        """Gráfico 21: Distribuição dos resíduos."""
        print("\n📊 Gráfico: Distribuição dos Resíduos...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histograma
        axes[0].hist(residuos, bins=30, density=True, alpha=0.7,
                     color=CORES["primaria"], edgecolor="white")
        
        # Curva normal
        x = np.linspace(residuos.min(), residuos.max(), 100)
        from scipy.stats import norm
        axes[0].plot(x, norm.pdf(x, residuos.mean(), residuos.std()),
                    color=CORES["destaque"], linewidth=2, label="Normal")
        
        axes[0].set_title("Distribuição dos Resíduos", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Resíduo")
        axes[0].set_ylabel("Densidade")
        axes[0].legend()
        
        # QQ-Plot
        from scipy.stats import probplot
        probplot(residuos, dist="norm", plot=axes[1])
        axes[1].set_title("QQ-Plot dos Resíduos", fontsize=14, fontweight="bold")
        axes[1].get_lines()[1].set_color(CORES["destaque"])
        
        plt.suptitle(f"Diagnóstico de Resíduos - {nome_modelo}", fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        self._adicionar_marca_dagua(axes[0])
        self._salvar_grafico("15_distribuicao_residuos")
    
    # =========================================================================
    # GRÁFICOS DE COMPONENTES
    # =========================================================================
    
    def grafico_contribuicao_grupos(self, df_grupos: pd.DataFrame,
                                     subitens: pd.DataFrame = None):
        """Gráfico 22: Contribuição de cada grupo para inflação."""
        print("\n📊 Gráfico: Contribuição por Grupo...")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calcular contribuição média
        contribuicoes = {}
        for grupo in PESOS_GRUPOS:
            if grupo in df_grupos.columns:
                media = df_grupos[grupo].mean()
                peso = PESOS_GRUPOS[grupo]
                contribuicoes[grupo] = media * peso / 100
        
        grupos = list(contribuicoes.keys())
        valores = list(contribuicoes.values())
        
        cores = [CORES["alta"] if v > 0 else CORES["queda"] for v in valores]
        
        ax.barh(grupos, valores, color=cores, alpha=0.8)
        ax.axvline(x=0, color="black", linewidth=0.5)
        
        ax.set_title("Contribuição Média de Cada Grupo para o IPCA",
                    fontsize=16, fontweight="bold")
        ax.set_xlabel("Contribuição (p.p.)")
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("16_contribuicao_grupos")
    
    def grafico_top_subitens(self, df_subitens: pd.DataFrame, top_n: int = 10):
        """Gráficos 23-24: Top subitens com maior alta/queda."""
        print("\n📊 Gráficos: Top Subitens Alta/Queda...")
        
        # Calcular inflação acumulada por subitem
        if "subitem" not in df_subitens.columns:
            return
        
        acumulado = df_subitens.groupby("subitem")["variacao_mensal"].apply(
            lambda x: (1 + x / 100).prod() * 100 - 100
        ).sort_values()
        
        # Top alta
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        top_alta = acumulado.tail(top_n)
        axes[0].barh(top_alta.index, top_alta.values, color=CORES["alta"], alpha=0.8)
        axes[0].set_title(f"Top {top_n} Subitens - Maior Alta", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Variação Acumulada (%)")
        
        # Top queda
        top_queda = acumulado.head(top_n)
        axes[1].barh(top_queda.index, top_queda.values, color=CORES["queda"], alpha=0.8)
        axes[1].set_title(f"Top {top_n} Subitens - Maior Queda", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Variação Acumulada (%)")
        
        plt.suptitle("Subitens Mais Afetados pela Inflação (2020-2025)",
                    fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        self._adicionar_marca_dagua(axes[0])
        self._salvar_grafico("17_top_subitens_alta_queda")
    
    def grafico_evolucao_grupos_small_multiples(self, df_grupos: pd.DataFrame):
        """Gráfico 25: Small multiples para cada grupo."""
        print("\n📊 Gráfico: Evolução por Grupo (Small Multiples)...")
        
        grupos = [col for col in df_grupos.columns if col in PESOS_GRUPOS]
        
        if len(grupos) == 0:
            return
        
        n_cols = 3
        n_rows = (len(grupos) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows), sharex=True)
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
        
        for i, grupo in enumerate(grupos):
            ax = axes[i]
            ax.fill_between(df_grupos["data"], 0, df_grupos[grupo],
                           where=(df_grupos[grupo] >= 0),
                           color=CORES["alta"], alpha=0.5)
            ax.fill_between(df_grupos["data"], 0, df_grupos[grupo],
                           where=(df_grupos[grupo] < 0),
                           color=CORES["queda"], alpha=0.5)
            ax.plot(df_grupos["data"], df_grupos[grupo], color="black", linewidth=0.5)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
            ax.set_title(grupo, fontsize=10, fontweight="bold")
            ax.set_ylabel("Var (%)")
        
        # Esconder eixos vazios
        for i in range(len(grupos), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle("Evolução da Inflação por Grupo", fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        self._salvar_grafico("18_evolucao_grupos_small_multiples")
    
    def grafico_treemap_contribuicao(self, df_subitens: pd.DataFrame):
        """Gráfico 26: Treemap de contribuição dos componentes."""
        print("\n📊 Gráfico: Treemap de Contribuição...")
        
        if not PLOTLY_DISPONIVEL or "subitem" not in df_subitens.columns:
            print("  ⚠ Plotly necessário ou dados não disponíveis")
            return
        
        # Calcular contribuição
        contrib = df_subitens.groupby(["grupo", "subitem"]).agg({
            "variacao_mensal": "mean",
            "peso": "first"
        }).reset_index()
        
        contrib["contribuicao"] = contrib["variacao_mensal"] * contrib["peso"] / 100
        contrib["contribuicao_abs"] = contrib["contribuicao"].abs()
        
        fig = px.treemap(
            contrib,
            path=["grupo", "subitem"],
            values="contribuicao_abs",
            color="contribuicao",
            color_continuous_scale=["green", "white", "red"],
            color_continuous_midpoint=0,
            title="Treemap: Contribuição dos Componentes para Inflação"
        )
        
        fig.write_image(obter_caminho_grafico("19_treemap_contribuicao"))
        self.graficos_gerados.append("19_treemap_contribuicao")
        print("  ✓ Gráfico salvo: 19_treemap_contribuicao")
    
    def grafico_waterfall_impacto(self, df_grupos: pd.DataFrame,
                                   mes_referencia: str = None):
        """Gráfico 27: Waterfall do impacto dos grupos."""
        print("\n📊 Gráfico: Waterfall de Impacto...")
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Usar último mês se não especificado
        if mes_referencia is None:
            idx = -1
        else:
            idx = df_grupos[df_grupos["data"] == mes_referencia].index[0]
        
        grupos = [col for col in df_grupos.columns if col in PESOS_GRUPOS]
        
        impactos = []
        for grupo in grupos:
            variacao = df_grupos[grupo].iloc[idx]
            peso = PESOS_GRUPOS.get(grupo, 0)
            impacto = variacao * peso / 100
            impactos.append((grupo, impacto))
        
        impactos.sort(key=lambda x: x[1], reverse=True)
        
        nomes = [x[0] for x in impactos]
        valores = [x[1] for x in impactos]
        
        # Posições
        y_pos = np.arange(len(nomes))
        
        cores = [CORES["alta"] if v > 0 else CORES["queda"] for v in valores]
        
        bars = ax.barh(y_pos, valores, color=cores, alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(nomes)
        ax.axvline(x=0, color="black", linewidth=0.5)
        
        # Adicionar valores
        for bar, valor in zip(bars, valores):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                   f"{valor:.3f}", va="center", fontsize=9)
        
        ax.set_title("Impacto de Cada Grupo no IPCA (Waterfall)",
                    fontsize=16, fontweight="bold")
        ax.set_xlabel("Contribuição (p.p.)")
        
        self._adicionar_marca_dagua(ax)
        self._salvar_grafico("20_waterfall_impacto")
    
    # =========================================================================
    # MÉTODO PRINCIPAL
    # =========================================================================
    
    def gerar_todos_graficos(self, dados: Dict) -> List[str]:
        """
        Gera todos os gráficos definidos.
        
        Args:
            dados: Dicionário com todos os dados necessários
        
        Returns:
            Lista de caminhos dos gráficos gerados
        """
        print("\n" + "="*60)
        print("  GERANDO VISUALIZAÇÕES")
        print("="*60)
        
        # Gráficos de séries temporais
        if "ipca_geral" in dados:
            self.grafico_ipca_geral(dados["ipca_geral"])
            self.grafico_variacao_mensal_barras(dados["ipca_geral"])
            self.grafico_ipca_acumulado_12m(dados["ipca_geral"])
            self.grafico_heatmap_mensal(dados["ipca_geral"])
            self.grafico_sazonalidade_mensal(dados["ipca_geral"])
        
        # Gráficos de grupos
        if "ipca_grupos" in dados:
            self.grafico_ipca_grupos(dados["ipca_grupos"])
            self.grafico_contribuicao_grupos(dados["ipca_grupos"])
            self.grafico_evolucao_grupos_small_multiples(dados["ipca_grupos"])
            self.grafico_waterfall_impacto(dados["ipca_grupos"])
            
            # Correlação
            colunas_grupos = [col for col in dados["ipca_grupos"].columns 
                             if col in PESOS_GRUPOS]
            if len(colunas_grupos) > 1:
                corr = dados["ipca_grupos"][colunas_grupos].corr()
                self.grafico_correlacao_grupos(corr)
        
        # Gráficos de subitens
        if "ipca_subitens" in dados:
            self.grafico_top_subitens(dados["ipca_subitens"])
        
        # Gráficos de decomposição
        if "decomposicao" in dados:
            self.grafico_decomposicao(dados["decomposicao"])
        
        # Gráficos de ACF/PACF
        if "acf_pacf" in dados:
            self.grafico_acf_pacf(dados["acf_pacf"])
        
        # Gráficos de modelos
        if "previsoes" in dados:
            for nome, prev in dados["previsoes"].items():
                self.grafico_previsao_modelo(dados["ipca_geral"], prev, nome)
            self.grafico_comparacao_modelos(dados["ipca_geral"], dados["previsoes"])
        
        # Gráficos de métricas
        if "metricas" in dados:
            self.grafico_metricas_modelos(dados["metricas"])
        
        # Gráficos de volatilidade
        if "volatilidade" in dados:
            self.grafico_volatilidade_garch(dados["volatilidade"])
        
        print("\n" + "="*60)
        print(f"  {len(self.graficos_gerados)} GRÁFICOS GERADOS")
        print("="*60)
        
        return self.graficos_gerados


def main():
    """Função principal para teste do módulo."""
    from coleta_dados import ColetorDadosIPCA
    from processamento import ProcessadorDados
    
    # Coletar e processar dados
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    # Gerar visualizações
    visualizador = GeradorVisualizacoes()
    graficos = visualizador.gerar_todos_graficos(dados_processados)
    
    print(f"\n📊 Total de gráficos: {len(graficos)}")


if __name__ == "__main__":
    main()
