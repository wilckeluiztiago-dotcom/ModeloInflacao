"""
Módulo de Processamento de Dados - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Limpeza, tratamento e transformação dos dados do IPCA
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from scipy import stats

from configuracao import (
    DATA_INICIO, DATA_FIM, DIRETORIO_DADOS, 
    PESOS_GRUPOS, obter_caminho_dados
)


class ProcessadorDados:
    """
    Classe para processamento e transformação dos dados do IPCA.
    
    Atributos:
        dados_brutos (Dict[str, pd.DataFrame]): Dados coletados
        dados_processados (Dict[str, pd.DataFrame]): Dados após processamento
    """
    
    def __init__(self):
        self.dados_brutos = {}
        self.dados_processados = {}
    
    def carregar_dados(self, dados: Dict[str, pd.DataFrame] = None) -> None:
        """
        Carrega os dados brutos para processamento.
        
        Args:
            dados: Dicionário com DataFrames ou None para carregar de arquivos
        """
        if dados is not None:
            self.dados_brutos = dados
        else:
            # Carregar de arquivos CSV
            print("\n📂 Carregando dados de arquivos...")
            
            try:
                self.dados_brutos["ipca_geral"] = pd.read_csv(
                    obter_caminho_dados("ipca_geral"),
                    parse_dates=["data"]
                )
                self.dados_brutos["ipca_grupos"] = pd.read_csv(
                    obter_caminho_dados("ipca_grupos"),
                    parse_dates=["data"]
                )
                self.dados_brutos["ipca_subitens"] = pd.read_csv(
                    obter_caminho_dados("ipca_subitens"),
                    parse_dates=["data"]
                )
                print("  ✓ Dados carregados com sucesso")
            except FileNotFoundError as e:
                print(f"  ⚠ Erro ao carregar dados: {e}")
                raise
    
    def tratar_valores_ausentes(self, df: pd.DataFrame, 
                                 metodo: str = "interpolacao") -> pd.DataFrame:
        """
        Trata valores ausentes no DataFrame.
        
        Args:
            df: DataFrame com possíveis valores ausentes
            metodo: 'interpolacao', 'media', 'mediana', 'forward_fill'
        
        Returns:
            DataFrame com valores tratados
        """
        df_tratado = df.copy()
        
        colunas_numericas = df_tratado.select_dtypes(include=[np.number]).columns
        
        for coluna in colunas_numericas:
            valores_ausentes = df_tratado[coluna].isna().sum()
            
            if valores_ausentes > 0:
                print(f"  ⚠ {valores_ausentes} valores ausentes em '{coluna}'")
                
                if metodo == "interpolacao":
                    df_tratado[coluna] = df_tratado[coluna].interpolate(method="linear")
                elif metodo == "media":
                    df_tratado[coluna] = df_tratado[coluna].fillna(df_tratado[coluna].mean())
                elif metodo == "mediana":
                    df_tratado[coluna] = df_tratado[coluna].fillna(df_tratado[coluna].median())
                elif metodo == "forward_fill":
                    df_tratado[coluna] = df_tratado[coluna].ffill().bfill()
        
        return df_tratado
    
    def detectar_outliers(self, serie: pd.Series, 
                          metodo: str = "zscore", 
                          limiar: float = 3.0) -> pd.Series:
        """
        Detecta outliers em uma série temporal.
        
        Args:
            serie: Série de dados
            metodo: 'zscore' ou 'iqr'
            limiar: Valor limite para detecção
        
        Returns:
            Série booleana indicando outliers
        """
        if metodo == "zscore":
            z_scores = np.abs(stats.zscore(serie.dropna()))
            outliers = pd.Series(False, index=serie.index)
            outliers.iloc[serie.notna()] = z_scores > limiar
            
        elif metodo == "iqr":
            Q1 = serie.quantile(0.25)
            Q3 = serie.quantile(0.75)
            IQR = Q3 - Q1
            limite_inferior = Q1 - limiar * IQR
            limite_superior = Q3 + limiar * IQR
            outliers = (serie < limite_inferior) | (serie > limite_superior)
        
        return outliers
    
    def tratar_outliers(self, df: pd.DataFrame, 
                        colunas: List[str] = None,
                        metodo_tratamento: str = "winsorizar") -> pd.DataFrame:
        """
        Trata outliers nas colunas especificadas.
        
        Args:
            df: DataFrame com dados
            colunas: Lista de colunas para tratar (None = todas numéricas)
            metodo_tratamento: 'winsorizar', 'remover', 'substituir_media'
        
        Returns:
            DataFrame com outliers tratados
        """
        df_tratado = df.copy()
        
        if colunas is None:
            colunas = df_tratado.select_dtypes(include=[np.number]).columns.tolist()
        
        for coluna in colunas:
            if coluna not in df_tratado.columns:
                continue
                
            outliers = self.detectar_outliers(df_tratado[coluna], metodo="iqr", limiar=1.5)
            n_outliers = outliers.sum()
            
            if n_outliers > 0:
                print(f"  🔍 {n_outliers} outliers detectados em '{coluna}'")
                
                if metodo_tratamento == "winsorizar":
                    # Limitar valores aos percentis 5 e 95
                    limite_inferior = df_tratado[coluna].quantile(0.05)
                    limite_superior = df_tratado[coluna].quantile(0.95)
                    df_tratado[coluna] = df_tratado[coluna].clip(limite_inferior, limite_superior)
                    
                elif metodo_tratamento == "substituir_media":
                    media = df_tratado.loc[~outliers, coluna].mean()
                    df_tratado.loc[outliers, coluna] = media
        
        return df_tratado
    
    def normalizar_dados(self, df: pd.DataFrame, 
                         colunas: List[str] = None,
                         metodo: str = "minmax") -> Tuple[pd.DataFrame, Dict]:
        """
        Normaliza os dados para uso em modelos.
        
        Args:
            df: DataFrame com dados
            colunas: Colunas para normalizar
            metodo: 'minmax' (0-1), 'zscore' (média 0, std 1)
        
        Returns:
            Tupla (DataFrame normalizado, parâmetros de normalização)
        """
        df_norm = df.copy()
        parametros = {}
        
        if colunas is None:
            colunas = df_norm.select_dtypes(include=[np.number]).columns.tolist()
        
        for coluna in colunas:
            if coluna not in df_norm.columns:
                continue
            
            if metodo == "minmax":
                min_val = df_norm[coluna].min()
                max_val = df_norm[coluna].max()
                df_norm[coluna] = (df_norm[coluna] - min_val) / (max_val - min_val)
                parametros[coluna] = {"min": min_val, "max": max_val}
                
            elif metodo == "zscore":
                media = df_norm[coluna].mean()
                std = df_norm[coluna].std()
                df_norm[coluna] = (df_norm[coluna] - media) / std
                parametros[coluna] = {"media": media, "std": std}
        
        return df_norm, parametros
    
    def desnormalizar_dados(self, df: pd.DataFrame, 
                            parametros: Dict,
                            metodo: str = "minmax") -> pd.DataFrame:
        """
        Reverte a normalização dos dados.
        
        Args:
            df: DataFrame normalizado
            parametros: Parâmetros salvos da normalização
            metodo: 'minmax' ou 'zscore'
        
        Returns:
            DataFrame com valores originais
        """
        df_orig = df.copy()
        
        for coluna, params in parametros.items():
            if coluna not in df_orig.columns:
                continue
            
            if metodo == "minmax":
                df_orig[coluna] = df_orig[coluna] * (params["max"] - params["min"]) + params["min"]
            elif metodo == "zscore":
                df_orig[coluna] = df_orig[coluna] * params["std"] + params["media"]
        
        return df_orig
    
    def calcular_variacoes(self, df: pd.DataFrame, 
                           coluna_valor: str) -> pd.DataFrame:
        """
        Calcula diferentes tipos de variações.
        
        Args:
            df: DataFrame com coluna de valores
            coluna_valor: Nome da coluna com valores
        
        Returns:
            DataFrame com variações adicionadas
        """
        df_var = df.copy()
        
        # Variação mensal (já disponível geralmente)
        if f"{coluna_valor}_mensal" not in df_var.columns:
            df_var[f"{coluna_valor}_mensal"] = df_var[coluna_valor]
        
        # Variação acumulada no ano
        df_var["ano"] = df_var["data"].dt.year
        df_var[f"{coluna_valor}_acum_ano"] = df_var.groupby("ano")[coluna_valor].transform(
            lambda x: (1 + x/100).cumprod() * 100 - 100
        )
        
        # Variação acumulada 12 meses
        df_var[f"{coluna_valor}_acum_12m"] = df_var[coluna_valor].rolling(12).apply(
            lambda x: (1 + x/100).prod() * 100 - 100, raw=True
        )
        
        # Variação trimestral
        df_var[f"{coluna_valor}_trimestral"] = df_var[coluna_valor].rolling(3).apply(
            lambda x: (1 + x/100).prod() * 100 - 100, raw=True
        )
        
        # Variação semestral
        df_var[f"{coluna_valor}_semestral"] = df_var[coluna_valor].rolling(6).apply(
            lambda x: (1 + x/100).prod() * 100 - 100, raw=True
        )
        
        df_var = df_var.drop(columns=["ano"])
        
        return df_var
    
    def criar_features_temporais(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cria features baseadas em tempo para uso em modelos.
        
        Args:
            df: DataFrame com coluna 'data'
        
        Returns:
            DataFrame com features temporais
        """
        df_feat = df.copy()
        
        # Features básicas de calendário
        df_feat["ano"] = df_feat["data"].dt.year
        df_feat["mes"] = df_feat["data"].dt.month
        df_feat["trimestre"] = df_feat["data"].dt.quarter
        df_feat["dia_do_ano"] = df_feat["data"].dt.dayofyear
        
        # Features cíclicas (seno/cosseno para capturar sazonalidade)
        df_feat["mes_sin"] = np.sin(2 * np.pi * df_feat["mes"] / 12)
        df_feat["mes_cos"] = np.cos(2 * np.pi * df_feat["mes"] / 12)
        df_feat["trimestre_sin"] = np.sin(2 * np.pi * df_feat["trimestre"] / 4)
        df_feat["trimestre_cos"] = np.cos(2 * np.pi * df_feat["trimestre"] / 4)
        
        # Features de tendência
        df_feat["tendencia"] = np.arange(len(df_feat))
        df_feat["tendencia_norm"] = df_feat["tendencia"] / len(df_feat)
        
        # Indicadores de período
        df_feat["inicio_ano"] = (df_feat["mes"] == 1).astype(int)
        df_feat["fim_ano"] = (df_feat["mes"] == 12).astype(int)
        df_feat["meio_ano"] = (df_feat["mes"] == 6).astype(int)
        
        return df_feat
    
    def criar_lags(self, df: pd.DataFrame, 
                   coluna: str, 
                   lags: List[int] = [1, 2, 3, 6, 12]) -> pd.DataFrame:
        """
        Cria variáveis lag (defasadas) para a coluna especificada.
        
        Args:
            df: DataFrame com dados
            coluna: Coluna para criar lags
            lags: Lista de períodos de defasagem
        
        Returns:
            DataFrame com lags adicionados
        """
        df_lags = df.copy()
        
        for lag in lags:
            df_lags[f"{coluna}_lag_{lag}"] = df_lags[coluna].shift(lag)
        
        return df_lags
    
    def criar_medias_moveis(self, df: pd.DataFrame, 
                            coluna: str,
                            janelas: List[int] = [3, 6, 12]) -> pd.DataFrame:
        """
        Cria médias móveis para a coluna especificada.
        
        Args:
            df: DataFrame com dados
            coluna: Coluna para calcular médias móveis
            janelas: Lista de tamanhos de janela
        
        Returns:
            DataFrame com médias móveis adicionadas
        """
        df_mm = df.copy()
        
        for janela in janelas:
            df_mm[f"{coluna}_mm_{janela}"] = df_mm[coluna].rolling(window=janela).mean()
            df_mm[f"{coluna}_std_{janela}"] = df_mm[coluna].rolling(window=janela).std()
        
        return df_mm
    
    def processar_ipca_geral(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Processa os dados do IPCA geral.
        
        Args:
            df: DataFrame do IPCA geral
        
        Returns:
            DataFrame processado
        """
        print("\n🔧 Processando IPCA Geral...")
        
        df_proc = df.copy()
        
        # Garantir ordem cronológica
        df_proc = df_proc.sort_values("data").reset_index(drop=True)
        
        # Tratar valores ausentes
        df_proc = self.tratar_valores_ausentes(df_proc)
        
        # Calcular variações se necessário
        if "variacao_acumulada_ano" not in df_proc.columns:
            df_proc = self.calcular_variacoes(df_proc, "variacao_mensal")
        
        # Criar features temporais
        df_proc = self.criar_features_temporais(df_proc)
        
        # Criar lags
        df_proc = self.criar_lags(df_proc, "variacao_mensal")
        
        # Criar médias móveis
        df_proc = self.criar_medias_moveis(df_proc, "variacao_mensal")
        
        print(f"  ✓ {len(df_proc)} registros processados")
        print(f"  ✓ {len(df_proc.columns)} features criadas")
        
        return df_proc
    
    def processar_ipca_grupos(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Processa os dados do IPCA por grupos.
        
        Args:
            df: DataFrame do IPCA por grupos
        
        Returns:
            DataFrame processado
        """
        print("\n🔧 Processando IPCA por Grupos...")
        
        df_proc = df.copy()
        
        # Garantir ordem cronológica
        df_proc = df_proc.sort_values("data").reset_index(drop=True)
        
        # Tratar valores ausentes
        df_proc = self.tratar_valores_ausentes(df_proc)
        
        # Adicionar features temporais básicas
        df_proc["ano"] = df_proc["data"].dt.year
        df_proc["mes"] = df_proc["data"].dt.month
        
        # Calcular IPCA geral ponderado a partir dos grupos
        grupos_disponiveis = [col for col in df_proc.columns if col in PESOS_GRUPOS]
        
        if grupos_disponiveis:
            peso_total = sum(PESOS_GRUPOS[g] for g in grupos_disponiveis)
            df_proc["ipca_ponderado"] = sum(
                df_proc[grupo] * PESOS_GRUPOS[grupo] / peso_total
                for grupo in grupos_disponiveis
            )
        
        print(f"  ✓ {len(df_proc)} registros processados")
        print(f"  ✓ {len(grupos_disponiveis)} grupos incluídos")
        
        return df_proc
    
    def processar_ipca_subitens(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Processa os dados do IPCA por subitens.
        
        Args:
            df: DataFrame do IPCA por subitens
        
        Returns:
            DataFrame processado
        """
        print("\n🔧 Processando IPCA por Subitens...")
        
        df_proc = df.copy()
        
        # Garantir ordem cronológica
        df_proc = df_proc.sort_values("data").reset_index(drop=True)
        
        # Tratar valores ausentes
        df_proc = self.tratar_valores_ausentes(df_proc)
        
        # Adicionar features temporais básicas
        df_proc["ano"] = df_proc["data"].dt.year
        df_proc["mes"] = df_proc["data"].dt.month
        
        # Calcular contribuição para inflação
        if "peso" in df_proc.columns and "variacao_mensal" in df_proc.columns:
            peso_total = df_proc.groupby("data")["peso"].transform("sum")
            df_proc["contribuicao"] = (df_proc["variacao_mensal"] * df_proc["peso"]) / peso_total
        
        print(f"  ✓ {len(df_proc)} registros processados")
        print(f"  ✓ {df_proc['subitem'].nunique()} subitens incluídos")
        
        return df_proc
    
    def processar_todos(self, dados: Dict[str, pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
        """
        Processa todos os dados coletados.
        
        Args:
            dados: Dicionário com DataFrames brutos
        
        Returns:
            Dicionário com DataFrames processados
        """
        print("\n" + "="*60)
        print("  INICIANDO PROCESSAMENTO DE DADOS")
        print("="*60)
        
        self.carregar_dados(dados)
        
        self.dados_processados = {
            "ipca_geral": self.processar_ipca_geral(self.dados_brutos["ipca_geral"]),
            "ipca_grupos": self.processar_ipca_grupos(self.dados_brutos["ipca_grupos"]),
            "ipca_subitens": self.processar_ipca_subitens(self.dados_brutos["ipca_subitens"])
        }
        
        # Salvar dados processados
        for nome, df in self.dados_processados.items():
            caminho = obter_caminho_dados(f"{nome}_processado")
            df.to_csv(caminho, index=False)
            print(f"  💾 Dados salvos: {caminho}")
        
        print("\n" + "="*60)
        print("  PROCESSAMENTO CONCLUÍDO")
        print("="*60)
        
        return self.dados_processados
    
    def dividir_treino_teste(self, df: pd.DataFrame, 
                              tamanho_teste: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Divide os dados em conjuntos de treino e teste.
        Mantém a ordem temporal (sem embaralhamento).
        
        Args:
            df: DataFrame com dados
            tamanho_teste: Proporção para teste (0 a 1)
        
        Returns:
            Tupla (df_treino, df_teste)
        """
        indice_corte = int(len(df) * (1 - tamanho_teste))
        
        df_treino = df.iloc[:indice_corte].copy()
        df_teste = df.iloc[indice_corte:].copy()
        
        print(f"\n📊 Divisão Treino/Teste:")
        print(f"  - Treino: {len(df_treino)} registros ({df_treino['data'].min()} a {df_treino['data'].max()})")
        print(f"  - Teste: {len(df_teste)} registros ({df_teste['data'].min()} a {df_teste['data'].max()})")
        
        return df_treino, df_teste


def main():
    """Função principal para teste do módulo."""
    # Carregar dados
    from coleta_dados import ColetorDadosIPCA
    
    coletor = ColetorDadosIPCA()
    dados_brutos = coletor.coletar_todos_dados()
    
    # Processar dados
    processador = ProcessadorDados()
    dados_processados = processador.processar_todos(dados_brutos)
    
    print("\n📋 Resumo dos Dados Processados:")
    print("-" * 40)
    
    for nome, df in dados_processados.items():
        print(f"\n{nome}:")
        print(f"  - Registros: {len(df)}")
        print(f"  - Colunas: {len(df.columns)}")
        if "data" in df.columns:
            print(f"  - Período: {df['data'].min()} a {df['data'].max()}")


if __name__ == "__main__":
    main()
