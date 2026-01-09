"""
Módulo de Métricas - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Métricas de avaliação e comparação de modelos
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from configuracao import DIRETORIO_RESULTADOS, obter_caminho_resultado


class AvaliadorModelos:
    """
    Classe para avaliação e comparação de modelos de previsão.
    
    Implementa diversas métricas de erro e testes estatísticos
    para comparação de modelos.
    """
    
    def __init__(self):
        self.metricas = {}
        self.comparacoes = {}
    
    # =========================================================================
    # MÉTRICAS DE ERRO
    # =========================================================================
    
    def mae(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Error - Erro Médio Absoluto."""
        return np.mean(np.abs(y_real - y_pred))
    
    def mse(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Squared Error - Erro Quadrático Médio."""
        return np.mean((y_real - y_pred) ** 2)
    
    def rmse(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Root Mean Squared Error - Raiz do Erro Quadrático Médio."""
        return np.sqrt(self.mse(y_real, y_pred))
    
    def mape(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Percentage Error - Erro Percentual Médio Absoluto."""
        # Evitar divisão por zero
        mask = y_real != 0
        if not mask.any():
            return np.nan
        return np.mean(np.abs((y_real[mask] - y_pred[mask]) / y_real[mask])) * 100
    
    def smape(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Symmetric MAPE - MAPE Simétrico."""
        denominador = (np.abs(y_real) + np.abs(y_pred)) / 2
        mask = denominador != 0
        if not mask.any():
            return np.nan
        return np.mean(np.abs(y_real[mask] - y_pred[mask]) / denominador[mask]) * 100
    
    def mase(self, y_real: np.ndarray, y_pred: np.ndarray,
             y_treino: np.ndarray = None) -> float:
        """Mean Absolute Scaled Error - Erro Absoluto Escalonado Médio."""
        if y_treino is None:
            # Usar naive forecast como base
            naive_erros = np.abs(np.diff(y_real))
        else:
            naive_erros = np.abs(np.diff(y_treino))
        
        if naive_erros.mean() == 0:
            return np.nan
        
        return self.mae(y_real, y_pred) / naive_erros.mean()
    
    def r2(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """R² - Coeficiente de Determinação."""
        ss_res = np.sum((y_real - y_pred) ** 2)
        ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
        
        if ss_tot == 0:
            return np.nan
        
        return 1 - (ss_res / ss_tot)
    
    def r2_ajustado(self, y_real: np.ndarray, y_pred: np.ndarray,
                    n_parametros: int) -> float:
        """R² Ajustado."""
        n = len(y_real)
        r2_val = self.r2(y_real, y_pred)
        
        if r2_val is np.nan or n <= n_parametros + 1:
            return np.nan
        
        return 1 - (1 - r2_val) * (n - 1) / (n - n_parametros - 1)
    
    def theil_u(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Theil's U Statistic - Estatística U de Theil."""
        # U1: Comparação com naive forecast (random walk)
        naive_pred = np.roll(y_real, 1)
        naive_pred[0] = y_real[0]
        
        mse_modelo = self.mse(y_real[1:], y_pred[1:])
        mse_naive = self.mse(y_real[1:], naive_pred[1:])
        
        if mse_naive == 0:
            return np.nan
        
        return np.sqrt(mse_modelo / mse_naive)
    
    def theil_u2(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Theil's U2 - Normalized RMSE."""
        rmse_val = self.rmse(y_real, y_pred)
        
        denom = np.sqrt(np.mean(y_real ** 2)) + np.sqrt(np.mean(y_pred ** 2))
        
        if denom == 0:
            return np.nan
        
        return rmse_val / denom
    
    def direcao_acertos(self, y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Percentual de acertos na direção da mudança."""
        mudanca_real = np.diff(y_real) > 0
        mudanca_pred = np.diff(y_pred) > 0
        
        return np.mean(mudanca_real == mudanca_pred) * 100
    
    def calcular_todas_metricas(self, y_real: np.ndarray,
                                 y_pred: np.ndarray,
                                 nome_modelo: str = "modelo") -> Dict:
        """
        Calcula todas as métricas para um modelo.
        
        Args:
            y_real: Valores reais
            y_pred: Valores previstos
            nome_modelo: Nome identificador
        
        Returns:
            Dicionário com todas as métricas
        """
        y_real = np.array(y_real)
        y_pred = np.array(y_pred)[:len(y_real)]
        
        metricas = {
            "modelo": nome_modelo,
            "n_observacoes": len(y_real),
            "mae": self.mae(y_real, y_pred),
            "mse": self.mse(y_real, y_pred),
            "rmse": self.rmse(y_real, y_pred),
            "mape": self.mape(y_real, y_pred),
            "smape": self.smape(y_real, y_pred),
            "mase": self.mase(y_real, y_pred),
            "r2": self.r2(y_real, y_pred),
            "theil_u": self.theil_u(y_real, y_pred),
            "direcao_acertos": self.direcao_acertos(y_real, y_pred)
        }
        
        self.metricas[nome_modelo] = metricas
        
        return metricas
    
    # =========================================================================
    # TESTES ESTATÍSTICOS DE COMPARAÇÃO
    # =========================================================================
    
    def teste_diebold_mariano(self, y_real: np.ndarray,
                               pred1: np.ndarray,
                               pred2: np.ndarray,
                               h: int = 1) -> Dict:
        """
        Teste de Diebold-Mariano para comparar previsões.
        
        H0: Os dois modelos têm a mesma precisão de previsão
        H1: Os modelos têm precisões diferentes
        
        Args:
            y_real: Valores reais
            pred1: Previsões do modelo 1
            pred2: Previsões do modelo 2
            h: Horizonte de previsão
        
        Returns:
            Dicionário com resultado do teste
        """
        n = len(y_real)
        
        # Erros
        e1 = y_real - pred1[:n]
        e2 = y_real - pred2[:n]
        
        # Diferença de perda (usando erro quadrático)
        d = e1 ** 2 - e2 ** 2
        
        d_bar = np.mean(d)
        
        # Variância de longo prazo (Newey-West)
        gamma_0 = np.var(d)
        gamma = [np.cov(d[:-i], d[i:])[0, 1] for i in range(1, h)]
        
        var_d = gamma_0 + 2 * sum(gamma)
        
        # Estatística DM
        if var_d <= 0:
            return {"erro": "Variância não positiva"}
        
        dm_stat = d_bar / np.sqrt(var_d / n)
        
        # P-valor (bilateral)
        p_valor = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        
        # Interpretação
        if p_valor < 0.05:
            if dm_stat < 0:
                interpretacao = "Modelo 1 é significativamente melhor"
            else:
                interpretacao = "Modelo 2 é significativamente melhor"
        else:
            interpretacao = "Não há diferença significativa entre os modelos"
        
        return {
            "estatistica_dm": dm_stat,
            "p_valor": p_valor,
            "diferenca_media": d_bar,
            "interpretacao": interpretacao
        }
    
    def teste_clark_west(self, y_real: np.ndarray,
                         pred_restrito: np.ndarray,
                         pred_irrestrito: np.ndarray) -> Dict:
        """
        Teste de Clark-West para modelos aninhados.
        
        Compara modelo restrito vs irrestrito.
        
        Args:
            y_real: Valores reais
            pred_restrito: Previsões do modelo restrito (mais simples)
            pred_irrestrito: Previsões do modelo irrestrito
        
        Returns:
            Dicionário com resultado do teste
        """
        n = len(y_real)
        
        e_r = y_real - pred_restrito[:n]
        e_u = y_real - pred_irrestrito[:n]
        
        # Estatística Clark-West
        f_hat = e_r ** 2 - (e_u ** 2 - (pred_restrito[:n] - pred_irrestrito[:n]) ** 2)
        
        f_bar = np.mean(f_hat)
        std_f = np.std(f_hat) / np.sqrt(n)
        
        if std_f == 0:
            return {"erro": "Desvio padrão zero"}
        
        cw_stat = f_bar / std_f
        
        # P-valor (unilateral, H1: irrestrito é melhor)
        p_valor = 1 - stats.norm.cdf(cw_stat)
        
        return {
            "estatistica_cw": cw_stat,
            "p_valor": p_valor,
            "interpretacao": "Modelo irrestrito é melhor" if p_valor < 0.05 
                            else "Modelo restrito é suficiente"
        }
    
    def teste_giacomini_white(self, y_real: np.ndarray,
                               pred1: np.ndarray,
                               pred2: np.ndarray) -> Dict:
        """
        Teste de Giacomini-White para capacidade preditiva condicional.
        
        Args:
            y_real: Valores reais
            pred1, pred2: Previsões dos modelos
        
        Returns:
            Dicionário com resultado do teste
        """
        n = len(y_real)
        
        L1 = (y_real - pred1[:n]) ** 2
        L2 = (y_real - pred2[:n]) ** 2
        
        delta_L = L1 - L2
        
        # Regressão de delta_L em constante
        t_stat, p_valor = stats.ttest_1samp(delta_L, 0)
        
        return {
            "estatistica_t": t_stat,
            "p_valor": p_valor,
            "diferenca_media": np.mean(delta_L),
            "interpretacao": "Modelos diferem significativamente" if p_valor < 0.05 
                            else "Sem diferença significativa"
        }
    
    # =========================================================================
    # COMPARAÇÃO DE MÚLTIPLOS MODELOS
    # =========================================================================
    
    def comparar_modelos(self, y_real: np.ndarray,
                         previsoes: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        Compara múltiplos modelos.
        
        Args:
            y_real: Valores reais
            previsoes: Dicionário {nome_modelo: previsoes}
        
        Returns:
            DataFrame com comparação
        """
        print("\n📊 Comparando Modelos...")
        
        resultados = []
        
        for nome, pred in previsoes.items():
            metricas = self.calcular_todas_metricas(y_real, pred, nome)
            resultados.append(metricas)
        
        df = pd.DataFrame(resultados)
        
        # Ordenar por RMSE
        df = df.sort_values("rmse")
        
        # Adicionar ranking
        df["ranking_rmse"] = range(1, len(df) + 1)
        df["ranking_mae"] = df["mae"].rank().astype(int)
        df["ranking_mape"] = df["mape"].rank().astype(int)
        
        # Ranking médio
        df["ranking_medio"] = (df["ranking_rmse"] + df["ranking_mae"] + df["ranking_mape"]) / 3
        
        self.comparacoes["tabela"] = df
        
        print("\n  📊 Resultado da comparação:")
        print(df[["modelo", "mae", "rmse", "mape", "r2", "ranking_medio"]].to_string(index=False))
        
        return df
    
    def matriz_dm(self, y_real: np.ndarray,
                  previsoes: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        Cria matriz de testes Diebold-Mariano entre todos os pares.
        
        Args:
            y_real: Valores reais
            previsoes: Dicionário de previsões
        
        Returns:
            Matriz de p-valores
        """
        print("\n📊 Matriz Diebold-Mariano...")
        
        nomes = list(previsoes.keys())
        n = len(nomes)
        
        matriz = np.zeros((n, n))
        
        for i, nome1 in enumerate(nomes):
            for j, nome2 in enumerate(nomes):
                if i != j:
                    resultado = self.teste_diebold_mariano(
                        y_real, previsoes[nome1], previsoes[nome2]
                    )
                    if "p_valor" in resultado:
                        matriz[i, j] = resultado["p_valor"]
                    else:
                        matriz[i, j] = np.nan
                else:
                    matriz[i, j] = np.nan
        
        df_matriz = pd.DataFrame(matriz, index=nomes, columns=nomes)
        
        self.comparacoes["matriz_dm"] = df_matriz
        
        return df_matriz
    
    def gerar_relatorio_metricas(self, y_real: np.ndarray,
                                  previsoes: Dict[str, np.ndarray]) -> str:
        """
        Gera relatório textual das métricas.
        
        Args:
            y_real: Valores reais
            previsoes: Dicionário de previsões
        
        Returns:
            String com relatório
        """
        df_comparacao = self.comparar_modelos(y_real, previsoes)
        
        melhor_modelo = df_comparacao.iloc[0]["modelo"]
        
        relatorio = []
        relatorio.append("=" * 60)
        relatorio.append("RELATÓRIO DE AVALIAÇÃO DE MODELOS")
        relatorio.append("=" * 60)
        relatorio.append("")
        relatorio.append(f"Número de observações: {len(y_real)}")
        relatorio.append(f"Número de modelos avaliados: {len(previsoes)}")
        relatorio.append("")
        relatorio.append("-" * 60)
        relatorio.append("MELHOR MODELO")
        relatorio.append("-" * 60)
        relatorio.append(f"  Modelo: {melhor_modelo}")
        
        metricas = df_comparacao.iloc[0]
        relatorio.append(f"  MAE: {metricas['mae']:.4f}")
        relatorio.append(f"  RMSE: {metricas['rmse']:.4f}")
        relatorio.append(f"  MAPE: {metricas['mape']:.2f}%")
        relatorio.append(f"  R²: {metricas['r2']:.4f}")
        relatorio.append("")
        relatorio.append("-" * 60)
        relatorio.append("RANKING COMPLETO")
        relatorio.append("-" * 60)
        
        for idx, row in df_comparacao.iterrows():
            relatorio.append(f"  {int(row['ranking_rmse'])}. {row['modelo']}")
            relatorio.append(f"     RMSE: {row['rmse']:.4f}, MAE: {row['mae']:.4f}")
        
        relatorio.append("")
        relatorio.append("=" * 60)
        
        texto = "\n".join(relatorio)
        
        # Salvar
        caminho = obter_caminho_resultado("relatorio_metricas", "txt")
        with open(caminho, "w") as f:
            f.write(texto)
        
        print(f"\n  💾 Relatório salvo: {caminho}")
        
        return texto


def main():
    """Função principal para teste do módulo."""
    np.random.seed(42)
    
    # Dados sintéticos
    n = 60
    y_real = np.cumsum(np.random.randn(n) * 0.3) + 5
    
    # Previsões de diferentes modelos
    previsoes = {
        "ARIMA": y_real + np.random.randn(n) * 0.5,
        "SARIMA": y_real + np.random.randn(n) * 0.4,
        "Prophet": y_real + np.random.randn(n) * 0.6,
        "LSTM": y_real + np.random.randn(n) * 0.45,
        "Ensemble": y_real + np.random.randn(n) * 0.35
    }
    
    # Avaliação
    avaliador = AvaliadorModelos()
    
    # Comparar modelos
    df = avaliador.comparar_modelos(y_real, previsoes)
    
    # Matriz DM
    matriz_dm = avaliador.matriz_dm(y_real, previsoes)
    
    # Relatório
    relatorio = avaliador.gerar_relatorio_metricas(y_real, previsoes)
    print(relatorio)


if __name__ == "__main__":
    main()
