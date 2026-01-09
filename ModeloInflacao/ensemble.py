"""
Módulo Ensemble - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Combinação de múltiplos modelos para previsão
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Callable
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

from configuracao import (
    ENSEMBLE_CONFIG, HORIZONTE_PREVISAO, INTERVALO_CONFIANCA
)


class ModeloEnsemble:
    """
    Classe para combinar previsões de múltiplos modelos.
    
    Implementa:
    - Média simples
    - Média ponderada (otimizada ou fixa)
    - Stacking com meta-modelo
    - Seleção do melhor modelo por período
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or ENSEMBLE_CONFIG
        self.modelos = {}
        self.previsoes = {}
        self.pesos = {}
        self.meta_modelo = None
        self.desempenho = {}
    
    def adicionar_modelo(self, nome: str, 
                         previsoes: np.ndarray,
                         modelo: object = None) -> None:
        """
        Adiciona um modelo ao ensemble.
        
        Args:
            nome: Nome identificador do modelo
            previsoes: Array de previsões
            modelo: Objeto do modelo (opcional)
        """
        self.modelos[nome] = modelo
        self.previsoes[nome] = np.array(previsoes)
        print(f"  ✓ Modelo '{nome}' adicionado ao ensemble")
    
    def media_simples(self) -> Dict:
        """
        Combina previsões usando média simples.
        
        Returns:
            Dicionário com previsão combinada
        """
        if not self.previsoes:
            print("  ⚠ Nenhum modelo adicionado")
            return None
        
        print("\n📈 Ensemble: Média Simples...")
        
        # Empilhar previsões
        previsoes_array = np.array(list(self.previsoes.values()))
        
        # Média
        media = np.mean(previsoes_array, axis=0)
        
        # Desvio padrão (para intervalo de confiança)
        std = np.std(previsoes_array, axis=0)
        
        resultado = {
            "valores": media,
            "limite_inferior": media - 1.96 * std,
            "limite_superior": media + 1.96 * std,
            "metodo": "media_simples",
            "n_modelos": len(self.previsoes)
        }
        
        print(f"  ✓ {len(self.previsoes)} modelos combinados")
        
        return resultado
    
    def media_ponderada(self, pesos: Dict[str, float] = None) -> Dict:
        """
        Combina previsões usando média ponderada.
        
        Args:
            pesos: Dicionário {nome_modelo: peso}
        
        Returns:
            Dicionário com previsão combinada
        """
        if not self.previsoes:
            return None
        
        print("\n📈 Ensemble: Média Ponderada...")
        
        # Usar pesos padrão se não fornecidos
        if pesos is None:
            pesos = self.config.get("pesos_iniciais", {})
        
        # Normalizar pesos para modelos disponíveis
        modelos_disponiveis = set(self.previsoes.keys())
        pesos_validos = {k: v for k, v in pesos.items() if k in modelos_disponiveis}
        
        if not pesos_validos:
            # Pesos iguais se nenhum especificado
            pesos_validos = {k: 1.0 for k in modelos_disponiveis}
        
        # Normalizar
        soma_pesos = sum(pesos_validos.values())
        pesos_norm = {k: v / soma_pesos for k, v in pesos_validos.items()}
        
        self.pesos = pesos_norm
        
        # Calcular média ponderada
        previsao = np.zeros_like(list(self.previsoes.values())[0])
        
        for nome, peso in pesos_norm.items():
            if nome in self.previsoes:
                previsao += peso * self.previsoes[nome]
        
        # Variância ponderada para intervalo
        variancia = np.zeros_like(previsao)
        for nome, peso in pesos_norm.items():
            if nome in self.previsoes:
                variancia += peso * (self.previsoes[nome] - previsao) ** 2
        std = np.sqrt(variancia)
        
        resultado = {
            "valores": previsao,
            "limite_inferior": previsao - 1.96 * std,
            "limite_superior": previsao + 1.96 * std,
            "metodo": "media_ponderada",
            "pesos": pesos_norm
        }
        
        print(f"  ✓ Pesos utilizados:")
        for nome, peso in pesos_norm.items():
            print(f"    - {nome}: {peso*100:.1f}%")
        
        return resultado
    
    def otimizar_pesos(self, y_real: np.ndarray) -> Dict[str, float]:
        """
        Otimiza pesos minimizando erro nas previsões.
        
        Args:
            y_real: Valores reais para comparação
        
        Returns:
            Dicionário com pesos otimizados
        """
        print("\n🔍 Otimizando pesos do ensemble...")
        
        if len(self.previsoes) < 2:
            return {k: 1.0 / len(self.previsoes) for k in self.previsoes}
        
        # Matriz de previsões
        nomes = list(self.previsoes.keys())
        X = np.column_stack([self.previsoes[nome][:len(y_real)] for nome in nomes])
        
        # Regressão para encontrar pesos ótimos
        try:
            modelo = Ridge(alpha=0.1, positive=True)
            modelo.fit(X, y_real)
            
            pesos_raw = modelo.coef_
            
            # Normalizar e garantir não-negativos
            pesos_raw = np.maximum(pesos_raw, 0)
            pesos_sum = pesos_raw.sum()
            
            if pesos_sum > 0:
                pesos_norm = pesos_raw / pesos_sum
            else:
                pesos_norm = np.ones(len(nomes)) / len(nomes)
            
            pesos_otimizados = {nome: float(peso) for nome, peso in zip(nomes, pesos_norm)}
            
            print(f"  ✓ Pesos otimizados:")
            for nome, peso in pesos_otimizados.items():
                print(f"    - {nome}: {peso*100:.1f}%")
            
            return pesos_otimizados
            
        except Exception as e:
            print(f"  ⚠ Erro na otimização: {e}")
            return {k: 1.0 / len(self.previsoes) for k in self.previsoes}
    
    def stacking(self, X_meta: np.ndarray = None,
                 y_meta: np.ndarray = None,
                 meta_tipo: str = "linear") -> Dict:
        """
        Combina modelos usando stacking com meta-modelo.
        
        Args:
            X_meta: Features para meta-modelo (previsões dos modelos base)
            y_meta: Target para treinar meta-modelo
            meta_tipo: 'linear' ou 'random_forest'
        
        Returns:
            Dicionário com previsão do stacking
        """
        print("\n📈 Ensemble: Stacking...")
        
        if X_meta is None:
            # Usar previsões dos modelos como features
            nomes = list(self.previsoes.keys())
            X_meta = np.column_stack([self.previsoes[nome] for nome in nomes])
        
        if y_meta is None:
            print("  ⚠ Meta-modelo requer y_meta para treinamento")
            return self.media_simples()
        
        try:
            # Criar meta-modelo
            if meta_tipo == "linear":
                self.meta_modelo = LinearRegression()
            elif meta_tipo == "random_forest":
                self.meta_modelo = RandomForestRegressor(n_estimators=50, random_state=42)
            
            # Treinar meta-modelo
            self.meta_modelo.fit(X_meta[:len(y_meta)], y_meta)
            
            # Prever
            previsao = self.meta_modelo.predict(X_meta)
            
            # Estimativa de incerteza
            residuos = y_meta - self.meta_modelo.predict(X_meta[:len(y_meta)])
            std_residuo = np.std(residuos)
            
            resultado = {
                "valores": previsao,
                "limite_inferior": previsao - 1.96 * std_residuo,
                "limite_superior": previsao + 1.96 * std_residuo,
                "metodo": f"stacking_{meta_tipo}",
                "meta_modelo": self.meta_modelo
            }
            
            print(f"  ✓ Meta-modelo {meta_tipo} treinado")
            
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro no stacking: {e}")
            return self.media_simples()
    
    def selecao_melhor(self, y_real: np.ndarray,
                       metrica: str = "mae") -> Dict:
        """
        Seleciona o melhor modelo baseado em desempenho.
        
        Args:
            y_real: Valores reais
            metrica: 'mae', 'rmse', 'mape'
        
        Returns:
            Dicionário com o melhor modelo
        """
        print(f"\n🏆 Selecionando melhor modelo (métrica: {metrica})...")
        
        melhor_nome = None
        melhor_score = np.inf
        
        for nome, previsao in self.previsoes.items():
            y_pred = previsao[:len(y_real)]
            
            if metrica == "mae":
                score = np.mean(np.abs(y_real - y_pred))
            elif metrica == "rmse":
                score = np.sqrt(np.mean((y_real - y_pred) ** 2))
            elif metrica == "mape":
                score = np.mean(np.abs((y_real - y_pred) / y_real)) * 100
            
            self.desempenho[nome] = score
            
            if score < melhor_score:
                melhor_score = score
                melhor_nome = nome
        
        print(f"  📊 Desempenho por modelo:")
        for nome, score in sorted(self.desempenho.items(), key=lambda x: x[1]):
            marcador = "🥇" if nome == melhor_nome else "  "
            print(f"    {marcador} {nome}: {score:.4f}")
        
        return {
            "valores": self.previsoes[melhor_nome],
            "metodo": "selecao_melhor",
            "melhor_modelo": melhor_nome,
            "score": melhor_score,
            "desempenho_todos": self.desempenho
        }
    
    def combinar_adaptativo(self, y_real: np.ndarray,
                            janela: int = 12) -> Dict:
        """
        Combina modelos adaptativamente baseado em desempenho recente.
        
        Args:
            y_real: Valores reais
            janela: Janela para calcular pesos adaptativos
        
        Returns:
            Dicionário com previsão adaptativa
        """
        print(f"\n📈 Ensemble Adaptativo (janela={janela})...")
        
        n = len(y_real)
        previsao_final = np.zeros(n)
        pesos_historico = {nome: [] for nome in self.previsoes}
        
        for t in range(n):
            if t < janela:
                # Janela insuficiente, usar média simples
                prev_t = np.mean([self.previsoes[nome][t] for nome in self.previsoes])
            else:
                # Calcular erros na janela recente
                erros = {}
                for nome, prev in self.previsoes.items():
                    erro_janela = np.mean(np.abs(y_real[t-janela:t] - prev[t-janela:t]))
                    erros[nome] = erro_janela
                
                # Converter erros em pesos (inverso do erro)
                erro_total = sum(1/e if e > 0 else 1e-6 for e in erros.values())
                pesos_t = {nome: (1/e if e > 0 else 1e-6) / erro_total 
                          for nome, e in erros.items()}
                
                # Previsão ponderada
                prev_t = sum(pesos_t[nome] * self.previsoes[nome][t] 
                            for nome in self.previsoes)
                
                for nome, peso in pesos_t.items():
                    pesos_historico[nome].append(peso)
            
            previsao_final[t] = prev_t
        
        # Pesos médios
        pesos_medios = {nome: np.mean(hist) if hist else 1/len(self.previsoes) 
                        for nome, hist in pesos_historico.items()}
        
        resultado = {
            "valores": previsao_final,
            "metodo": "adaptativo",
            "pesos_medios": pesos_medios,
            "pesos_historico": pesos_historico
        }
        
        print(f"  ✓ Pesos médios:")
        for nome, peso in pesos_medios.items():
            print(f"    - {nome}: {peso*100:.1f}%")
        
        return resultado
    
    def gerar_ensemble(self, y_real: np.ndarray = None,
                       metodo: str = None) -> Dict:
        """
        Gera previsão do ensemble usando o método especificado.
        
        Args:
            y_real: Valores reais (necessário para alguns métodos)
            metodo: 'media_simples', 'media_ponderada', 'otimizado', 
                    'stacking', 'melhor', 'adaptativo'
        
        Returns:
            Dicionário com previsão
        """
        metodo = metodo or self.config.get("metodo", "media_ponderada")
        
        print(f"\n📊 Gerando Ensemble (método: {metodo})...")
        
        if not self.previsoes:
            print("  ⚠ Nenhum modelo no ensemble")
            return None
        
        if metodo == "media_simples":
            return self.media_simples()
        
        elif metodo == "media_ponderada":
            return self.media_ponderada()
        
        elif metodo == "otimizado":
            if y_real is None:
                print("  ⚠ y_real necessário para otimização")
                return self.media_simples()
            pesos = self.otimizar_pesos(y_real)
            return self.media_ponderada(pesos)
        
        elif metodo == "stacking":
            return self.stacking(y_meta=y_real)
        
        elif metodo == "melhor":
            if y_real is None:
                print("  ⚠ y_real necessário para seleção")
                return self.media_simples()
            return self.selecao_melhor(y_real)
        
        elif metodo == "adaptativo":
            if y_real is None:
                print("  ⚠ y_real necessário para ensemble adaptativo")
                return self.media_simples()
            return self.combinar_adaptativo(y_real)
        
        else:
            print(f"  ⚠ Método '{metodo}' não reconhecido")
            return self.media_simples()
    
    def comparar_metodos(self, y_real: np.ndarray) -> pd.DataFrame:
        """
        Compara diferentes métodos de ensemble.
        
        Args:
            y_real: Valores reais
        
        Returns:
            DataFrame com comparação
        """
        print("\n📊 Comparando métodos de ensemble...")
        
        metodos = ["media_simples", "media_ponderada", "otimizado", "melhor"]
        resultados = []
        
        for metodo in metodos:
            try:
                resultado = self.gerar_ensemble(y_real, metodo)
                
                if resultado:
                    previsao = resultado["valores"][:len(y_real)]
                    
                    mae = np.mean(np.abs(y_real - previsao))
                    rmse = np.sqrt(np.mean((y_real - previsao) ** 2))
                    mape = np.mean(np.abs((y_real - previsao) / y_real)) * 100
                    
                    resultados.append({
                        "metodo": metodo,
                        "mae": mae,
                        "rmse": rmse,
                        "mape": mape
                    })
            except Exception as e:
                print(f"  ⚠ Erro no método {metodo}: {e}")
        
        df_comparacao = pd.DataFrame(resultados)
        df_comparacao = df_comparacao.sort_values("mae")
        
        print("\n  📊 Comparação de métodos:")
        print(df_comparacao.to_string(index=False))
        
        return df_comparacao


def main():
    """Função principal para teste do módulo."""
    np.random.seed(42)
    
    # Simular previsões de diferentes modelos
    n = 24
    y_real = np.random.randn(n) * 0.5 + 0.5
    
    previsoes_arima = y_real + np.random.randn(n) * 0.2
    previsoes_sarima = y_real + np.random.randn(n) * 0.15
    previsoes_prophet = y_real + np.random.randn(n) * 0.25
    previsoes_lstm = y_real + np.random.randn(n) * 0.18
    
    # Criar ensemble
    ensemble = ModeloEnsemble()
    
    ensemble.adicionar_modelo("ARIMA", previsoes_arima)
    ensemble.adicionar_modelo("SARIMA", previsoes_sarima)
    ensemble.adicionar_modelo("Prophet", previsoes_prophet)
    ensemble.adicionar_modelo("LSTM", previsoes_lstm)
    
    # Testar diferentes métodos
    resultado_media = ensemble.media_simples()
    resultado_ponderada = ensemble.media_ponderada()
    resultado_otimizado = ensemble.gerar_ensemble(y_real, "otimizado")
    
    # Comparar
    comparacao = ensemble.comparar_metodos(y_real)


if __name__ == "__main__":
    main()
