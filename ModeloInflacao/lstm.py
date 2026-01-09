"""
Módulo LSTM - Modelo de Previsão de Inflação Brasileira
Autor: Luiz Tiago Wilcke
Descrição: Rede Neural LSTM para séries temporais
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_DISPONIVEL = True
except ImportError:
    TENSORFLOW_DISPONIVEL = False
    print("⚠ TensorFlow não disponível para LSTM")

from sklearn.preprocessing import MinMaxScaler

from configuracao import (
    LSTM_CONFIG, HORIZONTE_PREVISAO, SEED_ALEATORIO,
    obter_caminho_modelo
)


class ModeloLSTM:
    """
    Classe para modelo LSTM de séries temporais.
    
    Implementa:
    - LSTM simples e empilhado
    - LSTM bidirecional
    - Previsão multi-step
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or LSTM_CONFIG
        self.modelo = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.historico = None
        self.parametros = {}
    
    def preparar_sequencias(self, dados: np.ndarray,
                            janela: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepara sequências para treinamento LSTM.
        
        Args:
            dados: Array de dados normalizados
            janela: Tamanho da janela temporal
        
        Returns:
            Tupla (X, y) de sequências
        """
        janela = janela or self.config.get("janela_temporal", 12)
        
        X, y = [], []
        
        for i in range(len(dados) - janela):
            X.append(dados[i:i+janela])
            y.append(dados[i+janela])
        
        return np.array(X), np.array(y)
    
    def criar_modelo(self, input_shape: Tuple[int, int],
                     tipo: str = "stacked") -> None:
        """
        Cria arquitetura do modelo LSTM.
        
        Args:
            input_shape: Formato de entrada (timesteps, features)
            tipo: 'simple', 'stacked', 'bidirectional'
        """
        if not TENSORFLOW_DISPONIVEL:
            print("  ⚠ TensorFlow não disponível")
            return
        
        tf.random.set_seed(SEED_ALEATORIO)
        np.random.seed(SEED_ALEATORIO)
        
        unidades_1 = self.config.get("unidades_lstm_1", 128)
        unidades_2 = self.config.get("unidades_lstm_2", 64)
        dropout = self.config.get("dropout", 0.2)
        
        self.modelo = Sequential()
        
        if tipo == "simple":
            self.modelo.add(LSTM(
                unidades_1,
                input_shape=input_shape,
                return_sequences=False
            ))
            self.modelo.add(Dropout(dropout))
            
        elif tipo == "stacked":
            self.modelo.add(LSTM(
                unidades_1,
                input_shape=input_shape,
                return_sequences=True
            ))
            self.modelo.add(Dropout(dropout))
            self.modelo.add(LSTM(unidades_2, return_sequences=False))
            self.modelo.add(Dropout(dropout))
            
        elif tipo == "bidirectional":
            self.modelo.add(Bidirectional(LSTM(
                unidades_1,
                return_sequences=True
            ), input_shape=input_shape))
            self.modelo.add(Dropout(dropout))
            self.modelo.add(Bidirectional(LSTM(unidades_2, return_sequences=False)))
            self.modelo.add(Dropout(dropout))
        
        # Camadas densas
        self.modelo.add(Dense(32, activation="relu"))
        self.modelo.add(Dense(1))
        
        # Compilar
        self.modelo.compile(
            optimizer=Adam(learning_rate=0.001),
            loss="mse",
            metrics=["mae"]
        )
        
        self.parametros["tipo"] = tipo
        self.parametros["arquitetura"] = self.modelo.summary
    
    def ajustar(self, serie: pd.Series,
                tipo: str = "stacked") -> Dict:
        """
        Ajusta modelo LSTM à série temporal.
        
        Args:
            serie: Série temporal
            tipo: Tipo de arquitetura LSTM
        
        Returns:
            Dicionário com resultados do treinamento
        """
        print(f"\n📈 Ajustando modelo LSTM ({tipo})...")
        
        serie_limpa = serie.dropna().values.reshape(-1, 1)
        
        if not TENSORFLOW_DISPONIVEL:
            print("  ⚠ TensorFlow não disponível")
            return self._lstm_simplificado(serie)
        
        # Normalizar
        dados_norm = self.scaler.fit_transform(serie_limpa)
        
        # Preparar sequências
        janela = self.config.get("janela_temporal", 12)
        X, y = self.preparar_sequencias(dados_norm, janela)
        
        # Reshape para LSTM [samples, timesteps, features]
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Divisão treino/validação
        val_split = self.config.get("validation_split", 0.15)
        n_val = int(len(X) * val_split)
        
        X_train, X_val = X[:-n_val], X[-n_val:]
        y_train, y_val = y[:-n_val], y[-n_val:]
        
        print(f"  📊 Janela temporal: {janela}")
        print(f"  📊 Amostras de treino: {len(X_train)}")
        print(f"  📊 Amostras de validação: {len(X_val)}")
        
        # Criar modelo
        self.criar_modelo(input_shape=(janela, 1), tipo=tipo)
        
        if self.modelo is None:
            return None
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=self.config.get("early_stopping_patience", 20),
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=10,
                min_lr=0.0001,
                verbose=1
            )
        ]
        
        # Treinar
        try:
            self.historico = self.modelo.fit(
                X_train, y_train,
                epochs=self.config.get("epochs", 200),
                batch_size=self.config.get("batch_size", 16),
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=0
            )
            
            # Métricas finais
            loss_final = self.historico.history["loss"][-1]
            val_loss_final = self.historico.history["val_loss"][-1]
            
            self.parametros.update({
                "janela": janela,
                "epochs_executados": len(self.historico.history["loss"]),
                "loss_final": loss_final,
                "val_loss_final": val_loss_final,
                "n_amostras": len(X)
            })
            
            print(f"  ✓ Modelo treinado")
            print(f"  📊 Epochs: {self.parametros['epochs_executados']}")
            print(f"  📊 Loss final: {loss_final:.6f}")
            print(f"  📊 Val Loss: {val_loss_final:.6f}")
            
            return {
                "modelo": self.modelo,
                "parametros": self.parametros,
                "historico": self.historico.history,
                "scaler": self.scaler
            }
            
        except Exception as e:
            print(f"  ⚠ Erro no treinamento: {e}")
            return None
    
    def _lstm_simplificado(self, serie: pd.Series) -> Dict:
        """Modelo simplificado sem TensorFlow."""
        print("  📊 Usando média móvel como aproximação...")
        
        previsao = serie.rolling(12).mean()
        
        return {
            "modelo": None,
            "parametros": {"tipo": "media_movel"},
            "previsao_in_sample": previsao
        }
    
    def prever(self, serie: pd.Series,
               horizonte: int = None) -> Dict:
        """
        Gera previsões para períodos futuros.
        
        Args:
            serie: Série temporal original
            horizonte: Número de períodos para prever
        
        Returns:
            Dicionário com previsões
        """
        if self.modelo is None:
            print("  ⚠ Modelo não treinado")
            return None
        
        horizonte = horizonte or HORIZONTE_PREVISAO
        
        print(f"\n🔮 Gerando previsões LSTM para {horizonte} períodos...")
        
        try:
            serie_limpa = serie.dropna().values.reshape(-1, 1)
            dados_norm = self.scaler.transform(serie_limpa)
            
            janela = self.config.get("janela_temporal", 12)
            
            previsoes = []
            entrada = dados_norm[-janela:].reshape(1, janela, 1)
            
            for _ in range(horizonte):
                pred = self.modelo.predict(entrada, verbose=0)
                previsoes.append(pred[0, 0])
                
                # Atualizar entrada
                entrada = np.roll(entrada, -1, axis=1)
                entrada[0, -1, 0] = pred[0, 0]
            
            # Desnormalizar
            previsoes_array = np.array(previsoes).reshape(-1, 1)
            previsoes_desnorm = self.scaler.inverse_transform(previsoes_array)
            
            # Estimar intervalo de confiança (usando erro de validação)
            std_erro = np.sqrt(self.parametros.get("val_loss_final", 0.01))
            std_desnorm = std_erro * (self.scaler.data_max_ - self.scaler.data_min_)
            
            resultado = {
                "valores": previsoes_desnorm.flatten(),
                "limite_inferior": (previsoes_desnorm - 1.96 * std_desnorm).flatten(),
                "limite_superior": (previsoes_desnorm + 1.96 * std_desnorm).flatten(),
                "horizonte": horizonte
            }
            
            print(f"  ✓ Previsões geradas")
            
            # Mostrar previsões
            print(f"\n  📊 Previsões:")
            for i in range(min(6, horizonte)):
                val = resultado["valores"][i]
                li = resultado["limite_inferior"][i]
                ls = resultado["limite_superior"][i]
                print(f"    Período {i+1}: {val:.2f}% [{li:.2f}%, {ls:.2f}%]")
            
            return resultado
            
        except Exception as e:
            print(f"  ⚠ Erro nas previsões: {e}")
            return None
    
    def obter_valores_ajustados(self, serie: pd.Series) -> np.ndarray:
        """
        Retorna os valores ajustados (in-sample).
        
        Args:
            serie: Série original
        
        Returns:
            Array com valores ajustados
        """
        if self.modelo is None:
            return None
        
        serie_limpa = serie.dropna().values.reshape(-1, 1)
        dados_norm = self.scaler.transform(serie_limpa)
        
        janela = self.config.get("janela_temporal", 12)
        X, _ = self.preparar_sequencias(dados_norm, janela)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Prever
        previsoes_norm = self.modelo.predict(X, verbose=0)
        
        # Desnormalizar
        previsoes = self.scaler.inverse_transform(previsoes_norm)
        
        # Adicionar NaN para primeiros valores (janela)
        valores_completos = np.full(len(serie_limpa), np.nan)
        valores_completos[janela:] = previsoes.flatten()
        
        return valores_completos
    
    def avaliar_modelo(self, serie: pd.Series,
                       tamanho_teste: float = 0.2) -> Dict:
        """
        Avalia o modelo com holdout.
        
        Args:
            serie: Série temporal
            tamanho_teste: Proporção para teste
        
        Returns:
            Dicionário com métricas
        """
        if not TENSORFLOW_DISPONIVEL:
            return None
        
        serie_limpa = serie.dropna()
        n_teste = int(len(serie_limpa) * tamanho_teste)
        
        serie_treino = serie_limpa.iloc[:-n_teste]
        serie_teste = serie_limpa.iloc[-n_teste:]
        
        # Treinar apenas com dados de treino
        resultado_treino = self.ajustar(serie_treino)
        
        if resultado_treino is None:
            return None
        
        # Prever período de teste
        previsoes = self.prever(serie_treino, horizonte=n_teste)
        
        if previsoes is None:
            return None
        
        # Calcular métricas
        y_real = serie_teste.values
        y_pred = previsoes["valores"][:len(y_real)]
        
        mae = np.mean(np.abs(y_real - y_pred))
        rmse = np.sqrt(np.mean((y_real - y_pred) ** 2))
        mape = np.mean(np.abs((y_real - y_pred) / y_real)) * 100
        
        return {
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "n_teste": n_teste,
            "y_real": y_real,
            "y_pred": y_pred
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
    
    # Modelo LSTM
    modelo_lstm = ModeloLSTM()
    
    serie = dados_processados["ipca_geral"]["variacao_mensal"]
    
    # Ajustar
    resultado = modelo_lstm.ajustar(serie, tipo="stacked")
    
    if resultado:
        # Previsões
        previsoes = modelo_lstm.prever(serie, horizonte=12)
        
        if previsoes:
            print(f"\n  📊 Média das previsões: {previsoes['valores'].mean():.2f}%")


if __name__ == "__main__":
    main()
