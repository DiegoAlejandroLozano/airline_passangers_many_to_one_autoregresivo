# src/model.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from typing import Tuple

class AirPasengersRegressor(nn.Module):
    """
    Modelo de regresión many-to-one basado en LSTM para la serie AirPassengers.

    ### Descripción:
    Este modelo recibe una ventana temporal de longitud `seq_len` con `n_features` por timestep
    y produce una **única predicción escalar** por muestra (horizon=1 en el modelo).

    Aunque el proyecto evalúa un horizonte mayor (`horizon > 1`) en test, la lógica multi-step
    se logra de forma **autoregresiva** fuera del modelo (por ejemplo en `Evaluator.evaluate()`),
    reutilizando este modelo many-to-one repetidas veces:
    - Predice t+1 con la ventana actual.
    - Inserta la predicción al final de la ventana y desplaza.
    - Repite hasta completar el horizonte.

    ### Entrada y salida:
    - **Entrada (X)**: (B, seq_len, n_features)
        - En este proyecto, normalmente `n_features = 1` (Passengers).
    - **Salida (y_hat)**: (B,)
        - Una predicción por muestra del batch.

    ### Arquitectura:
    - `nn.LSTM` con soporte para:
        - `num_layers` (capas apiladas)
        - `bidirectional` (si True concatena direcciones)
        - `dropout` entre capas (solo si `num_layers > 1`)
    - `nn.Linear` como capa final (`head`) para mapear el último estado a un valor escalar.

    ### Inicialización de parámetros:
    Se aplica una inicialización recomendada para mejorar estabilidad:
    - `weight_ih`: Xavier Uniform
    - `weight_hh`: Orthogonal
    - `bias`: ceros con **forget gate bias = 1** (mejora retención de memoria al inicio)

    ### Nota:
    El nombre de la clase está como `AirPasengersRegressor` (sin la segunda 's' en Passengers).
    Si es un typo, puedes renombrarlo a `AirPassengersRegressor` para consistencia con el resto.
    """

    def __init__(
        self,
        input_shape   : Tuple[int, int] = (12, 1), # (seq_len, n_features)
        hidden_size   : int             = 64,
        num_layers    : int             = 1,
        dropout       : float           = 0.0, # Dropout entre capas LSTM (sin num_layers > 1)
        bidirectional : bool            = False # Si True, concatena direcciones en el último estado
    ):
        """
        Inicializa el modelo LSTM y la capa de salida (head) para regresión horizon=1.

        ### Funcionalidad:
        - Extrae `n_features` desde `input_shape`.
        - Crea la LSTM con `batch_first=True` para recibir entradas (B, seq_len, n_features).
        - Aplica dropout entre capas solo cuando `num_layers > 1` (comportamiento de PyTorch).
        - Define `head` como una capa lineal que produce 1 salida por muestra (horizon=1).
        - Ejecuta `_reset_parameters()` para inicializar pesos y sesgos.

        ### Parámetros:
        - **input_shape** (*Tuple[int, int]*): Forma de entrada: (seq_len, n_features).
          Por defecto (12, 1).
        - **hidden_size** (*int*): Tamaño del estado oculto de la LSTM.
        - **num_layers** (*int*): Número de capas apiladas en la LSTM.
        - **dropout** (*float*): Dropout entre capas LSTM (solo si `num_layers > 1`).
        - **bidirectional** (*bool*): Si True, usa LSTM bidireccional y concatena direcciones.

        ### Retorno:
        - (*None*): Inicializa los módulos internos.

        ### Excepciones:
        - No lanza excepciones explícitas. Errores pueden ocurrir si `input_shape`
          no tiene el formato esperado o si se usan tipos inválidos.
        """
        super().__init__()

        _, n_features      = input_shape
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size    = n_features,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = bidirectional
        )

        # Tamaño del vector del último paso temporal
        last_dim = hidden_size * (2 if bidirectional else 1)

        # Mapeo del último estado 'horizon' pasos
        self.head = nn.Linear(in_features=last_dim, out_features=1)

        self._reset_parameters()

    def _reset_parameters(self):
        """
        Inicializa los parámetros de la LSTM y la capa `head` con heurísticas recomendadas.

        ### Funcionalidad:
        - Inicializa la LSTM:
            - **weight_ih**: Xavier uniform
            - **weight_hh**: Orthogonal
            - **bias**: ceros con forget gate bias en 1
        - Inicializa `head`:
            - **weights**: Xavier uniform
            - **bias**: ceros

        ### ¿Por qué forget gate bias = 1?
        - En LSTM, iniciar la compuerta de olvido con sesgo positivo favorece retener información
          al principio del entrenamiento, lo cual suele estabilizar el aprendizaje en series temporales.

        ### Parámetros:
        - (*None*): Usa los parámetros internos del modelo.

        ### Retorno:
        - (*None*): Modifica pesos in-place.

        ### Excepciones:
        - No lanza excepciones explícitas.
        """
        # Inicialización recomendada para LSTM/Linear (Xavier/Orthogonal)
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                hidden = self.hidden_size
                param.data[hidden:2*hidden] = 1.0

        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        """
        Ejecuta el forward pass para predecir el siguiente valor de la serie (t+1).

        ### Funcionalidad:
        - Pasa la secuencia por la LSTM:
            - `out`: salida por timestep con forma (B, seq_len, last_dim)
        - Extrae el último timestep:
            - `last = out[:, -1, :]` con forma (B, last_dim)
        - Proyecta con una capa lineal a una salida escalar:
            - `y_hat = head(last)` con forma (B, 1)
        - Ajusta forma final a (B,) usando `squeeze(-1)`.

        ### Parámetros:
        - **x** (*torch.Tensor*): Entrada con forma (B, seq_len, n_features).
          En este proyecto típicamente (B, seq_len, 1).

        ### Retorno:
        - (*torch.Tensor*): Predicción con forma (B,), una por muestra.

        ### Excepciones:
        - **RuntimeError**: Si la forma de `x` no es compatible con la LSTM
          o si hay conflictos de dispositivo (CPU/CUDA).
        """
        """
        x: (B, seq_len, n_features = 1)
        y: (B,)
        """
        out, _ = self.lstm(x)    # out: (B, seq_len, last_dim)
        last   = out[:, -1, :]   # (B, last_dim)
        y_hat  = self.head(last) # (B,1)
        return y_hat.squeeze(-1) # (B,)
    
# === Prueba ===
def main():
    
    # Crear el modelo
    model = AirPasengersRegressor()

    # Simular un batch
    X = torch.randn(1, 12, 1)

    # Pasar por el modelo
    y_hat = model(X)

    # Mostrar forma y valores
    print(
        f"Entrada X shape: {X.shape}"
        f"\nValores X: {X}"
        f"\nSalida y_hat shape: {y_hat.shape}"
        f"\nPredicción:\n{y_hat}"
    )

if __name__ == "__main__":
    main()