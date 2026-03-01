# src/evaluate_test.py
import torch

import numpy  as np
import pandas as pd

from typing           import Dict, Any, Optional
from torch.utils.data import DataLoader
from torch            import nn
from sklearn.metrics  import mean_absolute_error, mean_squared_error, r2_score

def _smape(y_true:np.ndarray, y_pred:np.ndarray, eps:float=1e-6) -> float:
    """
    Calcula el sMAPE (Symmetric Mean Absolute Percentage Error) en porcentaje.

    ### Funcionalidad:
    - Calcula el error porcentual absoluto simétrico:
      \n
      sMAPE = mean( 200 * |y_pred - y_true| / (|y_true| + |y_pred|) )
    - Evita divisiones por cero usando una máscara basada en `eps`.
    - Si no existen elementos válidos para calcular, retorna NaN.

    ### Parámetros:
    - **y_true** (*np.ndarray*): Valores reales (N,).
    - **y_pred** (*np.ndarray*): Predicciones (N,).
    - **eps** (*float*): Umbral mínimo para considerar el denominador válido.

    ### Retorno:
    - (*float*): sMAPE en porcentaje. Retorna `nan` si no hay elementos válidos.

    ### Excepciones:
    - No lanza excepciones explícitas; numpy puede lanzar errores de broadcasting
      si las formas no son compatibles.
    """
    denom = np.abs(y_true) + np.abs(y_pred)
    mask  = denom > eps
    if not np.any(mask):
        return float("nan")
    return float(np.mean(200.0 * np.abs(y_pred[mask]-y_true[mask]) / denom[mask]))

class Evaluator:
    """
    Evaluador para test autoregresivo many-to-one (multi-step) en AirPassengers.

    ### Descripción:
    Este evaluador está diseñado para un modelo **many-to-one** (predice 1 paso),
    pero lo utiliza en un escenario **multi-step autoregresivo** para predecir un horizonte completo.

    ### Idea principal (autoregresión):
    Dado un input inicial:
    - X: (1, seq_len, 1)

    Se predice secuencialmente:
    - t+1: ŷ1 = model(X)
    - Se construye un nuevo X desplazando la ventana:
        - se elimina el primer valor de la ventana
        - se agrega la predicción ŷ1 al final
    - t+2: ŷ2 = model(X_desplazado)
    - ...
    - hasta completar `horizon` predicciones.

    ### Qué evalúa:
    - **Evaluación por time step (t+1, t+2, ... t+horizon)** en escala original.
    - **Evaluación global** (aplanando todos los horizontes) en escala original.

    ### Supuestos:
    - El `DataLoader` de test entrega:
        - **X** con forma (1, seq_len, 1)
        - **Y** con forma (1, horizon)  (valores reales futuros en escala escalada)
    - El modelo retorna una predicción **escalar** por batch:
        - y_hat con forma (B,) o (B,1) (aquí se asume que termina como escalar por muestra).
    - `scaler` fue ajustado con 1 feature (Passengers).
    - Si `use_log=True`, se aplica `expm1` al invertir transformaciones.

    ### Atributos:
    - **model** (*nn.Module*): Modelo many-to-one a evaluar.
    - **horizon** (*int*): Cantidad de pasos futuros a predecir autoregresivamente.
    - **scaler** (*StandardScaler*): Escalador requerido para volver a escala original.
    - **use_log** (*bool*): Si True, invierte log con `expm1`.
    - **device** (*str*): Dispositivo ("cpu" o "cuda").

    ### Salidas:
    - Imprime en consola:
        - Tabla con métricas por horizonte (t+1 ... t+horizon).
        - Métricas globales aplanadas.
    """

    def __init__(
        self,
        model   : nn.Module,
        horizon : int,
        *,
        scaler,
        use_log : bool = False,
        device  : str  = "cpu"
    ):
        """
        Inicializa el evaluador configurando modelo, horizonte y utilidades de inversión.

        ### Funcionalidad:
        - Valida que exista `scaler` (necesario para invertir la escala).
        - Mueve el modelo al dispositivo indicado.
        - Guarda `horizon`, `use_log` y `device`.

        ### Parámetros:
        - **model** (*nn.Module*): Modelo many-to-one (predice 1 paso).
        - **horizon** (*int*): Número de predicciones a generar autoregresivamente.
        - **scaler** (*StandardScaler*): Escalador ajustado con train (1 feature).
        - **use_log** (*bool*): Si True, aplica `expm1` al invertir (asume que se usó `log1p`).
        - **device** (*str*): Dispositivo de ejecución ("cpu" o "cuda").

        ### Retorno:
        - (*None*): Inicializa atributos internos.

        ### Excepciones:
        - **ValueError**: Si `scaler` es None (no se puede invertir escalado).
        """
        if scaler is None:
            raise ValueError("Se requiere 'scaler' para invertir el escalado")
        
        self.model   = model.to(device)
        self.horizon = horizon
        self.scaler  = scaler
        self.use_log = use_log
        self.device  = device

    @staticmethod
    def _to_np(z:torch.Tensor) -> np.ndarray:
        """
        Convierte un tensor PyTorch a numpy de forma segura para evaluación.

        ### Funcionalidad:
        - `detach()` para desconectar del grafo.
        - `cpu()` para mover a CPU.
        - `numpy()` para convertir.

        ### Parámetros:
        - **z** (*torch.Tensor*): Tensor a convertir.

        ### Retorno:
        - (*np.ndarray*): Arreglo numpy equivalente.
        """
        return z.detach().cpu().numpy()
    
    @staticmethod
    def _calcular_metricas(y_true:np.ndarray, y_pred:np.ndarray) -> Dict[str, Any]:
        """
        Calcula métricas estándar para regresión.

        ### Funcionalidad:
        - Calcula:
            - MAE
            - RMSE
            - R2
            - sMAPE

        ### Parámetros:
        - **y_true** (*np.ndarray*): Valores reales (N,).
        - **y_pred** (*np.ndarray*): Predicciones (N,).

        ### Retorno:
        - (*Dict[str, Any]*): Diccionario con métricas:
          {"MAE": ..., "RMSE": ..., "R2": ..., "sMAPE": ...}
        """
        mae   = mean_absolute_error(y_true=y_true, y_pred=y_pred)
        mse   = mean_squared_error(y_true=y_true, y_pred=y_pred)
        rmse  = float(np.sqrt(mse))
        smape = _smape(y_true=y_true, y_pred=y_pred)
        r2    = r2_score(y_true=y_true, y_pred=y_pred)
        return {"MAE":mae, "RMSE":rmse, "R2":r2, "sMAPE": smape}
    
    def _inverse_1d(self, z:np.ndarray) -> np.ndarray:
        """
        Invierte la transformación del target: StandardScaler (1 feature) y log (opcional).

        ### Funcionalidad:
        - Recibe un vector 1D en escala escalada (z-score).
        - Aplica `inverse_transform` del `StandardScaler`.
        - Si `use_log=True`, aplica `np.expm1` para invertir `log1p`.

        ### Parámetros:
        - **z** (*np.ndarray*): Vector 1D en escala escalada (N,).

        ### Retorno:
        - (*np.ndarray*): Vector 1D en escala original (Passengers) (N,).

        ### Excepciones:
        - **ValueError**: Si `scaler` recibe forma no compatible.
        """
        inv = self.scaler.inverse_transform(z.reshape(-1, 1)).reshape(-1)
        if self.use_log:
            inv = np.expm1(inv)
        return inv    
    
    def _evaluar_por_time_step(self, y_true_sc:np.ndarray, y_pred_sc:np.ndarray):
        """
        Calcula e imprime métricas separadas para cada horizonte (t+1 ... t+horizon).

        ### Funcionalidad:
        - Para cada time step `t`:
            - Extrae `y_true_sc[:, t]` y `y_pred_sc[:, t]`
            - Invierte a escala original
            - Calcula métricas
        - Construye un DataFrame con índice:
            - "t+1", "t+2", ..., "t+horizon"
        - Imprime la tabla en consola.

        ### Parámetros:
        - **y_true_sc** (*np.ndarray*): Verdaderos en escala escalada con forma (N, horizon).
        - **y_pred_sc** (*np.ndarray*): Predicciones en escala escalada con forma (N, horizon).

        ### Retorno:
        - (*None*): Imprime resultados.

        ### Excepciones:
        - No lanza excepciones explícitas; pueden aparecer errores si las formas no coinciden.
        """
        resultados = []

        for t in range(self.horizon):
            y_true_por_time_step = self._inverse_1d(z=y_true_sc[:, t])
            y_pred_por_time_step = self._inverse_1d(z=y_pred_sc[:, t])

            resultado = self._calcular_metricas(
                y_true = y_true_por_time_step,
                y_pred = y_pred_por_time_step
            )
            resultado["Horizonte"] = f"t+{t+1}"
            resultados.append(resultado)

        df = pd.DataFrame(resultados)
        df.set_index("Horizonte", inplace=True)

        print(
            f"\nEvaluación por TimeStep:"
            f"\n========================"
            f"\n\n{df}"
        ) 

    def _evaluacion_global(self, y_true_sc:np.ndarray, y_pred_sc:np.ndarray):
        """
        Calcula e imprime métricas globales aplanando todos los horizontes en un solo vector.

        ### Funcionalidad:
        - Convierte `y_true_sc` y `y_pred_sc` de (N, horizon) a (N*horizon,).
        - Invierte a escala original.
        - Calcula métricas globales (MAE, RMSE, R2, sMAPE).
        - Imprime resultados en consola como `pd.Series`.

        ### Parámetros:
        - **y_true_sc** (*np.ndarray*): Verdaderos en escala escalada (N, horizon).
        - **y_pred_sc** (*np.ndarray*): Predicciones en escala escalada (N, horizon).

        ### Retorno:
        - (*None*): Imprime resultados.
        """
        y_true_sc  = y_true_sc.flatten()
        y_pred_sc  = y_pred_sc.flatten()
        y_true     = self._inverse_1d(z=y_true_sc)
        y_pred     = self._inverse_1d(z=y_pred_sc)
        metricas   = self._calcular_metricas(y_true=y_true, y_pred=y_pred)
        resultados = pd.Series(metricas)

        print(
            f"\nEvaluación Global"
            f"\n================="
            f"\n\n{resultados}"
        )
    
    def evaluate(self, dl_test:DataLoader):
        """
        Ejecuta evaluación autoregresiva multi-step sobre el DataLoader de test.

        ### Funcionalidad:
        - Recorre el `dl_test` (típicamente con `batch_size=1`).
        - Para cada muestra:
            - Inicializa `X_desplazado` como la ventana original.
            - Genera predicciones autoregresivas por `horizon` pasos:
                1) `Y_pred = model(X_desplazado)`  (predice t+1)
                2) Inserta la predicción al final de la ventana y desplaza:
                   `X_desplazado = concat(X_desplazado[:, 1:, :], new_value)`
                3) Repite para obtener t+2, ..., t+horizon
            - Guarda la secuencia predicha (en escala escalada) en `preds_sc`.
            - Guarda el target real `Y` (en escala escalada) en `true_sc`.
        - Concatena predicciones y verdaderos a arreglos:
            - `y_pred_sc`: (N, horizon)
            - `y_true_sc`: (N, horizon)
        - Imprime:
            - Evaluación por time step (`_evaluar_por_time_step`)
            - Evaluación global (`_evaluacion_global`)

        ### Parámetros:
        - **dl_test** (*DataLoader*): DataLoader de test que entrega:
            - X: (1, seq_len, 1)
            - Y: (1, horizon)

        ### Retorno:
        - (*None*): Realiza evaluación e imprime resultados.

        ### Excepciones:
        - **RuntimeError**: Si hay incompatibilidades de forma/dispositivo durante forward
          o durante la concatenación de la ventana.
        - **ValueError**: Si ocurre un problema al invertir el escalado en `_inverse_1d`.
        """
        device   = torch.device(self.device)
        use_cuda = (device.type=="cuda")
        self.model.eval()
        preds_sc, true_sc = [], []
        with torch.no_grad():
            for X, Y in dl_test:
                X, Y  = X.to(self.device, non_blocking=use_cuda), Y.to(self.device, non_blocking=use_cuda)
                X_desplazado = X
                Y_secuencia  = []
                for _ in range(self.horizon):
                    Y_pred       = self.model(X_desplazado)                    
                    new_value    = Y_pred.detach().unsqueeze(0).unsqueeze(-1)
                    X_desplazado = torch.cat((X_desplazado[:, 1:, :], new_value), dim=1)
                    Y_secuencia.append(Y_pred.item())
                
                preds_sc.append(np.array(Y_secuencia, dtype=np.float32).reshape(1, -1))
                true_sc.append(self._to_np(z=Y))

        y_pred_sc = np.concatenate(preds_sc, axis=0)
        y_true_sc = np.concatenate(true_sc, axis=0)

        # Evaluaciones
        self._evaluar_por_time_step(y_true_sc=y_true_sc, y_pred_sc=y_pred_sc)
        self._evaluacion_global(y_true_sc=y_true_sc, y_pred_sc=y_pred_sc)
                

# === Prueba ===
def main():
    from data_loading import DataModule
    from model        import AirPasengersRegressor

    datos = DataModule(
        data_path = "../data/01_datos_raw/AirPassengers.csv",
        use_log   = True
    )
    _, _, test_dl, input_shape, scaler, use_log, horizon = datos.build()

    modelo = AirPasengersRegressor(
        input_shape = input_shape
    )

    evaluador = Evaluator(
        model   = modelo,
        horizon = horizon,
        scaler  = scaler,
        use_log = use_log,
    )
    evaluador.evaluate(dl_test=test_dl)

if __name__ == "__main__":
    main()