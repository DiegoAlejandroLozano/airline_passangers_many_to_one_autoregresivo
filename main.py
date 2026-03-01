# main.py

import os, torch, random

from torch      import nn
from matplotlib import pyplot as plt

import numpy as np

from src.data_loading  import DataModule
from src.model         import AirPasengersRegressor
from src.train         import train_regression
from src.evaluate_test import Evaluator

# ---------- Reproducibilidad ----------
def set_seed(seed:int=42):
    """
    Fija semillas y configuraciones para mejorar la reproducibilidad de experimentos en PyTorch.

    ### Funcionalidad:
    - Establece semillas para:
        - **random** (Python)
        - **numpy**
        - **torch** (CPU)
        - **torch** (GPU: todas las GPUs disponibles)
    - Configura cuDNN para favorecer determinismo:
        - `torch.backends.cudnn.deterministic = True`
        - `torch.backends.cudnn.benchmark = False`
    - Controla el uso de algoritmos deterministas con:
        - `torch.use_deterministic_algorithms(False)`

    ### Nota importante:
    - La reproducibilidad puede variar según hardware, versión de CUDA/cuDNN y ciertas operaciones.
    - Forzar determinismo total puede disminuir rendimiento o incluso generar errores si se habilitan
      algoritmos deterministas estrictos (`use_deterministic_algorithms(True)`).

    ### Parámetros:
    - **seed** (*int*): Semilla a utilizar.

    ### Retorno:
    - (*None*): Modifica configuraciones globales.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    torch.use_deterministic_algorithms(False)
# -------------------------------------

def main():
    """
    Script principal del proyecto AirPassengers (many-to-one + evaluación autoregresiva multi-step).

    ### Descripción:
    Este script ejecuta un pipeline completo de entrenamiento y evaluación para la serie AirPassengers,
    utilizando un modelo LSTM **many-to-one** (predice 1 paso adelante), pero evaluado en test de forma
    **autoregresiva** para generar un horizonte completo (t+1 ... t+horizon).

    ### Flujo del pipeline:
    1) **Reproducibilidad**
       - Se fija semilla para obtener resultados consistentes entre ejecuciones.

    2) **Carga y preparación de datos** (`DataModule`)
       - Lee el CSV y realiza split temporal (train/val/test).
       - (Opcional) Aplica `log1p` sobre la serie.
       - Ajusta `StandardScaler` SOLO con train.
       - Construye ventanas:
         - Train/Val: many-to-one (X -> ventana, y -> siguiente valor).
         - Test: targets multi-step (Y con tamaño `horizon`) para evaluar autoregresión.

    3) **Modelo** (`AirPasengersRegressor`)
       - LSTM many-to-one:
         - Entrada: (B, seq_len, 1)
         - Salida:  (B,)

    4) **Entrenamiento** (`train_regression`)
       - Entrena con `MSELoss`, AMP si CUDA, gradient clipping y guardado del mejor checkpoint
         por menor RMSE de validación.

    5) **Curvas de entrenamiento**
       - Guarda en `reports/curvas_rmse.png` las curvas de RMSE (train vs val) sobre datos escalados.

    6) **Evaluación en TEST (escala original)**
       - Evalúa usando `Evaluator`, el cual:
         - Predice autoregresivamente `horizon` pasos:
           predice t+1, desplaza ventana, predice t+2, etc.
         - Invierte escalado (y log si aplica).
         - Imprime métricas por time step y métricas globales.

    ### Configuración usada en este archivo:
    - DataModule:
        - `batch_size = 16`
        - `seq_len = 6`
        - `horizon = 3`
        - `use_log = True`
        - `data_path = data/01_datos_raw/AirPassengers.csv`
    - Modelo:
        - `hidden_size = 1024`
        - `num_layers = 2`
        - `dropout = 0.0`
    - Entrenamiento:
        - `num_epochs = 100`
        - `learning_rate = 1e-3`
        - `print_every = 50`
        - `grad_clip = 1.0`
        - checkpoint: `models/best_model.pth`

    ### Artefactos generados:
    - `reports/curvas_rmse.png` (curvas RMSE train/val en escala escalada)
    - `models/best_model.pth` (si el trainer lo guarda)

    ### Retorno:
    - (*None*): Ejecuta el pipeline completo e imprime evaluación final.

    ### Excepciones:
    - **FileNotFoundError**: Si no existe el CSV en la ruta dada.
    - **ValueError**: Si `seq_len`/`horizon` o ratios generan ventanas/splits inválidos.
    - **RuntimeError**: Si hay errores en entrenamiento/evaluación por CPU/CUDA o formas incompatibles.
    - **OSError / IOError**: Si falla la escritura de archivos (curvas o modelo).
    """
    set_seed(seed=42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Datos
    datos = DataModule(
        data_path  = "data/01_datos_raw/AirPassengers.csv",
        batch_size = 16,
        seq_len    = 6,
        horizon    = 3,
        use_log    = True
    )
    train_dl, val_dl, test_dl, input_shape, scaler, use_log, horizon = datos.build()

    # 2. Modelo
    model = AirPasengersRegressor(
        input_shape = input_shape,
        hidden_size = 1024,
        num_layers  = 2,
        dropout     = 0.0
    )

    # 3. Entrenamiento
    model_path     = "models/best_model.pth"
    model_entrenado, history = train_regression(
        model         = model,
        train_dl      = train_dl,
        val_dl        = val_dl,
        num_epochs    = 100,
        learning_rate = 1e-3,
        model_path    = model_path,
        print_every   = 50,
        grad_clip     = 1.0        
    )

    # 4. Curvas
    os.makedirs("reports", exist_ok=True)
    plt.figure(figsize=(9, 4))
    plt.plot(history["train_rmse"], label="Train RMSE")
    plt.plot(history["val_rmse"], label="Val RMSE")
    plt.xlabel("Época")
    plt.ylabel("RMSE (Datos escalados)")
    plt.title("Curva de entrenamiento")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/curvas_rmse.png", dpi=200)

    # 5. Evaluar en TEST (escala original)
    evaluador = Evaluator(
        model   = model_entrenado,
        horizon = horizon,
        scaler  = scaler,
        use_log = use_log,
        device  = device
    )
    evaluador.evaluate(dl_test=test_dl)

if __name__ == "__main__":
    main()