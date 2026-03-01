# src/data_loading.py

import math
from pathlib import Path
from typing  import Tuple, Optional

import numpy  as np
import pandas as pd
import torch

from torch.utils.data      import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

class DataModule:
    """
    DataModule para AirPassengers con enfoque many-to-one y evaluación autoregresiva multi-step.

    ### Descripción:
    Este DataModule prepara la serie AirPassengers para entrenamiento con modelos RNN/LSTM usando
    ventanas deslizantes. El flujo realiza un split temporal (train/val/test), aplica transformaciones
    opcionales (log), escala la serie con `StandardScaler` (fit SOLO con train) y construye DataLoaders.

    ### Enfoque del proyecto:
    - **Train/Val (many-to-one, horizon=1)**:
        - Cada muestra usa una ventana `X` de longitud `seq_len`
        - La etiqueta `y` es el siguiente valor inmediato (t+1)
    - **Test (autoregresivo, multi-step)**:
        - Se construye un conjunto de evaluación que produce:
            - `X`: ventanas iniciales de tamaño `seq_len`
            - `Y`: vectores con `horizon` pasos futuros (t+1 ... t+horizon)
        - Esto permite evaluar (o simular) un escenario multi-step donde el modelo
          podría predecir iterativamente usando sus propias salidas (autoregresión).

    ### Flujo general:
    - **Lee el CSV** y ordena por fecha/mes.
    - **Split temporal**: train → val → test (sin shuffle).
    - (Opcional) **log1p** sobre la serie (Passengers).
    - **Escalado** con `StandardScaler` ajustado SOLO con train.
    - **Ventanas train/val** con `_make_windows_train_val` (horizon=1).
    - **Ventanas test** con `_make_windows_test` (horizon > 1), usando el final de validación
      como contexto inicial (últimos `seq_len` puntos) para arrancar la evaluación.
    - Crea **DataLoaders** para train/val/test.

    ### Atributos principales:
    - **data_path** (*Path*): Ruta del CSV.
    - **batch_size** (*int*): Tamaño de batch para train/val.
    - **seq_len** (*int*): Longitud de la ventana.
    - **horizon** (*int*): Número de pasos futuros para el set de test (multi-step).
    - **valid_ratio** (*float*): Proporción de validación.
    - **test_ratio** (*float*): Proporción de prueba.
    - **shuffle_train** (*bool*): Si se barajan batches en train.
    - **num_workers** (*int*): Workers del DataLoader.
    - **use_log** (*bool*): Si se aplica log1p a la serie antes de escalar.
    - **scaler** (*Optional[StandardScaler]*): Escalador ajustado con train.
    - **input_shape** (*Tuple[int, int]*): Forma de entrada esperada por el modelo: (seq_len, 1).

    ### Nota importante sobre TEST:
    El DataLoader de test retorna `batch_size=1` y targets `Y` con forma (1, horizon) para facilitar
    simulación autoregresiva paso a paso en inferencia.
    """

    def __init__(
        self,
        data_path     :str   = "data/01_datos_raw/AirPassengers.csv",
        batch_size    :int   = 64,
        seq_len       :int   = 12,
        horizon       :int   = 3,
        valid_ratio   :float = 0.15,
        test_ratio    :float = 0.15,
        shuffle_train :bool  = True,
        num_workers   :int   = 0,
        use_log       :bool  = False
    ):
        """
        Inicializa el DataModule con parámetros de split, ventana, horizonte y DataLoaders.

        ### Funcionalidad:
        - Configura la ruta del dataset y los hiperparámetros de preparación.
        - Define `input_shape` como `(seq_len, 1)` porque este proyecto usa una sola variable:
          **Passengers**.
        - Inicializa `scaler` en `None` para ajustarlo posteriormente con el train set.

        ### Parámetros:
        - **data_path** (*str*): Ruta del CSV con AirPassengers.
        - **batch_size** (*int*): Tamaño de batch para train/val.
        - **seq_len** (*int*): Longitud de la ventana usada como entrada del modelo.
        - **horizon** (*int*): Cantidad de pasos futuros a construir en el set de test (multi-step).
        - **valid_ratio** (*float*): Proporción temporal destinada a validación.
        - **test_ratio** (*float*): Proporción temporal destinada a prueba.
        - **shuffle_train** (*bool*): Si el DataLoader de entrenamiento debe barajar.
        - **num_workers** (*int*): Número de workers para carga de batches.
        - **use_log** (*bool*): Si True, aplica `np.log1p` a la serie antes del escalado.

        ### Retorno:
        - (*None*): Solo configura atributos internos.

        ### Excepciones:
        - No lanza excepciones explícitas en el constructor. Los errores suelen aparecer en `build()`
          si el archivo no existe o los ratios/ventanas son inválidos.
        """
        self.data_path     = Path(data_path)
        self.batch_size    = batch_size
        self.seq_len       = seq_len
        self.horizon       = horizon
        self.valid_ratio   = valid_ratio
        self.test_ratio    = test_ratio
        self.shuffle_train = shuffle_train
        self.num_workers   = num_workers
        self.use_log       = use_log

        self.scaler: Optional[StandardScaler] = None
        self.input_shape: Tuple[int, int]     = (seq_len, 1) # (Seq_len, n_features = 1)

    def build(self):
        """
        Construye DataLoaders (train/val/test) y metadatos necesarios para entrenamiento/evaluación.

        ### Funcionalidad:
        - Verifica existencia del archivo en `data_path`.
        - Lee el CSV con `_read_csv` y extrae la serie `Passengers`.
        - Realiza split temporal (train/val/test) con `_time_split`.
        - (Opcional) Aplica `log1p` a train/val/test (solo a la serie objetivo).
        - Ajusta `StandardScaler` SOLO con train.
        - Transforma train/val/test a escala estándar (z-score).
        - Construye ventanas:
            - Train/Val: `_make_windows_train_val` (horizon=1).
            - Test: `_make_windows_test` (targets multi-step de tamaño `horizon`).
              Usa como contexto inicial los últimos `seq_len` puntos de validación.
        - Convierte a tensores PyTorch:
            - X -> (N, seq_len, 1)
            - y -> (N,) para train/val
            - Y -> (N, horizon) para test
        - Crea DataLoaders con `pin_memory` si hay CUDA.

        ### Retorno:
        - (*tuple*): Tupla con:
            - **train_dl** (*DataLoader*): DataLoader de entrenamiento.
            - **val_dl** (*DataLoader*): DataLoader de validación.
            - **test_dl** (*DataLoader*): DataLoader de prueba (batch_size=1).
            - **input_shape** (*Tuple[int, int]*): (seq_len, 1).
            - **scaler** (*StandardScaler*): Escalador ajustado con train.
            - **use_log** (*bool*): Indica si se aplicó log1p.
            - **horizon** (*int*): Horizonte multi-step usado en test.

        ### Excepciones:
        - **FileNotFoundError**: Si `data_path` no existe.
        - **ValueError**:
            - Si los ratios producen splits con tamaño 0.
            - Si la serie es muy corta para `seq_len` o para `seq_len + horizon`.
        - **IndexError**: Si `_read_csv` no encuentra columnas esperadas.
        """

        if not self.data_path.exists():
            raise FileNotFoundError(f"No se encontró el archivo: {self.data_path.resolve()}")
        
        # Generador reproducible
        g = torch.Generator()
        g.manual_seed(42)

        df         = self._read_csv(path=self.data_path)
        serie      = df["Passengers"].astype(np.float32).to_numpy()
        tr, va, te = self._time_split(serie=serie, valid_ratio=self.valid_ratio, test_ratio=self.test_ratio)

        if self.use_log:
            tr = np.log1p(tr)
            va = np.log1p(va)
            te = np.log1p(te)

        # Escalado (fit solo con train)
        self.scaler = StandardScaler().fit(tr.reshape(-1, 1))
        tr_sc       = self.scaler.transform(tr.reshape(-1, 1)).reshape(-1)
        va_sc       = self.scaler.transform(va.reshape(-1, 1)).reshape(-1)
        te_sc       = self.scaler.transform(te.reshape(-1, 1)).reshape(-1)     

        # Ventanas
        X_tr, y_tr = self._make_windows_train_val(serie=tr_sc, seq_len=self.seq_len)  
        X_va, y_va = self._make_windows_train_val(serie=va_sc, seq_len=self.seq_len)
        X_te, Y_te = self._make_windows_test(serie_val=va_sc, serie_test=te_sc, seq_len=self.seq_len, horizon=self.horizon) 

        # Tensores de entrada para RNN: X (N, seq_len, 1)
        X_tr = torch.from_numpy(X_tr).unsqueeze(-1)    
        X_va = torch.from_numpy(X_va).unsqueeze(-1)
        X_te = torch.from_numpy(X_te).unsqueeze(-1)

        y_tr = torch.from_numpy(y_tr)
        y_va = torch.from_numpy(y_va)
        Y_te = torch.from_numpy(Y_te)

        pin = torch.cuda.is_available()

        # DataLoaders
        train_dl = DataLoader(
            dataset            =  TensorDataset(X_tr, y_tr),
            batch_size         = self.batch_size,
            shuffle            = self.shuffle_train,
            num_workers        = self.num_workers,
            generator          = g,
            pin_memory         = pin,
            persistent_workers = (self.num_workers>0)
        )

        val_dl = DataLoader(
            dataset            = TensorDataset(X_va, y_va),
            batch_size         = self.batch_size,
            shuffle            = False,
            num_workers        = self.num_workers,
            generator          = g,
            pin_memory         = pin,
            persistent_workers = (self.num_workers>0)
        )

        test_dl = DataLoader(
            dataset            = TensorDataset(X_te, Y_te),
            batch_size         = 1,
            shuffle            = False,
            num_workers        = self.num_workers,
            generator          = g,
            pin_memory         = pin,
            persistent_workers = (self.num_workers>0)
        )

        return train_dl, val_dl, test_dl, self.input_shape, self.scaler, self.use_log, self.horizon

    # ========= Utils =========

    @staticmethod
    def _read_csv(path:Path) -> pd.DataFrame:
        """
        Lee el CSV de AirPassengers, normaliza nombres de columnas y ordena cronológicamente.

        ### Funcionalidad:
        - Carga el archivo CSV con pandas.
        - Detecta automáticamente:
            - columna de mes/fecha: nombre (lower) == `"month"`
            - columna objetivo: nombre (lower) == `"passengers"`
        - Convierte la columna de mes a datetime.
        - Ordena de forma ascendente y reinicia índice.
        - Renombra columnas a:
            - `"Month"` y `"Passengers"`

        ### Parámetros:
        - **path** (*Path*): Ruta del archivo CSV.

        ### Retorno:
        - (*pd.DataFrame*): DataFrame ordenado con columnas estandarizadas:
            - `"Month"` (*datetime64[ns]*)
            - `"Passengers"` (tipo numérico según el CSV)

        ### Excepciones:
        - **FileNotFoundError**: Si el archivo no existe.
        - **IndexError**: Si no existe una columna `"month"` o `"passengers"` en el CSV.
        - **ValueError / ParserError**: Si hay problemas al parsear el CSV o convertir fechas.
        """
        df            = pd.read_csv(path) 
        col_month     = [c for c in df.columns if c.lower()=="month"][0]
        col_pass      = [c for c in df.columns if c.lower()=="passengers"][0]
        df[col_month] = pd.to_datetime(df[col_month])
        df            = df.sort_values(col_month).reset_index(drop=True)
        df            = df.rename(columns={col_month:"Month", col_pass:"Passengers"})

        return df
    
    @staticmethod
    def _time_split(serie:np.ndarray, valid_ratio:float, test_ratio:float):
        """
        Divide una serie 1D en train/val/test respetando el orden temporal.

        ### Funcionalidad:
        - Calcula tamaños usando `floor` para valid y test.
        - El resto de datos se asigna a train.
        - Verifica que todos los splits tengan tamaño > 0.

        ### Parámetros:
        - **serie** (*np.ndarray*): Serie 1D con forma (N,).
        - **valid_ratio** (*float*): Proporción destinada a validación.
        - **test_ratio** (*float*): Proporción destinada a prueba.

        ### Retorno:
        - (*tuple*): (train, valid, test) como arreglos 1D:
            - **train** (*np.ndarray*)
            - **valid** (*np.ndarray*)
            - **test** (*np.ndarray*)

        ### Excepciones:
        - **ValueError**: Si los ratios generan splits inválidos (alguno queda con tamaño 0).
        """
        n       = len(serie)
        n_test  = int(math.floor(n*test_ratio))
        n_valid = int(math.floor(n*valid_ratio))
        n_train = n - n_valid - n_test

        if min(n_train, n_valid, n_test) <= 0:
            raise ValueError("Ratios inválidos para la longitud de la serie.")

        return serie[:n_train], serie[n_train:n_train+n_valid], serie[n_train+n_valid:]
    
    @staticmethod
    def _make_windows_train_val(serie:np.ndarray, seq_len:int):
        """
        Construye ventanas deslizantes many-to-one para entrenamiento/validación (horizon=1).

        ### Funcionalidad:
        - Genera pares (X, y) donde:
            - **X[i]** = serie[i : i+seq_len]
            - **y[i]** = serie[i+seq_len]   (siguiente paso inmediato)
        - Devuelve arreglos en float32.

        ### Parámetros:
        - **serie** (*np.ndarray*): Serie 1D ya transformada/escalada.
        - **seq_len** (*int*): Longitud de la ventana.

        ### Retorno:
        - (*tuple*): (X, y)
            - **X** (*np.ndarray*): Forma (N - seq_len, seq_len)
            - **y** (*np.ndarray*): Forma (N - seq_len,)

        ### Excepciones:
        - **ValueError**: Si la serie no tiene longitud suficiente para `seq_len`.
        """
        n_secuencias = len(serie) - seq_len
        if n_secuencias <= 0:
            raise ValueError(f"Serie muy corta para seq_len={seq_len}")
        
        X = np.zeros((n_secuencias, seq_len), dtype=np.float32)
        y = np.zeros((n_secuencias,), dtype=np.float32)

        for i in range(n_secuencias):
            X[i] = serie[i:i+seq_len]
            y[i] = serie[i+seq_len]

        return X, y
    
    @staticmethod
    def _make_windows_test(serie_val:np.ndarray, serie_test:np.ndarray, seq_len:int, horizon:int):
        """
        Construye ventanas para test con targets multi-step (horizon > 1), orientadas a evaluación autoregresiva.

        ### Funcionalidad:
        - Concatena:
            - los últimos `seq_len` puntos de validación (contexto inicial)
            - toda la serie de test
          Esto permite crear ventanas al inicio del test sin perder contexto temporal.
        - Construye muestras:
            - **X[i]**: ventana de longitud `seq_len`
            - **Y[i]**: vector con los próximos `horizon` valores:
              `serie[i+seq_len : i+seq_len+horizon]`
        - Devuelve:
            - X con forma (n_secuencias, seq_len)
            - Y con forma (n_secuencias, horizon)

        ### Parámetros:
        - **serie_val** (*np.ndarray*): Serie de validación escalada (1D).
        - **serie_test** (*np.ndarray*): Serie de prueba escalada (1D).
        - **seq_len** (*int*): Longitud de la ventana de entrada.
        - **horizon** (*int*): Número de pasos futuros por muestra.

        ### Retorno:
        - (*tuple*): (X, Y)
            - **X** (*np.ndarray*): (n_secuencias, seq_len) en float32
            - **Y** (*np.ndarray*): (n_secuencias, horizon) en float32

        ### Excepciones:
        - **ValueError**: Si la serie combinada es demasiado corta para `seq_len` y `horizon`.
        """       
        serie        = np.concatenate((serie_val[-seq_len:], serie_test))
        n_secuencias = len(serie) - seq_len - horizon + 1     

        if n_secuencias <= 0:
            raise ValueError(f"Serie muy corta para seq_len={seq_len} y horizon={horizon}")

        X = np.zeros((n_secuencias, seq_len), dtype=np.float32) 
        Y = np.zeros((n_secuencias, horizon), dtype=np.float32)

        for i in range(n_secuencias):
            X[i] = serie[i:i+seq_len]
            Y[i] = serie[i+seq_len:(i+seq_len+horizon)]

        return X, Y

# ========= Prueba de la clase =========
def main():
    dataModule = DataModule(data_path="../data/01_datos_raw/AirPassengers.csv", use_log=True)
    train_dl, val_dl, test_dl, input_shape, scaler, use_log, horizon = dataModule.build()

    for X, Y in test_dl:
        print(
            f"Forma de X: {X.shape}\tForma de Y: {Y.shape}"
            f"\nValores de Y:\n{Y}"
        )

if __name__ == "__main__":
    main()
