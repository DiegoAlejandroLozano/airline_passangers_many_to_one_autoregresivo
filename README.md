# ✈️ AirPassengers Forecasting (Many-to-One Autoregresivo) con LSTM – PyTorch
### Predicción multi-step (t+1 … t+horizon) usando un modelo one-step y realimentación (autoregresión)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Time Series](https://img.shields.io/badge/Time%20Series-Forecasting-blue?style=flat)
![Model](https://img.shields.io/badge/Model-LSTM-orange?style=flat)

Este proyecto implementa un pipeline **modular y reproducible** para **forecasting de series temporales** sobre el dataset **AirPassengers**, utilizando un modelo **LSTM many-to-one** (predice 1 paso) y una **evaluación autoregresiva multi-step** para generar un horizonte completo de predicciones.

---

## ✅ ¿Qué incluye este proyecto?

- **DataModule (src/data_loading.py)** para:
  - Lectura del CSV
  - Split temporal *train/val/test* (sin fuga de información)
  - Transformación opcional `log1p`
  - Escalado con `StandardScaler` (fit SOLO con train)
  - Ventanas deslizantes:
    - Train/Val: **one-step** (horizon=1)
    - Test: targets **multi-step** de tamaño `horizon` para evaluación
  - DataLoaders listos para PyTorch

- **Modelo LSTM (src/model.py)**:
  - `AirPasengersRegressor` (many-to-one)
  - Soporta `num_layers`, `hidden_size`, `dropout`, `bidirectional`
  - Inicialización recomendada (Xavier/Orthogonal + forget gate bias)

- **Entrenamiento (src/train.py)**:
  - Pérdida: `MSELoss`
  - Optimizador: Adam (por defecto) o SGD
  - AMP (precisión mixta) si hay CUDA
  - Gradient clipping (`clip_grad_norm_`)
  - Guardado del mejor checkpoint por **menor RMSE de validación**

- **Evaluación autoregresiva (src/evaluate_test.py)**:
  - Predicción multi-step generando t+1, t+2, …, t+horizon
  - Realimentación: cada predicción se inserta al final de la ventana y se desplaza 1 paso
  - Métricas en escala original:
    - MAE, RMSE, R2, sMAPE
  - Reporte:
    - Métricas por time step (t+1, t+2, …)
    - Métricas globales (aplanando todos los horizontes)

- **Curvas de entrenamiento**:
  - RMSE train vs val (sobre datos escalados)
  - Guardadas en `reports/curvas_rmse.png`

---

## 🧠 ¿Qué significa “many-to-one autoregresivo”?

El modelo aprende a predecir **un paso adelante**:

- Entrada: `X` de forma `(B, seq_len, 1)`
- Salida: `y_hat` de forma `(B,)` (predice `t+1`)

Para obtener múltiples pasos futuros (por ejemplo `horizon=3`), se hace:

1) `ŷ(t+1) = model(X)`
2) Se desplaza la ventana y se agrega `ŷ(t+1)` al final
3) `ŷ(t+2) = model(X_desplazado)`
4) Repetir hasta `t+horizon`

Esto simula un escenario real donde el modelo debe apoyarse en sus propias predicciones para avanzar.

---

## 🗂️ Estructura del repositorio

```text
airline_passangers_many_to_one_autoregresivo
│   main.py
│   README.md
│   requerimientos.txt
│
├───config
├───data
│   ├───01_datos_raw
│   │       AirPassengers.csv
│   │
│   └───02_datos_procesados
├───models
│       best_model.pth
│
├───notebooks
├───reports
│       curvas_rmse.png
│
└───src
      data_loading.py
      evaluate_test.py
      model.py
      train.py 

```

---

## 📦 Requisitos

- Python 3.9+ (recomendado 3.10/3.11)
- Dependencias:
  - `torch`
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `matplotlib`

### Instalación rápida

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -U pip
pip install torch numpy pandas scikit-learn matplotlib
```

> Si tienes `requirements.txt`, puedes usar:
> `pip install -r requirements.txt`

---

## 📄 Dataset

El proyecto espera un CSV en:

```text
data/01_datos_raw/AirPassengers.csv
```

### Columnas esperadas (mínimas)

El `DataModule` detecta automáticamente (ignorando mayúsculas/minúsculas):

- `Month` (o `month`) → fecha/mes
- `Passengers` (o `passengers`) → variable objetivo

> El código ordena por `Month` y usa únicamente la columna `Passengers` como feature (n_features=1).

---

## 🚀 Cómo ejecutar

Desde la raíz del proyecto:

```bash
python main.py
```

Esto ejecuta:

1) Carga + split + escalado + ventanas + DataLoaders  
2) Entrenamiento del modelo LSTM  
3) Guardado de curvas en `reports/curvas_rmse.png`  
4) Evaluación autoregresiva multi-step en TEST (escala original) con reporte por consola

---

## ⚙️ Configuración principal (main.py)

Ajustes típicos:

### DataModule
- `seq_len`: longitud de la ventana de entrada
- `horizon`: número de pasos futuros a evaluar (autoregresivo)
- `batch_size`
- `use_log`: aplica `log1p` antes del escalado
- `data_path`

### Modelo
- `hidden_size`
- `num_layers`
- `dropout`
- `bidirectional`

### Entrenamiento
- `num_epochs`
- `learning_rate`
- `optimizer_name` (`"adam"` o `"sgd"`)
- `grad_clip`
- `weight_decay`
- `model_path`

---

## 🔁 Reproducibilidad

El proyecto fija semillas con `set_seed(seed=42)` y ajusta cuDNN para favorecer reproducibilidad.

> Aun así, la reproducibilidad total puede variar por hardware/driver/CUDA.

---

## 🧩 Módulos principales

- `src/data_loading.py`  
  `DataModule`: lectura → split → (log) → escalado → ventanas → DataLoaders

- `src/model.py`  
  `AirPasengersRegressor`: LSTM many-to-one para predecir un paso (t+1)

- `src/train.py`  
  `train_regression`: entrenamiento con AMP (si CUDA), clipping y mejor checkpoint por val RMSE

- `src/evaluate_test.py`  
  `Evaluator`: evaluación autoregresiva multi-step (t+1 … t+horizon) con métricas en escala original

---

## 🛡️ Licencia

Este proyecto puede licenciarse bajo MIT si así lo defines (opcional).  
Si existe un archivo `LICENSE`, este README se alinea con esa práctica.