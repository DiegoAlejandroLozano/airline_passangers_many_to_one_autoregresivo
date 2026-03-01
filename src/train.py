# src/train.py

import math
from pathlib import Path
from typing  import Dict, List, Tuple, Optional

import torch
import torch.nn       as nn
import torch.optim    as optim
from torch.utils.data import DataLoader

@torch.no_grad()
def _eval_epoch(
    model     :nn.Module, 
    dl_val    :DataLoader, 
    device    :str, 
    fn_perdida :nn.Module
) -> Tuple[float, float]:
    """
    Evalúa el modelo durante una época sobre un DataLoader (validación o prueba) y retorna MSE y RMSE.

    ### Funcionalidad:
    - Coloca el modelo en modo evaluación (`model.eval()`).
    - Desactiva el cálculo de gradientes (`@torch.no_grad()`), reduciendo memoria y acelerando la evaluación.
    - Itera sobre todos los batches del `dl_val`:
        - Mueve `X` y `y` al dispositivo indicado.
        - Ejecuta el forward con AMP (`autocast`) únicamente si el dispositivo es CUDA.
        - Calcula la pérdida (MSE) por batch y acumula el total ponderado por `batch_size`.
    - Calcula el **MSE promedio** del conjunto evaluado y su **RMSE** correspondiente.

    ### Parámetros:
    - **model** (*nn.Module*): Modelo PyTorch a evaluar.
    - **dl_val** (*DataLoader*): DataLoader de validación o prueba.
    - **device** (*str*): Dispositivo de ejecución ("cpu" o "cuda").
    - **fn_perdida** (*nn.Module*): Función de pérdida usada para evaluación (típicamente `nn.MSELoss()`).

    ### Retorno:
    - (*Tuple[float, float]*): Tupla con:
        - **mse** (*float*): Error cuadrático medio promedio del conjunto.
        - **rmse** (*float*): Raíz cuadrada del MSE.

    ### Excepciones:
    - **RuntimeError**: Si hay errores de forma entre `y_pred` y `y`, o incompatibilidades CPU/CUDA.
    - **TypeError**: Si `device` no es válido para `torch.device` o si `dl_val` no entrega pares (X, y).

    ### Notas:
    - Se usa un promedio ponderado por batch (`loss.item() * batch_size`) para obtener un MSE correcto
      incluso si el último batch es más pequeño.
    - AMP se activa solo cuando `device.type == "cuda"`.
    """
    device   = torch.device(device=device)
    use_cuda = (device.type=="cuda")
    model.eval()
    loss_sum, count = 0.0, 0
    for X, y in dl_val:
        X, y      = X.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
        with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
            y_pred    = model(X)
        loss      = fn_perdida(y_pred, y)
        bs        = X.size(0)
        loss_sum += loss.item() * bs
        count    += bs
    mse  = loss_sum / max(1, count)
    rmse = math.sqrt(mse)
    return mse, rmse
    
def train_regression(
    model         :nn.Module,
    train_dl      :DataLoader,
    val_dl        :DataLoader,
    num_epochs    :int   = 50,
    learning_rate :float = 1e-3,
    device        :str   = "cpu",
    print_every   :int   = 1,
    model_path    :str   = "models/best_model.pth",
    *,
    grad_clip      : Optional[float] = 1.0,
    optimizer_name : str             = "adam",
    weight_decay   : float           = 0.0
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Entrena un modelo de regresión many-to-one (horizon=1) con validación por época y mejor checkpoint.

    ### Descripción:
    Esta función entrena un modelo que predice un paso adelante (t+1) a partir de una ventana
    de longitud `seq_len`. Aunque el proyecto evalúa posteriormente de forma **autoregresiva** con
    un horizonte mayor (t+1 ... t+horizon), el entrenamiento aquí es estrictamente **one-step**.

    ### Funcionalidad:
    - Configura el dispositivo (CPU/CUDA).
    - Activa AMP (precisión mixta) automáticamente si `device` es CUDA:
        - `torch.amp.autocast` para forward/loss
        - `torch.amp.GradScaler` para estabilidad numérica
    - Usa `nn.MSELoss()` como función de pérdida.
    - Selecciona optimizador:
        - Adam (por defecto)
        - SGD (si `optimizer_name="sgd"`)
    - Entrena por `num_epochs`:
        - forward + loss en AMP
        - backward escalado con GradScaler
        - (opcional) gradient clipping (`clip_grad_norm_`)
        - step del optimizador con GradScaler
    - Evalúa en cada época usando `_eval_epoch`.
    - Guarda el mejor modelo según **menor RMSE de validación** en `model_path`.
    - Retorna el modelo con el mejor estado y un histórico de métricas.

    ### Parámetros:
    - **model** (*nn.Module*): Modelo a entrenar.
    - **train_dl** (*DataLoader*): DataLoader de entrenamiento.
    - **val_dl** (*DataLoader*): DataLoader de validación.
    - **num_epochs** (*int*): Número de épocas.
    - **learning_rate** (*float*): Tasa de aprendizaje.
    - **device** (*str*): "cpu" o "cuda".
    - **print_every** (*int*): Frecuencia para imprimir métricas.
    - **model_path** (*str*): Ruta de guardado del checkpoint del mejor modelo.

    ### Parámetros keyword-only:
    - **grad_clip** (*Optional[float]*): Máximo `max_norm` para clipping.
        - Si `None`, no se aplica clipping.
    - **optimizer_name** (*str*): `"adam"` o `"sgd"`.
    - **weight_decay** (*float*): Regularización L2 (weight decay) del optimizador.

    ### Retorno:
    - (*Tuple[nn.Module, Dict[str, List[float]]]*): (model, historia)
        - **model**: modelo con el mejor estado (menor val RMSE).
        - **historia** (*dict*): métricas por época:
            - `"train_mse"`, `"train_rmse"`, `"val_mse"`, `"val_rmse"`

    ### Excepciones:
    - **RuntimeError**: Errores en forward/backward (formas, AMP, CUDA, etc.).
    - **OSError / IOError**: Fallos al crear directorios o guardar el modelo.
    - **ValueError**: Configuraciones inválidas (por ejemplo device).

    ### Notas técnicas:
    - AMP se activa solo cuando `device.type == "cuda"`.
    - El checkpoint guardado contiene `state_dict` en CPU para portabilidad.
    """
    device     = torch.device(device=device)
    use_cuda   = (device.type=="cuda")
    scaler     = torch.amp.GradScaler("cuda", enabled=use_cuda)
    fn_perdida = nn.MSELoss()
    
    model.to(device) 
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)       

    if optimizer_name.lower == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    historia                  = {"train_mse":[], "train_rmse":[], "val_mse":[], "val_rmse":[]}
    best_val_rmse, best_state = float("inf"), None

    for epoch in range(1, num_epochs+1):

        # === Train ===
        model.train()
        loss_sum, count = 0.0, 0

        for X, y in train_dl:
            X, y = X.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
                y_pred = model(X)
                loss   = fn_perdida(y_pred, y)
            scaler.scale(loss).backward()

            if grad_clip is not None:
                scaler.unscale_(optimizer=optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            scaler.step(optimizer=optimizer)
            scaler.update()

            bs = X.size(0)
            loss_sum += loss.item() * bs
            count    += bs

        train_mse  = loss_sum / max(1, count)
        train_rmse = math.sqrt(train_mse)

        # === Val ===
        val_mse, val_rmse = _eval_epoch(
            model      = model,
            dl_val     = val_dl,
            device     = device,
            fn_perdida = fn_perdida
        )

        historia["train_mse"].append(train_mse)
        historia["train_rmse"].append(train_rmse)
        historia["val_mse"].append(val_mse)
        historia["val_rmse"].append(val_rmse)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state    = {k:v.detach().cpu() for k,v in model.state_dict().items()}
            torch.save(best_state, model_path)

        if (epoch % print_every == 0) or epoch in (1, num_epochs):
            print(
                f"Ep {epoch:03d}/{num_epochs:03d} | "
                f"Train RMSE={train_rmse:.4f} | Val RMSE={val_rmse:.4f}"
            )
    
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, historia