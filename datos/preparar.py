import os
import shutil
import random

# Parámetros
VAL_RATIO = 0.2  # 20% para validación
random.seed(42)

# Directorios (este script está en ...\modelo_clasificacion_basura\datos)
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ORIG_DIR   = os.path.join(BASE_DIR, "originales")
OUT_DIR    = os.path.join(BASE_DIR, "preparados")
TRAIN_DIR  = os.path.join(OUT_DIR, "train")
VAL_DIR    = os.path.join(OUT_DIR, "val")

# 1) Crear carpetas de salida
for d in (TRAIN_DIR, VAL_DIR):
    os.makedirs(d, exist_ok=True)

# 2) Para cada clase en 'originales'
for clase in os.listdir(ORIG_DIR):
    src_clase = os.path.join(ORIG_DIR, clase)
    if not os.path.isdir(src_clase):
        continue

    # Crear subcarpetas por clase en train/val
    os.makedirs(os.path.join(TRAIN_DIR, clase), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, clase),   exist_ok=True)

    # Listar imágenes
    archivos = [
        f for f in os.listdir(src_clase)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    random.shuffle(archivos)
    n_val = int(len(archivos) * VAL_RATIO)

    # Copiar a train o val
    for i, nombre in enumerate(archivos):
        src_path = os.path.join(src_clase, nombre)
        if i < n_val:
            dst_path = os.path.join(VAL_DIR, clase, nombre)
        else:
            dst_path = os.path.join(TRAIN_DIR, clase, nombre)
        shutil.copy2(src_path, dst_path)

# 3) Resultados
n_train = sum(len(f) for _, _, f in os.walk(TRAIN_DIR))
n_val   = sum(len(f) for _, _, f in os.walk(VAL_DIR))
print(f"✔ Split completado: {n_train} imágenes en train, {n_val} en val.")