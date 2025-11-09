import os
import sys
import shutil
from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------
# 0. Rutas y verificación
# ------------------------------
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.dirname(SCRIPT_DIR)

DATASET_DIR   = os.path.join(PROJECT_ROOT, "datos", "preparados")
TRAIN_DIR     = os.path.join(DATASET_DIR, "train")
VAL_DIR       = os.path.join(DATASET_DIR, "val")
PRETRAIN_PT   = os.path.join(PROJECT_ROOT, "pesos", "yolov8n-cls.pt")
ENTRENADO_DIR = os.path.join(SCRIPT_DIR, "entrenado")
METRICAS_DIR  = os.path.join(SCRIPT_DIR, "metricas")
BEST_MODEL_PT = os.path.join(ENTRENADO_DIR, "modelo_entrenado.pt")
METRICAS_TXT  = os.path.join(METRICAS_DIR, "metricas.txt")
CMAT_PNG      = os.path.join(METRICAS_DIR, "confusion_matrix.png")

os.makedirs(ENTRENADO_DIR, exist_ok=True)
os.makedirs(METRICAS_DIR, exist_ok=True)

print("[0] Verificando dataset y pesos …")
if not (os.path.isdir(TRAIN_DIR) and os.path.isdir(VAL_DIR)):
    sys.exit("ERROR: Ejecuta preparar.py antes para tener train/ y val/.")
if not os.path.isfile(PRETRAIN_PT):
    sys.exit(f"ERROR: Falta {PRETRAIN_PT}")
print("✔ Verificación OK\n")

# Lista de clases a partir de carpetas
class_names = sorted(os.listdir(TRAIN_DIR))
print(f"Clases detectadas: {class_names}\n")

# ------------------------------
# 1. Hiperparámetros
# ------------------------------
EPOCHS, BATCH_SIZE, IMG_SIZE, LR = 25, 32, 224, 1e-3

# ------------------------------
# 2. Cargar y entrenar modelo
# ------------------------------
print(f"[1] Cargando pesos base → {PRETRAIN_PT}")
model = YOLO(PRETRAIN_PT)
print(f"[2] Entrenando (epochs={EPOCHS}, batch={BATCH_SIZE}) …\n")
results = model.train(
    data=DATASET_DIR,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    lr0=LR,
    name="basura_cls_run"
)
print("✔ Entrenamiento finalizado\n")

# ------------------------------
# 3. Copiar mejor peso
# ------------------------------
run_dir = Path(results.save_dir)
best_pt = run_dir / "weights" / "best.pt"
shutil.copy(best_pt if best_pt.exists() else run_dir/"weights"/"last.pt", BEST_MODEL_PT)
print(f"[3] Modelo copiado → {BEST_MODEL_PT}\n")

# ------------------------------
# 4. Evaluación manual con predict()
# ------------------------------
print("[4] Evaluando sobre conjunto de validación …")
model = YOLO(BEST_MODEL_PT)

# Generamos patrón de búsqueda que abarque todas las imágenes en subcarpetas
val_pattern = str(Path(VAL_DIR) / "*" / "*.*")  # e.g. .../val/*/*.jpg

targets, preds = [], []
for r in model.predict(val_pattern, imgsz=IMG_SIZE, batch=BATCH_SIZE, stream=True, verbose=False):
    pred_cls = int(r.probs.top1)  # clase predicha
    true_cls_name = Path(r.path).parent.name  # carpeta padre = etiqueta real
    true_cls = class_names.index(true_cls_name)
    targets.append(true_cls)
    preds.append(pred_cls)
print("✔ Evaluación completada")

# ------------------------------
# 5. Reporte de métricas y guardado
# ------------------------------ Reporte de métricas y guardado
# ------------------------------
report = classification_report(targets, preds, target_names=class_names)
print(report)
with open(METRICAS_TXT, "w", encoding="utf-8") as f:
    f.write(report)
print(f"[5] Reporte guardado → {METRICAS_TXT}")

# ------------------------------
# 6. Matriz de confusión
# ------------------------------
cm = confusion_matrix(targets, preds)
import seaborn as sns
plt.figure(figsize=(6,6))
plt.title("Matriz de Confusión")
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicción")
plt.ylabel("Verdadero")
plt.tight_layout()
plt.savefig(CMAT_PNG)
print(f"[6] Matriz de confusión guardada → {CMAT_PNG}")

print("\nProceso COMPLETO. ¡Modelo y métricas listos para usarse!")
