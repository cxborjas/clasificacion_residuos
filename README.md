# Evaluación experimental de un modelo YOLOv8 para la clasificación automatizada de residuos sólidos

Experimental Evaluation of a YOLOv8 Model for Automated Solid Waste Classification Using Computer Vision

Descripción
-----------
Repositorio con el código, modelos y recursos utilizados en una evaluación experimental de un modelo YOLOv8 para la clasificación automática de residuos sólidos (cartón, metal, papel, plástico, vidrio) mediante visión por computador.

Contenido principal
------------------
- `app_seleccion.py`  — aplicación de escritorio (PyQt6) para seleccionar imágenes y clasificarlas.
- `app_webcam.py`     — aplicación de escritorio (PyQt6 + OpenCV) para capturar desde webcam y clasificar en tiempo real.
- `datos/`            — datos originales y preparados (train / val).
  - `originales/`     — imágenes originales organizadas por clase.
  - `preparados/`     — dataset preparado para entrenamiento y validación.
- `modelo/`           — scripts de entrenamiento y modelos exportados.
  - `entrenamiento.py`
  - `entrenado/modelo_entrenado.pt`
- `pesos/`            — pesos y recursos (incluye `yolov8n-cls.pt`).
- `web_seleccion/`    — página web estática que carga `modelo/modelo_entrenado.onnx` para clasificar imágenes subidas.
- `web_webcam/`       — página web estática que usa la webcam y carga `modelo/modelo_entrenado.onnx`.
- `runs/`             — salidas de ejecuciones (ej. `classify/basura_cls_run/`).
- `contador.py`       — script para contar archivos y carpetas dentro de `datos/preparados`.
- `requisitos.txt`    — lista de dependencias Python usadas (pip).
- `arbol_proyecto.txt`— listado recursivo del árbol de proyecto.

Requisitos
----------
- Python 3.10+ recomendado. En el repo se usó una virtualenv en `.venv/`.
- Instalar dependencias desde `requisitos.txt` (recomendado dentro de un virtualenv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requisitos.txt
```

Uso rápido
----------

1) Web UI (local)

- Para que las páginas en `web_seleccion/` y `web_webcam/` puedan cargar el modelo ONNX correctamente debe servirlas por HTTP (no abrir `file://`). Desde la raíz del repo o desde la carpeta correspondiente use:

```bash
# desde la raíz del repo
cd web_seleccion
python3 -m http.server 8000
# luego abrir http://localhost:8000 en el navegador

cd ../web_webcam
python3 -m http.server 8001
# abrir http://localhost:8001
```

Las páginas ya incluyen diagnósticos básicos para detectar problemas de carga (404/CORS). Si ve errores, revise la consola del navegador.

2) Aplicaciones de escritorio

- Active el virtualenv y ejecute cualquiera de las aplicaciones:

```bash
source .venv/bin/activate
python app_seleccion.py
python app_webcam.py
```

3) Contador de archivos

```bash
python contador.py --root datos/preparados
```

Modelo ONNX
-----------
- Los artefactos ONNX usados por las páginas web están en:
  - `web_seleccion/modelo/modelo_entrenado.onnx`
  - `web_webcam/modelo/modelo_entrenado.onnx`

Notas sobre Git / subida a repositorio remoto
-------------------------------------------
- El repositorio actualmente está en local. Para subirlo a GitHub u otro remoto:
  - configure `git config --global user.name` y `user.email` (ya configurado parcialmente)
  - inicialice el repo (`git init`), cree `.gitignore`, haga `git add .` y `git commit -m "inicial"`
  - cree un repositorio remoto en GitHub y añada el remote (`git remote add origin <url>`)
  - use SSH (añadiendo la clave pública a GitHub) o HTTPS con un token personal para `git push`.

Consideraciones
---------------
- Las páginas web no funcionarán correctamente si se abren con `file://`; deben servirse por HTTP.
- Se han eliminado referencias personales e institucionales de los archivos principales.
- Si necesita ayuda para generar una clave SSH, añadir el remote o hacer el primer push, puedo guiar los pasos o ejecutar los comandos no interactivos en su entorno local con su confirmación.

Licencia y créditos
-------------------
- Este README no incluye materiales con derechos de terceros. Añada una licencia (`LICENSE`) según sus necesidades (por ejemplo MIT o CC-BY).

Contacto
-------
- Si necesita que adapte o amplíe instrucciones (más comandos, ejemplos de uso, o un apartado de entrenamiento), dígame qué parte quiere que documente y lo añado.

---

Archivo generado automáticamente: `README.md` — versión corta y práctica para poner en la raíz del proyecto.
