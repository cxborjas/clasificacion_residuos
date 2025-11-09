import sys
import pathlib
from PyQt6 import QtWidgets, QtGui, QtCore
import cv2
from ultralytics import YOLO

"""
GUI: app_escritorio.py (v2.4)
-----------------------------
• Splash 5 s con logo y textos.
• Fondo blanco y botón visible.
• **Texto de predicción más grande y en azul oscuro** para que destaque.
"""

# ----------------------- Buscar recursos -----------------------
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
MODEL_PT = next((p / 'modelo' / 'entrenado' / 'modelo_entrenado.pt' for p in [SCRIPT_DIR, *SCRIPT_DIR.parents] if (p / 'modelo' / 'entrenado' / 'modelo_entrenado.pt').is_file()), None)
if not MODEL_PT:
    sys.exit('Falta modelo_entrenado.pt en el árbol de proyecto')

# ----------------------- Modelo YOLO ---------------------------
CLASSES = ['CARTÓN', 'METAL', 'PAPEL', 'PLÁSTICO', 'VIDRIO']
model = YOLO(str(MODEL_PT))

# ----------------------- Ventana principal ---------------------
class ClasificadorBasura(QtWidgets.QWidget):
    def __init__(self, placeholder_pix):
        super().__init__()
        self.setWindowTitle('Clasificador de residuos')
        self.resize(720, 600)
        self.setStyleSheet('background-color: white;')

        # Imagen / placeholder
        self.image_label = QtWidgets.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        self.image_label.setPixmap(placeholder_pix)
        self.image_label.setStyleSheet('background-color: white;')

        # Texto de predicción (más grande y azul)
        self.info_label = QtWidgets.QLabel('Selecciona una imagen…', alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        self.info_label.setStyleSheet('font-size: 20px; font-weight: bold; color: #003366; background-color: white;')

        # Botón
        btn_open = QtWidgets.QPushButton('Abrir imagen')
        btn_open.setStyleSheet('''
            QPushButton {background-color:#007ACC;color:white;padding:8px 16px;border:none;border-radius:6px;font-size:14px;}
            QPushButton:hover {background-color:#005999;}
        ''')
        btn_open.clicked.connect(self.open_image)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.image_label, stretch=1)
        layout.addWidget(self.info_label)
        layout.addWidget(btn_open)

    # ---------- Abrir archivo ----------
    def open_image(self):
        file, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Selecciona imagen', '', 'Imágenes (*.png *.jpg *.jpeg *.bmp)')
        if file:
            self.classify_image(file)

    # ---------- Clasificar ----------
    def classify_image(self, path):
        bgr = cv2.imread(path)
        if bgr is None:
            QtWidgets.QMessageBox.critical(self, 'Error', 'No se pudo leer la imagen.')
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = model(rgb, verbose=False)[0]
        idx = int(res.probs.top1)
        conf = float(res.probs.top1conf)
        self.info_label.setText(f"{CLASSES[idx].upper()}  ({conf*100:.1f} %)")

        h, w, _ = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, 3*w, QtGui.QImage.Format.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(680, 480, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        self.image_label.setPixmap(pix)

# Splash removed: no logo-based splash used. The app shows the main window directly.

# ----------------------- Main ----------------------------------
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)

    # Crear placeholder neutro con instrucciones en lugar de logo
    placeholder_pix = QtGui.QPixmap(360, 240)
    placeholder_pix.fill(QtGui.QColor('white'))
    p = QtGui.QPainter(placeholder_pix)
    p.setPen(QtGui.QColor('#333333'))
    p.setFont(QtGui.QFont('Arial', 12))
    instr = 'Pulse "Abrir imagen" para seleccionar una foto\nEl sistema mostrará la predicción de categoría'
    r = placeholder_pix.rect().adjusted(10, 10, -10, -10)
    flags = QtCore.Qt.AlignmentFlag.AlignCenter | QtCore.Qt.TextFlag.TextWordWrap
    p.drawText(r, flags, instr)
    p.end()

    win = ClasificadorBasura(placeholder_pix)
    win.show()

    sys.exit(app.exec())
