import sys
import pathlib
from PyQt6 import QtWidgets, QtGui, QtCore
import cv2
from ultralytics import YOLO

# --------------------- Localizar recursos ---------------------
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
MODEL_PT = next((p / 'modelo' / 'entrenado' / 'modelo_entrenado.pt' for p in [SCRIPT_DIR, *SCRIPT_DIR.parents] if (p / 'modelo' / 'entrenado' / 'modelo_entrenado.pt').is_file()), None)
if not MODEL_PT:
    sys.exit('Falta modelo_entrenado.pt en el árbol de proyecto')

CLASSES = ['CARTÓN', 'METAL', 'PAPEL', 'PLÁSTICO', 'VIDRIO']
model = YOLO(str(MODEL_PT))

# --------------------- Ventana principal ----------------------
class WebcamClasificador(QtWidgets.QWidget):
    def __init__(self, placeholder_pix):
        super().__init__()
        self.setWindowTitle('Clasificador de residuos — Webcam')
        self.resize(800, 650)
        self.setStyleSheet('background-color: white;')

        self.placeholder = placeholder_pix
        self.image_label = QtWidgets.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        self.image_label.setPixmap(self.placeholder)

        self.info_label = QtWidgets.QLabel('Activa la webcam…', alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        self.info_label.setStyleSheet('font-size: 20px; font-weight: bold; color: #003366; background-color: white;')

        # Botones
        self.btn_cam = QtWidgets.QPushButton('Iniciar Webcam')
        self.btn_cam.setStyleSheet('''
            QPushButton {background-color:#007ACC;color:white;padding:8px 16px;border:none;border-radius:6px;font-size:14px;}
            QPushButton:hover {background-color:#005999;}
        ''')
        self.btn_cam.clicked.connect(self.toggle_cam)

        self.btn_capture = QtWidgets.QPushButton('Tomar foto')
        self.btn_capture.setEnabled(False)
        self.btn_capture.setStyleSheet('''
            QPushButton {background-color:#28a745;color:white;padding:8px 16px;border:none;border-radius:6px;font-size:14px;}
            QPushButton:hover {background-color:#1e7e34;}
        ''')
        self.btn_capture.clicked.connect(self.capture_photo)

        hbox = QtWidgets.QHBoxLayout()
        hbox.addWidget(self.btn_cam)
        hbox.addWidget(self.btn_capture)

        vbox = QtWidgets.QVBoxLayout(self)
        vbox.addWidget(self.image_label, stretch=1)
        vbox.addWidget(self.info_label)
        vbox.addLayout(hbox)

        # Webcam vars
        self.cap = None
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.current_frame = None
        self.frozen = False  # indica si la imagen está congelada

    # ---------- Iniciar / Detener webcam ----------
    def toggle_cam(self):
        if self.cap is None:  # Iniciar
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                QtWidgets.QMessageBox.critical(self, 'Error', 'No se pudo abrir la webcam.')
                self.cap = None
                return
            self.btn_cam.setText('Detener Webcam')
            self.btn_capture.setEnabled(True)
            self.frozen = False
            self.timer.start(30)
        else:  # Detener y reset
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.btn_cam.setText('Iniciar Webcam')
            self.btn_capture.setEnabled(False)
            self.image_label.setPixmap(self.placeholder)
            self.info_label.setText('Activa la webcam…')

    # ---------- Mostrar frame con inferencia dinámica ----------
    def next_frame(self):
        if self.frozen:
            return  # no actualizar si se tomó foto
        ret, frame = self.cap.read()
        if not ret:
            return
        self.current_frame = frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = model(rgb, verbose=False)[0]
        idx = int(res.probs.top1)
        conf = float(res.probs.top1conf)
        self.info_label.setText(f"{CLASSES[idx].upper()}  ({conf*100:.1f} %)")

        h, w, _ = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, 3*w, QtGui.QImage.Format.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(760, 540, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        self.image_label.setPixmap(pix)

    # ---------- Capturar y congelar ----------
    def capture_photo(self):
        if self.cap is None or self.current_frame is None:
            return
        self.frozen = True  # detiene actualizaciones en next_frame
        rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        res = model(rgb, verbose=False)[0]
        idx = int(res.probs.top1)
        conf = float(res.probs.top1conf)
        self.info_label.setText(f"{CLASSES[idx].upper()}  ({conf*100:.1f} %)")
        h, w, _ = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, 3*w, QtGui.QImage.Format.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(760, 540, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        self.image_label.setPixmap(pix)


# --------------------- Main ----------------------
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)

    # Crear placeholder neutro (sin logos)
    placeholder_pix = QtGui.QPixmap(300, 300)
    placeholder_pix.fill(QtGui.QColor('white'))
    p = QtGui.QPainter(placeholder_pix)
    p.setPen(QtGui.QColor('#333333'))
    # Fuente ligeramente más pequeña y texto con ajuste de línea
    p.setFont(QtGui.QFont('Arial', 12))
    instr = 'Presiona "Iniciar Webcam" para comenzar\nPulsa "Tomar foto" para congelar el frame'
    # Ajustar rect con margen para evitar que el texto quede pegado al borde
    r = placeholder_pix.rect().adjusted(12, 12, -12, -12)
    flags = QtCore.Qt.AlignmentFlag.AlignCenter | QtCore.Qt.TextFlag.TextWordWrap
    p.drawText(r, flags, instr)
    p.end()

    win = WebcamClasificador(placeholder_pix)
    win.show()

    sys.exit(app.exec())