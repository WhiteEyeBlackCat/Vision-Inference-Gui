import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QWidget,
    QLabel, QPushButton, QPlainTextEdit, QDialog,
    QFileDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QMessageBox
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from datetime import datetime
from logic.controller import Controller



class Faster_widget(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Faster RCNN")
        self.resize(1200, 900)

        self.controller = Controller(voc_root=None, device="cuda")
        self.current_img_path = ""
        self.weights_path = None
        self.voc_root = None

        # ===== Left: Image view =====
        self.img_label = QLabel("Image Preview")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(700,500)
        self.img_label.setStyleSheet("border: 1px solid #999;")

        # ===== Right: Buttons =====
        btn_box = QGroupBox("Faster R-CNN")
        btn_layout = QVBoxLayout()

        self.btn_load_img = QPushButton("Load Image")
        self.btn_11 = QPushButton("1.1 Show architecture")
        self.btn_12 = QPushButton("1.2 Show Training Loss")
        self.btn_13 = QPushButton("1.3 Inference")

        self.btn_load_weights = QPushButton("Load .pth")
        self.btn_set_voc = QPushButton("Set VOC root")


        for b in [self.btn_load_img, self.btn_load_weights, self.btn_set_voc, self.btn_11, self.btn_12, self.btn_13]:
            b.setMinimumHeight(36)
            btn_layout.addWidget(b)

        btn_layout.addStretch(1)
        btn_box.setLayout(btn_layout)

        # ===== Bottom: Log =====
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Logs...")

        # ===== Layout =====
        right = QVBoxLayout()
        right.addWidget(btn_box)

        top = QHBoxLayout()
        top.addWidget(self.img_label, 3)
        top.addLayout(right, 1)

        root = QVBoxLayout()
        root.addLayout(top, 8)
        root.addWidget(self.log, 2)

        central = QWidget()
        central.setLayout(root)
        layout = root
        self.setLayout(layout)

        # ===== Signals =====
        self.btn_load_img.clicked.connect(self.on_load_image)
        self.btn_load_weights.clicked.connect(self.on_load_weights)
        self.btn_set_voc.clicked.connect(self.on_set_voc_root)

        self.btn_11.clicked.connect(self.on_q1_1_show_arch)
        self.btn_12.clicked.connect(self.on_q1_2_show_loss)
        self.btn_13.clicked.connect(self.on_q1_3_infer)


    # ---------- helpers ----------
    def log_msg(self, s: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log.appendPlainText(f"[{ts}] {s}")

    def show_image(self, img_path: str):
        pix = QPixmap(img_path)
        if pix.isNull():
            QMessageBox.warning(self, "Error", f"Cannot open image:\n{img_path}")
            return
        pix = pix.scaled(self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.img_label.setPixmap(pix)

    def show_image_popup(self, img_path: str, title="Image"):
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(900, 600)

        lab = QLabel()
        lab.setAlignment(Qt.AlignCenter)

        pix = QPixmap(img_path)
        if pix.isNull():
            QMessageBox.warning(self, "Error", f"Cannot open image:\n{img_path}")
            return

        lab.setPixmap(pix.scaled(dlg.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        layout = QVBoxLayout()
        layout.addWidget(lab)
        dlg.setLayout(layout)
        dlg.exec_()


    # ---------- UI callbacks ----------
    def on_load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select image", "", "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        if not path:
            return
        self.current_img_path = path
        self.show_image(path)
        self.log_msg(f"[UI] Loaded image: {path}")

    def on_load_weights(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Faster R-CNN weights (.pth)", "", "PyTorch Weights (*.pth)"
        )
        if not path:
            return
        
        self.controller.set_weights(path)
        self.weights_path = path
        self.log_msg(f"[UI] Loaded weights: {path}")


    def on_set_voc_root(self):
        path = QFileDialog.getExistingDirectory(self, "Select VOC root folder")
        if not path:
            return
        
        self.voc_root = path
        self.controller.core_f.root = path
        self.log_msg(f"[UI] VOC root set: {path}")

    def show_image_from_bgr(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w

        qimg = QImage(
            img_rgb.data,
            w,
            h,
            bytes_per_line,
            QImage.Format_RGB888
        )

        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(
            self.img_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.img_label.setPixmap(pix)

    def show_text_popup(self, title: str, text: str):
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(900, 650)

        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setLineWrapMode(QPlainTextEdit.NoWrap)
        box.setStyleSheet("""
            font-family: Consolas;
            font-size: 12pt;
            background: white;
            color: black;
        """)
        box.setPlainText(text)

        layout = QVBoxLayout()
        layout.addWidget(box)
        dlg.setLayout(layout)
        dlg.exec_()


    # Q1.1
    def on_q1_1_show_arch(self):
        arch = self.controller.show_FasterRCNN()
        self.show_text_popup("Faster R-CNN Architecture", arch)

    # Q1.2
    def on_q1_2_show_loss(self):
        plot_path = self.controller.ensure_loss_plot(out_dir="./output/plot/FasterRCNN")

        if plot_path is None:
            QMessageBox.information(self, "No loss plot", "Please train the model first.")
            return

        self.log_msg(f"[Q1.2] Show existing loss plot: {plot_path}")
        self.show_image_popup(plot_path, title="Q1.2 Training Loss")

    # Q1.3
    def on_q1_3_infer(self):
        if not self.current_img_path:
            QMessageBox.information(self, "Need image", "Please load an image first.")
            return

        if self.controller.core_f.model is None:
            QMessageBox.information(self, "Need weights", "Please load .pth first.")
            return

        try:
            vis_bgr, n = self.controller.infer_and_visualize(
                self.current_img_path,
                score_thr=0.5
            )

            self.show_image_from_bgr(vis_bgr)

            self.log_msg(f"[Q1.3] Done. kept={n}")

        except Exception as e:
            QMessageBox.warning(self, "Q1.3 failed", str(e))
            self.log_msg(f"[ERR] Q1.3 failed: {e}")



if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Faster_widget()
    w.show()
    sys.exit(app.exec_())