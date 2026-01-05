import os
import cv2
from PyQt5.QtWidgets import (
    QWidget, QLabel, QPushButton, QPlainTextEdit,
    QFileDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QMessageBox, QDialog
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from datetime import datetime
from logic.controller import Controller


class Resnet_widget(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ResNet18")
        self.resize(1200, 900)

        self.controller = Controller(voc_root=None, device="cuda")
        self.current_img_path = ""
        self.weights_path = ""

        # left image
        self.img_label = QLabel("Image Preview")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(700, 500)
        self.img_label.setStyleSheet("border: 1px solid #999;")

        # right buttons
        box = QGroupBox("Q2 - ResNet18 CIFAR-10")
        lay = QVBoxLayout()

        self.btn_load_weights = QPushButton("Load best .pth")
        self.btn_21 = QPushButton("2.1 Load and Show Image")
        self.btn_22 = QPushButton("2.2 Show Model Structure")
        self.btn_23 = QPushButton("2.3 Show Acc and Loss")
        self.btn_24 = QPushButton("2.4 Inference")

        for b in [self.btn_load_weights, self.btn_21, self.btn_22, self.btn_23, self.btn_24]:
            b.setMinimumHeight(36)
            lay.addWidget(b)

        lay.addStretch(1)
        box.setLayout(lay)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Logs...")

        right = QVBoxLayout()
        right.addWidget(box)

        top = QHBoxLayout()
        top.addWidget(self.img_label, 3)
        top.addLayout(right, 1)

        root = QVBoxLayout()
        root.addLayout(top, 8)
        root.addWidget(self.log, 2)

        central = QWidget()
        central.setLayout(root)
        self.setLayout(root)

        # signals
        self.btn_21.clicked.connect(self.on_2_1_load_image)
        self.btn_22.clicked.connect(self.on_2_2_show_arch)
        self.btn_23.clicked.connect(self.on_2_3_show_curves)
        self.btn_load_weights.clicked.connect(self.on_load_weights)
        self.btn_24.clicked.connect(self.on_2_4_infer)

    def log_msg(self, s: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log.appendPlainText(f"[{ts}] {s}")

    def show_image(self, img_path: str):
        pix = QPixmap(img_path)
        if pix.isNull():
            QMessageBox.warning(self, "Error", f"Cannot open:\n{img_path}")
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

    def info(self, title, text):
        QMessageBox.information(self, title, text)

    def show_image_popup_from_bgr(self, img_bgr, title="Image"):
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(900, 600)

        lab = QLabel()
        lab.setAlignment(Qt.AlignCenter)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        lab.setPixmap(pix.scaled(dlg.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        layout = QVBoxLayout()
        layout.addWidget(lab)
        dlg.setLayout(layout)
        dlg.exec_()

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

    # --- 2.1 ---
    def on_2_1_load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select image", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if not path:
            return
        self.current_img_path = path
        self.show_image(path)
        self.log_msg(f"[2.1] Loaded image: {path}")

    # --- 2.2 ---
    def on_2_2_show_arch(self):
        arch = self.controller.show_ResNet18()
        self.show_text_popup("ResNet18 Architecture", arch)

    def on_2_3_show_curves(self):
        loss_path, acc_path = self.controller.get_curve_paths()
        if not os.path.isfile(loss_path) or not os.path.isfile(acc_path):
            self.info("No curves", f"Can't find:\n{loss_path}\n{acc_path}")
            return

        self.log_msg(f"[2.3] Show curves:\n- {loss_path}\n- {acc_path}")
        self.show_image_popup(loss_path, "Loss Curve")
        self.show_image_popup(acc_path, "Accuracy Curve")

    def on_load_weights(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select best weights (.pth)", "", "PyTorch Weights (*.pth)")
        if not path:
            return
        self.weights_path = path
        self.log_msg(f"[UI] Loaded weights: {path}")

    # --- 2.4 ---
    def on_2_4_infer(self):
        if not self.current_img_path:
            self.info("Need image", "Please load an image first (2.1).")
            return
        if not self.weights_path:
            self.info("Need weights", "Please load best .pth first.")
            return

        threshold = 0.5

        try:
            pred, prob, hist_bgr = self.controller.infer_and_make_hist(
                self.current_img_path,
                self.weights_path,
                threshold=threshold
            )

            self.log_msg(f"[2.4] pred={pred}, conf={prob:.4f}, thr={threshold}")
            self.info(
                "Inference Result",
                f"Pred: {pred}\nConf: {prob:.4f}\n(thr={threshold})"
            )

            self.show_image_popup_from_bgr(hist_bgr, "Probability Distribution (Histogram)")

        except Exception as e:
            self.info("2.4 failed", str(e))

