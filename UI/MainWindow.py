import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QTabWidget
from UI.fasterrcnn_widget import Faster_widget
from UI.resnet_widget import Resnet_widget

class MainApp(QMainWindow):
    def __init__(self,):
        super().__init__()
        self.setWindowTitle("CV GUI")
        self.resize(1300,900)

        tabs = QTabWidget()
        tabs.addTab(Faster_widget(), "Faster R-CNN")
        tabs.addTab(Resnet_widget(), "ResNet18")

        self.setCentralWidget(tabs)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainApp()
    w.show()
    sys.exit(app.exec_())