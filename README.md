# Vision Inference GUI (v1.0)

A lightweight **Computer Vision inference GUI** built with **PyQt5** and **PyTorch**, supporting multiple models in a unified desktop interface.

This project is designed for **model inference and visualization**, not for training from scratch.

---

## Features

- Desktop GUI built with PyQt5  
- Modular design for multiple CV models  
- Clean MVC-like structure (UI / logic / main)  
- Built-in visualization of inference results and curves  
- Easy to extend with new models  

### Supported Models (v1.0)

- **ResNet-18** (image classification)
- **Faster R-CNN** (object detection)

---

## Project Structure
```bash
App/
├── UI/ # GUI components (PyQt5 widgets)
│ ├── MainWindow.py
│ ├── fasterrcnn_widget.py
│ └── resnet_widget.py
├── logic/ # Model & controller logic
│ ├── controller.py
│ └── model.py
├── output/
│ └── plot/ # Saved inference plots (tracked)
├── main.py # Application entry point
├── requirements.txt
└── .gitignore
```

Model weights (*.pth) are **not included** in this repository.

## Getting Started

### 1 Environment Setup
- Matplotlib == 3.10.8
- pyqt5 == 5.15.11
- Torch == 2.5.1
- Torchvision == 0.20.1
- Torchsummary == 1.5.1
- opencv-python == 4.12.0.88
- numpy == 2.2.6
- pillow == 12.0.0


```bash
pip install -r requirements.txt
```


### 2 Prepare Model Weights
- Model weights are not provided in this repository.
- You should train the models separately and place the weight files under:
```bash
output/weights/
├── resnet18_best_val_acc.pth
└── fasterrcnn_weights.pth
```

### 3 Run the Application

```bash
python main.py
```

## Design Philosophy
- Inference-oriented: focus on usability and visualization
- Separation of concerns:
    - UI logic ≠ model logic
    - Easy to maintain and extend
- Educational & demonstrative:
    - Suitable for coursework, demos, and portfolio projects

## Versioning
- v1.0 – Initial stable release
    - Multi-tab GUI
    - ResNet-18 & Faster R-CNN inference
    - Clean project structure (no large files in repo)

## Author
- Wen Bo-Hao
- Computer Vision / Deep Learning