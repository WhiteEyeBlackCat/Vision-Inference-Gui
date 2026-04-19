# Vision Inference GUI

A lightweight computer vision inference GUI built with **PyQt5** and **PyTorch**, supporting multiple models in one desktop application.

This project focuses on **inference and visualization** rather than end-to-end training.

## Features

- Desktop GUI built with PyQt5
- Modular structure for multiple CV models
- Clear separation between UI and logic
- Built-in result visualization and curve display
- Easy to extend with additional models

## Supported Models

- **ResNet-18** for image classification
- **Faster R-CNN** for object detection

## GUI Demo

### Main Window
![Main Window](https://github.com/user-attachments/assets/480cf43a-b37f-4037-99dc-bd4a61914211)

### Load image
![Faster R-CNN Demo](https://github.com/user-attachments/assets/54eb909e-564a-47ee-a270-37ba9ebff2e9)

### Press "Show architecture"
![ResNet-18 Demo](https://github.com/user-attachments/assets/0ee0aae2-9db5-41fa-8443-a1992834f208)

### Press "Show Training Loss"
![ResNet-18 Demo](https://github.com/user-attachments/assets/2cc1b9fa-1a98-4d1b-9ad4-5fb3a48eaf64)

### Press "Inference"
![ResNet-18 Demo](https://github.com/user-attachments/assets/a75c83a6-223a-4877-8b85-2b95ce6d0d51)
```

## Project Structure

```text
Vision-Inference-Gui/
  UI/
    MainWindow.py
    fasterrcnn_widget.py
    resnet_widget.py
  logic/
    controller.py
    model.py
  output/
    plot/
  main.py
  requirements.txt
  .gitignore
```

Model weights (`*.pth`) are **not included** in this repository.

## Getting Started

### 1. Environment Setup

- `matplotlib==3.10.8`
- `pyqt5==5.15.11`
- `torch==2.5.1`
- `torchvision==0.20.1`
- `torchsummary==1.5.1`
- `opencv-python==4.12.0.88`
- `numpy==2.2.6`
- `pillow==12.0.0`

```bash
pip install -r requirements.txt
```

### 2. Prepare Model Weights

Train the models separately and place the weight files under:

```text
output/
  weights/
    resnet18_best_val_acc.pth
    fasterrcnn_weights.pth
```

### 3. Run the Application

```bash
python main.py
```

## Design Philosophy

- Inference-oriented, with a focus on usability and visualization
- Clear separation of concerns between UI and model logic
- Suitable for coursework, demos, and portfolio projects

## Version

- `v1.0`
- Multi-tab GUI
- ResNet-18 and Faster R-CNN inference
- Lightweight repository without bundled model weights

## Author

- Wen Bo-Hao
- Computer Vision / Deep Learning
