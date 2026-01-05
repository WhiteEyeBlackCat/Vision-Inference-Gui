import os
import torch
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet18
from torchvision.datasets import VOCDetection
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor"
]

CIFAR10_CLASSES = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

class VOCDatasetWrapper():
    def __init__(self, voc_dataset, transform=None):
        self.voc = voc_dataset
        self.transform = transform

    def __getitem__(self, idx):
        img, ann = self.voc[idx]

        objs = ann["annotation"]["object"]
        if not isinstance(objs, list):
            objs = [objs]

        boxes, labels = [], []
        for obj in objs:
            b = obj['bndbox']
            boxes.append([
                float(b['xmin']) - 1.0,
                float(b['ymin']) - 1.0,
                float(b['xmax']) - 1.0,
                float(b['ymax']) - 1.0
            ])
            labels.append(VOC_CLASSES.index(obj['name']))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)
        }

        if self.transform:
            img = self.transform(img)
        
        return img, target
    
    def __len__(self):
        return len(self.voc)




class FasterRCNN():
    def __init__(self, root, batch_size = 4, class_num=21, image_set="trainval", device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"Now device is: {self.device}")
        self.root = root
        self.batch = batch_size
        self.image_set = image_set
        self.class_num = class_num


        self.train_loader = None
        self.model = None
        self.train_losses = None

    def convert_VOC_format(self):
        transform = transforms.Compose([transforms.ToTensor()])

        voc_trainval = VOCDetection(self.root, year="2007", image_set=self.image_set, download=False)
        voc_trainval = VOCDatasetWrapper(voc_trainval, transform= transform)

        train_laoder = DataLoader(voc_trainval, batch_size=self.batch, shuffle=True, collate_fn = lambda x: tuple(zip(*x)))
        self.train_loader = train_laoder

        return self.train_loader
    
    def load_model(self):
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        model = fasterrcnn_resnet50_fpn(weights=weights)

        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor.cls_score = torch.nn.Linear(in_features, self.class_num)
        model.roi_heads.box_predictor.bbox_pred = torch.nn.Linear(in_features, self.class_num*4)

        self.model = model.to(self.device)

        return str(self.model)


    def show_architecture(self) -> str:
        if self.model is None:
            self.load_model()

        return str(self.model)


    def train_model(self, num_epochs=20, lr=0.005, momentum=0.9, weight_decay=5e-4, print_freq=50, save_path="./output/weights/fasterrcnn_weights.pth"):
        if self.model is None:
            self.load_model()
        if self.train_loader is None:
            self.convert_VOC_format()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        self.model.to(self.device)
        self.model.train()

        params = [p for p in self.model.parameters() if p.requires_grad]     # only pick params which need to update
        optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
            )
        
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.1)   # lr decay

        self.train_losses = []
        for epoch in range(num_epochs):
            running_loss = 0.0
            epoch_loss = 0.0

            for it, (image, target) in enumerate(self.train_loader):
                images = [img.to(self.device) for img in image]

                targets = []
                for bi, t in enumerate(target):
                    tt = {}
                    tt["boxes"] = t["boxes"].to(self.device).float()
                    tt["labels"] = t["labels"].to(self.device).long()

                    b = tt["boxes"]     # (N, 4)
                    l = tt["labels"]    # (N, )

                    # ===== Check: box and label =====
                    if b.ndim != 2 or b.shape[1] != 4:
                        print(f"[BAD] boxes shape {b.shape}, batch ind is {bi}")
                        raise ValueError("boxes shape wrong")
                    if l.ndim != 1 or l.shape[0] != b.shape[0]:
                        print(f"[BAD] label shape {b.shape} and boxes shape {b.shape}, batch ind is {bi}")
                        raise ValueError("label shape wrong")
                    if torch.isnan(b).any() or torch.isnan(l).any():
                        print(f"[BAD] boxes has nan/inf,which in batch {bi}")
                        raise ValueError("nan/inf in boxes")
                    
                    if b.numel() > 0:
                        bad = (b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])
                        if bad.any():
                            print(f"[BAD] invalid boxes (x2<=x1 or y2<=y1) in batch {bi}")
                            print(f"examples: {b[bad][:5].tolist()}")
                            raise ValueError("invalid box coordinates")
                        
                    targets.append(tt)

                loss_dict = self.model(images, targets)
                loss = sum(loss_dict.values())
                if not torch.isfinite(loss):   
                    print(f"Non-finite loss:{loss.item()}, {loss_dict}")
                    return
                
                optimizer.zero_grad(set_to_none=True)   # clean grad

                try:
                    loss.backward()
                except RuntimeError as e:
                    print(f"\n[BACKWARD CRASH] at epoch/iter: {epoch} {it}")
                    print("loss parts: ", {k: v.item() for k, v in loss_dict.items()})

                    # Try backwarding each component separately to locate the source of the problem
                    optimizer.zero_grad(set_to_none=True)
                    for name, v in loss_dict.items():
                        try:
                            v.backward(retain_graph=True)
                        except Exception:
                            print(f"crash component: {name}")
                            raise
                    raise

                optimizer.step()    # update parameters

                running_loss += loss.item()
                epoch_loss += loss.item()

                if (it+1) % print_freq == 0:
                    avg = running_loss/print_freq
                    parts = " ".join([f"{k}={v.item():.3f}" for k, v in loss_dict.items()])
                    print(f"Epoch {epoch+1}/{num_epochs} | Iter {it+1}/{len(self.train_loader)} | loss={avg:.4f} | {parts}")
                    running_loss = 0.0

            epoch_avg = epoch_loss/len(self.train_loader)
            self.train_losses.append(epoch_avg)
            scheduler.step()
        
        torch.save(self.model.state_dict(), save_path)
        print(f"Saved model weights to: {save_path}")

    
    def plot_training_loss(self, out_dir="./output/plot"):
        if not self.train_losses:
            raise ValueError("No training loss found. Please run train() first.")
        
        os.makedirs(out_dir, exist_ok=True)

        plt.figure()
        plt.plot(range(1, len(self.train_losses)+1), self.train_losses, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Avg Training Loss")
        plt.title("Training Loss per Epoch")
        plt.grid(True)

        plt.savefig(os.path.join(out_dir, "training_loss_epoch.png"), dpi=300, bbox_inches="tight")
        plt.close()


    def load_weights(self, pth_path):
        if self.model is None:
            self.load_model()

        state_dict = torch.load(pth_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()


    def inference(self, img_tensor):
        self.model.eval()
        x = img_tensor.to(self.device)

        with torch.inference_mode():
            outputs = self.model([x])
        output = outputs[0]

        boxes  = output["boxes"]
        labels = output["labels"]
        scores = output["scores"]

        return boxes, labels, scores
    
    def draw_boxes(self, img_bgr, boxes, labels, scores, score_thr=0.5):
        boxes  = boxes.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()
        scores = scores.detach().cpu().numpy()

        for box, lab, sc in zip(boxes, labels, scores):
            if float(sc) < score_thr:
                continue

            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img_bgr, (x1,y1), (x2,y2), (0,255,0), 2)

            # abjust text
            box_h = max(y2 - y1, 1)
            font_scale = box_h / 150.0        
            font_scale = max(0.4, min(font_scale, 1.2))  

            thickness = max(2, int(font_scale * 2))

            lab = int(lab)
            text = f"{VOC_CLASSES[lab]}: {float(sc):.2f}"
            cv2.putText(
                img_bgr, text, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0, 255, 0),
                thickness, cv2.LINE_AA
            )

        return img_bgr

    
class ResNet18:
    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = None
        self.weights_loaded = False

        mean = (0.4914, 0.4822, 0.4465)
        std  = (0.2470, 0.2435, 0.2616)

        self.tf_infer = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def build_model(self):
        model = resnet18(weights=None)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, 10)

        self.model = model.to(self.device)
        return self.model

    def show_architecture(self) -> str:
        if self.model is None:
            self.build_model()
        return str(self.model)

    def load_weights(self, pth_path: str):
        if self.model is None:
            self.build_model()

        ckpt = torch.load(pth_path, map_location=self.device)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.weights_loaded = True

    @torch.inference_mode()
    def inference(self, img_path: str, threshold: float = 0.5):
        if self.model is None:
            self.build_model()
        if not self.weights_loaded:
            raise RuntimeError("Weights not loaded. Call load_weights(pth_path) before infer_image().")

        img = Image.open(img_path).convert("RGB")
        x = self.tf_infer(img).unsqueeze(0).to(self.device)  

        logits = self.model(x)                
        prob = F.softmax(logits, dim=1)[0]    
        
        max_prob, pred_idx = prob.max(dim=0)
        max_prob = float(max_prob.item())
        pred_idx = int(pred_idx.item())
        probs = prob.detach().cpu().numpy()

        if max_prob < threshold:
            return "Others", max_prob, probs
        return CIFAR10_CLASSES[pred_idx], max_prob, probs

    def save_prob_hist(self, probs, out_path: str):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.figure()
        plt.bar(range(10), probs)
        plt.xticks(range(10), CIFAR10_CLASSES, rotation=45, ha="right")
        plt.ylabel("Probability")
        plt.title("Probability Distribution")
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path

        



















def main():
    rcnn = FasterRCNN(root= r"./Hw2/data/VOCtrainval_06-Nov-2007", batch_size=2)
    rcnn.load_model()
    rcnn.train_model()
    rcnn.plot_training_loss()

if __name__ == "__main__":
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    main()