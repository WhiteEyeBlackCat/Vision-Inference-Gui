import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt


from .model import FasterRCNN, VOC_CLASSES, ResNet18


class Controller:
    def __init__(self, voc_root, device="cuda"):
        self.core_f = FasterRCNN(root=voc_root, device=device)
        self.core_r = ResNet18(device=device)

        self.weights_path = None
        self.fig_res = "./output/plot/ResNet18"

    # -------- Q1.1 --------
    def show_FasterRCNN(self) -> str:
        return self.core_f.show_architecture()


    # -------- Q1.2 --------
    def ensure_loss_plot(self, out_dir="./output/plot/FasterRCNN"):
        plot_path = os.path.join(out_dir, "FasterRCNN_loss_curve.png")
        if os.path.isfile(plot_path):
            return plot_path
        return None


    # -------- Q1.3 inference --------
    def set_weights(self, pth_path: str):
        if not pth_path or not os.path.isfile(pth_path):
            raise FileNotFoundError(f"Invalid weight path: {pth_path}")

        self.core_f.load_weights(pth_path)
        self.weights_path = pth_path
        return pth_path


    @torch.no_grad()
    def infer_and_visualize(self, img_path: str, score_thr: float = 0.5):
        """
        return: (vis_bgr, num_kept)
        """
        if not img_path or not os.path.isfile(img_path):
            raise FileNotFoundError(f"Invalid image path: {img_path}")

        if self.core_f.model is None:
            raise RuntimeError("Model is not loaded. Please load weights (.pth) first.")

        # 1) Read image (BGR). Use imdecode so Windows Unicode paths also work.
        img_bgr = self._read_image_bgr(img_path)
        if img_bgr is None:
            raise RuntimeError(f"cv2.imread failed: {img_path}")

        # 2) BGR -> RGB -> Tensor
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        # 3) Inference
        boxes, labels, scores = self.core_f.inference(img_tensor)

        # 4) Count kept
        scores_cpu = scores.detach().cpu().numpy()
        num_kept = int((scores_cpu >= score_thr).sum())

        # 5) Draw boxes
        vis_bgr = self.core_f.draw_boxes(
            img_bgr.copy(), boxes, labels, scores, score_thr=score_thr
        )

        return vis_bgr, num_kept

    def _read_image_bgr(self, img_path: str):
        data = np.fromfile(img_path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    
    # 2.2
    def show_ResNet18(self) -> str:
        return self.core_r.show_architecture()

    # 2.3（
    def get_curve_paths(self):
        loss_path = os.path.join(self.fig_res, "ResNet18_loss_curve.png")
        acc_path = os.path.join(self.fig_res, "ResNet18_acc_curve.png")
        return loss_path, acc_path

    # 2.4 helper: probs -> hist image (BGR)
    @torch.no_grad()
    def make_prob_hist_image(self, probs, bins=10):
        """
        probs: 1D array-like
        return: hist_bgr (H, W, 3) uint8
        """
        fig = plt.figure()
        plt.hist(probs, bins=bins)
        plt.xlabel("Probability")
        plt.ylabel("Count")
        plt.title("ResNet18 Probability Histogram")
        plt.tight_layout()

        # ---- canvas -> numpy (safe for QtAgg) ----
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())  # (H, W, 4)
        rgb = rgba[..., :3].copy()
        plt.close(fig)

        # RGB -> BGR (for OpenCV / Qt helper)
        bgr = rgb[:, :, ::-1]
        return bgr

    # 2.4 main: img + weights + threshold -> (pred, prob, hist_bgr)
    @torch.no_grad()
    def infer_and_make_hist(self, img_path: str, weight_path: str, threshold: float = 0.5):
        """
        return: (pred_label: str, prob: float, hist_bgr: np.ndarray)
        """
        if not img_path or not os.path.isfile(img_path):
            raise FileNotFoundError(f"Invalid image path: {img_path}")
        if not weight_path or not os.path.isfile(weight_path):
            raise FileNotFoundError(f"Invalid weight path: {weight_path}")

        # load weights + inference
        self.core_r.load_weights(weight_path)
        pred, prob, probs = self.core_r.inference(img_path, threshold=threshold)

        # histogram image
        hist_bgr = self.make_prob_hist_image(probs, bins=10)
        return pred, prob, hist_bgr
