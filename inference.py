# inference.py
import argparse
import os
from typing import Tuple

import torch
import numpy as np
import cv2
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_model(num_classes: int = 2):

    """
    Build the same model architecture that was used during training.

    Note: here we set weights=None, because we will load our own trained
    weights from disk using torch.load().
    """
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


class MacaqueDetector:

    """
    Small helper object that wraps the trained model and provides a
    user-friendly 'predict' method.

    Typical usage:

        detector = MacaqueDetector("macaque_detector.pth")
        boxes, scores = detector.predict(rgb_image, score_thresh=0.5)
    """
    def __init__(self, weights_path: str, device: str = None):

        """
        Args:
            weights_path: Path to the .pth file saved by train.py.
            device: "cuda" or "cpu". If None, choose automatically.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Build the model and load the learned weights.
        self.model = build_model(num_classes=2)
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()# put in evaluation mode (no training)

    @torch.no_grad()
    def predict(
        self,
        image: np.ndarray,
        score_thresh: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:


        """
        Run detection on a single RGB image.

        Args:
            image: NumPy array of shape (H, W, 3) in uint8, RGB order.
            score_thresh: Only keep detections above this confidence.

        Returns:
            boxes: Nx4 array with [xmin, ymin, xmax, ymax] in pixels.
            scores: N array with confidence scores between 0 and 1.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must be HxWx3 RGB")

        # Convert the image to a PyTorch tensor in [0, 1].
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.to(self.device)

        # Model expects a list of images.
        outputs = self.model([img_tensor])[0]
        boxes = outputs["boxes"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()

        # Filter out low-confidence detections.
        keep = scores >= score_thresh
        return boxes[keep], scores[keep]


def draw_boxes(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray):

    """
    Draw green rectangles and confidence scores on a copy of the image.

    Args:
        image: Original image in BGR (as loaded by OpenCV).
        boxes: Nx4 array of [xmin, ymin, xmax, ymax].
        scores: N array of confidence scores.

    Returns:
        img: Annotated image (BGR) that can be saved with cv2.imwrite().
    """
    img = image.copy()
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{score:.2f}",
            (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return img


def main():

    """
    Command-line entry point for running the detector on a single image.

    Example:

        python inference.py \
          --weights macaque_detector.pth \
          --image data/0_100/images/img_00451_0.jpg \
          --output pred_img_00451_0.jpg \
          --score-thresh 0.5
    """
    parser = argparse.ArgumentParser(description="Run macaque detector on an image")
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to trained weights .pth file")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--output", type=str, default="prediction.jpg",
                        help="Output image with drawn boxes")
    parser.add_argument("--score-thresh", type=float, default=0.5,
                        help="Score threshold for keeping detections")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(args.image)

    # Read the image with OpenCV (BGR format).
    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image {args.image}")
    # Convert BGR to RGB for the detector.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Build the detector and run prediction.
    detector = MacaqueDetector(args.weights)
    boxes, scores = detector.predict(rgb, score_thresh=args.score_thresh)

    # Draw boxes on the original BGR image (so colors look right when saving).
    vis = draw_boxes(bgr, boxes, scores)
    cv2.imwrite(args.output, vis)
    print(f"Saved prediction to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()

