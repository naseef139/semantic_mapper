"""Covers heads in the video frames. Works on people, not only on faces: side and back views count too, and every
cover is also applied to the neighbouring frames, so one missed detection does not show a face."""
import os

import cv2

CONF, NEAR = 0.08, 3                  # low threshold: covering too much is better than too little; frames before/after


class HeadFinder:
    def __init__(self):
        from ultralytics import YOLOWorld
        here = os.path.expanduser('~/semantic_ws/models')
        os.chdir(here)
        self.words = ['person', 'human head', 'human face']
        self.model = YOLOWorld(os.path.join(here, 'yolov8l-worldv2.pt'))
        self.model.set_classes(self.words)

    def __call__(self, bgr):
        """Head areas (x1, y1, x2, y2) in this picture."""
        H, W = bgr.shape[:2]
        r = self.model.predict(bgr, conf=CONF, imgsz=1280, verbose=False)[0]
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            w, h = x2 - x1, y2 - y1
            if self.words[int(b.cls[0])] == 'person':       # upper part of the person
                y2 = y1 + max(0.40 * h, min(h, 0.9 * w))
                w, h = x2 - x1, y2 - y1
            px, py = 0.15 * w + 6, 0.15 * h + 6
            out.append((int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py))))
        return out


def cover(im, boxes):
    """Replaces the areas by a coarse mosaic, about 6 blocks across (cannot be undone)."""
    src = im.copy()
    for x1, y1, x2, y2 in boxes:
        p = src[y1:y2, x1:x2]
        if p.size:
            n = max(1, min(6, p.shape[1])), max(1, min(6, p.shape[0]))
            im[y1:y2, x1:x2] = cv2.resize(cv2.resize(p, n, interpolation=cv2.INTER_AREA), (p.shape[1], p.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
    return im


def near(boxes, i):
    """Boxes of frame i and of the frames just before and after it."""
    return [b for f in boxes[max(0, i - NEAR):i + NEAR + 1] for b in f]
