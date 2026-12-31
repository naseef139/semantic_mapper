#!/usr/bin/env python3
"""Makes camera pictures without people: every person is replaced by a solid red shape (run with run_tool in run.sh's environment).

  mask_people.py RUN_DIR OUT_DIR [fps=5]      -> OUT_DIR/<stamp ns>.jpg, object boxes drawn, people solid red
"""
import glob
import os
import sys

import cv2
import numpy as np

import bag_semantic as B

RED, GREEN = (0, 0, 220), (60, 170, 30)
NEAR = 8                              # pictures before and after whose masks are carried over (1.6 s at 5 per second)


class PeopleMask:
    """Outline from a segmentation model; a box is filled where only the second detector sees a person."""

    def __init__(self):
        from ultralytics import YOLO, YOLOWorld
        here = os.path.expanduser('~/semantic_ws/models')
        os.chdir(here)
        self.seg = YOLO('yolo11x-seg.pt')
        self.box = YOLOWorld('yolov8l-worldv2.pt')
        self.box.set_classes(['person'])

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        m = np.zeros((H, W), np.uint8)
        r = self.seg.predict(bgr, conf=0.08, imgsz=1280, classes=[0], retina_masks=True, half=True, verbose=False)[0]
        if r.masks is not None:
            m = (r.masks.data.float().cpu().numpy().max(0) > 0.4).astype(np.uint8)
        for b in self.box.predict(bgr, conf=0.25, imgsz=1280, half=True, verbose=False)[0].boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
            if m[y1:y2, x1:x2].mean() < 0.15:
                m[y1:y2, x1:x2] = 1
        return cv2.dilate(m, np.ones((13, 13), np.uint8))


def red_area(im):
    b, g, r = (im[:, :, k] for k in range(3))
    return cv2.morphologyEx(((r > 195) & (g < 32) & (b < 32)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))


def fill_gaps(folder):
    """A person missed for a few pictures stays covered: masks move with the camera from picture to picture."""
    files = sorted(glob.glob(f'{folder}/*.jpg'))
    small = [cv2.resize(cv2.imread(f), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in files]
    masks = [red_area(cv2.imread(f)) for f in files]
    orb, match = cv2.ORB_create(1200), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    feat = [orb.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None) for i in small]
    step = []                                               # picture i -> picture i + 1
    for (k1, d1), (k2, d2) in zip(feat, feat[1:]):
        M = None
        if d1 is not None and d2 is not None:
            m = match.match(d1, d2)
            if len(m) >= 12:
                M, _ = cv2.estimateAffinePartial2D(np.float32([k1[x.queryIdx].pt for x in m]) * 2, np.float32([k2[x.trainIdx].pt for x in m]) * 2,
                                                   ransacReprojThreshold=4)
        step.append(np.vstack([M, [0, 0, 1]]) if M is not None else np.eye(3))
    changed = 0
    for i, f in enumerate(files):
        h, w = masks[i].shape
        add = np.zeros((h, w), np.uint8)
        for way in (-1, 1):
            T = np.eye(3)
            for j in range(i + way, i + way * (NEAR + 1), way):
                if not 0 <= j < len(files):
                    break
                T = T @ (step[j] if way < 0 else np.linalg.inv(step[j - 1]))
                if masks[j].any():
                    add |= cv2.warpAffine(masks[j], T[:2], (w, h), flags=cv2.INTER_NEAREST)
        # only places that nothing covers yet: masks that are already there keep their shape
        n, lab, st, _ = cv2.connectedComponentsWithStats(add)
        new = np.zeros((h, w), np.uint8)
        for k in range(1, n):
            part = lab == k
            if masks[i][part].mean() < 0.35:
                new[part] = 1
        if new.any():
            im = cv2.imread(f)
            im[(new | cv2.dilate(masks[i], np.ones((3, 3), np.uint8))) > 0] = RED
            cv2.imwrite(f, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            changed += 1
    print('gaps closed in', changed, 'pictures')


def main():
    run, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    os.makedirs(out, exist_ok=True)
    from semantic_mapper.detection_node import LABEL, box_depth
    bag = os.path.join(run, 'bag')
    geo, buf, people = B.Geometry(*B.infos(bag)), B.load_tf(bag), PeopleMask()
    detect, _ = B.load_detector(B.WORDS.split(','), False)
    held = []                                               # (stamp, picture, mask): written when the next picture is known

    def write(i):
        stamp, im = held[i][:2]
        for j in range(max(0, i - 1), min(len(held), i + 2)):   # masks of the pictures before and after, too
            im[held[j][2] > 0] = RED
        cv2.imwrite(f'{out}/{stamp}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])

    n = 0
    for a, b in B.pairs(bag, 1.0 / fps):
        im = np.ascontiguousarray(geo.rgb(a)[:, :, ::-1])
        mask, T, depth = people(im), B.lookup(buf, 'map', a.header.frame_id, a.header.stamp), geo.depth(b)
        draw = im.copy()
        for word, c, (x1, y1, x2, y2) in detect(im, 0.3)[0]:
            name, z = LABEL.get(word, word), box_depth(depth, x1, y1, x2, y2)
            if name == 'person' or z is None or z > 7 or T is None or B.not_a_plant(name, x1, y1, x2, y2, z, T, geo.K):
                continue
            cv2.rectangle(draw, (x1, y1), (x2, y2), GREEN, 3)
            cv2.putText(draw, f'{name} {z:.1f} m', (x1 + 4, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2, cv2.LINE_AA)
        held.append((B.ns(a.header.stamp), draw, mask))
        if len(held) > 1:
            write(len(held) - 2)
        held = held[-2:]
        n += 1
        if n % 50 == 0:
            print(n, flush=True)
    if held:
        write(len(held) - 1)
    fill_gaps(out)
    print('done', n)


if __name__ == '__main__':
    main()
