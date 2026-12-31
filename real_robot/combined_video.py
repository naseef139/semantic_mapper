"""Real-time side-by-side video: OAK camera with detections | growing map with robot, path and mapped objects."""
import bisect
import math
import subprocess

import cv2
import numpy as np

import bag_semantic as B
from hide_faces import HeadFinder, cover, near

H, FPS = 720, 5                       # panel height (px), video frames per second
GREEN, GREY, ORANGE, BLUE, RED = (60, 170, 30), (150, 150, 150), (0, 130, 255), (200, 110, 20), (40, 40, 220)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(im, s, xy, colour=(255, 255, 255), size=0.6, back=(40, 40, 40)):
    (w, h), base = cv2.getTextSize(s, FONT, size, 1)
    x = int(min(max(xy[0], 3), im.shape[1] - w - 3))
    y = int(min(max(xy[1], h + 4), im.shape[0] - base - 3))
    if back is not None:
        cv2.rectangle(im, (x - 3, y - h - 3), (x + w + 3, y + base + 1), back, -1)
    cv2.putText(im, s, (x, y), FONT, size, colour, 1, cv2.LINE_AA)


class MapPanel:
    """North-up view of the map frame; the window is fixed for the whole video."""

    def __init__(self, points):
        p = np.array(points)
        lo, hi = p.min(0), p.max(0)
        self.half = max(float((hi - lo).max()) / 2 + 2.0, 5.0)
        self.x0, self.y1 = (lo + hi)[0] / 2 - self.half, (lo + hi)[1] / 2 + self.half
        self.s = H / (2 * self.half)

    def px(self, x, y):
        return int(round((x - self.x0) * self.s)), int(round((self.y1 - y) * self.s))

    def base(self, grid):
        im = np.full((H, H), 200, np.uint8)
        if grid is not None:
            i, o = grid.info, grid.info.origin.position
            g = np.array(grid.data, np.int16).reshape(i.height, i.width)
            g = np.where(g < 0, 200, 255 - g * 2.5).astype(np.uint8)
            k = i.resolution * self.s
            # cell (col,row) centre -> pixel
            M = np.array([[k, 0, (o.x + i.resolution / 2 - self.x0) * self.s],
                          [0, -k, (self.y1 - o.y - i.resolution / 2) * self.s]])
            im = cv2.warpAffine(g, M, (H, H), flags=cv2.INTER_NEAREST, borderValue=200)
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)


def render(bag, out, geo, buf, detect, conf, history, start, max_range):
    """history: [(stamp ns, [(x, y, name, confirmed, sightings)])] as the object map grew."""
    from semantic_mapper.detection_node import LABEL, box_depth
    grids, slam = [], []
    for name, msg, t in B.read(bag, ['/map', '/lidar_slam/ok']):
        (grids if name == '/map' else slam).append((t, msg))
    times = {k: [t for t, _ in v] for k, v in (('map', grids), ('slam', slam), ('obj', history))}

    def latest(key, rows, t):
        i = bisect.bisect_right(times[key], t) - 1
        return rows[i][1] if i >= 0 else None

    poses = []
    for a, _ in B.pairs(bag, 1.0):
        T = B.lookup(buf, 'map', B.BASE, a.header.stamp)
        if T is not None:
            poses.append((T[0, 3], T[1, 3]))
    panel = MapPanel(poses + [(o[0], o[1]) for o in (history[-1][1] if history else [])])
    cw = int(round(geo.size[0] * H / geo.size[1] / 2)) * 2
    fov = [math.atan((0 - geo.K[0, 2]) / geo.K[0, 0]), math.atan((geo.size[0] - geo.K[0, 2]) / geo.K[0, 0])]
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{cw + H}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '21', '-pix_fmt', 'yuv420p',
                           '-movflags', '+faststart', f'{out}/combined.mp4'], stdin=subprocess.PIPE)
    t0, written, frame, trail = None, 0, None, []
    base, base_src = panel.base(None), None
    finder = HeadFinder()
    heads = [finder(np.ascontiguousarray(geo.rgb(a)[:, :, ::-1])) for a, _ in B.pairs(bag, 1.0 / FPS)]
    for i, (a, b) in enumerate(B.pairs(bag, 1.0 / FPS)):
        st = a.header.stamp
        t = B.ns(st)
        T, Tb = B.lookup(buf, 'map', a.header.frame_id, st), B.lookup(buf, 'map', B.BASE, st)
        if T is None or Tb is None:
            continue
        t0 = t if t0 is None else t0
        sec = (t - t0) / 1e9
        while frame is not None and written < round(sec * FPS):     # hold the last frame over gaps: stays real time
            ff.stdin.write(frame.tobytes())
            written += 1

        cam, depth = np.ascontiguousarray(geo.rgb(a)[:, :, ::-1]), geo.depth(b)
        found, _ = detect(cam, conf)                                # on the original picture; faces are covered after it
        cover(cam, near(heads, i))
        for word, c, (x1, y1, x2, y2) in found:
            name = LABEL.get(word, word)
            z = box_depth(depth, x1, y1, x2, y2)
            if z is not None and B.not_a_plant(name, x1, y1, x2, y2, z, T, geo.K):
                continue
            colour = BLUE if name == 'person' else GREEN if z is not None and z <= max_range else GREY
            cv2.rectangle(cam, (x1, y1), (x2, y2), colour, 3)
            text(cam, f'{name} {c:.2f}' + (f'  {z:.1f} m' if z is not None else ''), (x1 + 3, y1 - 8), size=0.9, back=colour)
        cam = cv2.resize(cam, (cw, H), interpolation=cv2.INTER_AREA)

        grid = latest('map', grids, t)
        if grid is not base_src:
            base, base_src = panel.base(grid), grid
        m = base.copy()
        x, y, yaw = Tb[0, 3], Tb[1, 3], B.yaw_of(Tb)
        trail.append(panel.px(x, y))
        look = math.atan2(T[1, 2], T[0, 2])                         # camera viewing direction on the floor
        cx, cy = T[0, 3], T[1, 3]
        wedge = [panel.px(cx, cy)] + [panel.px(cx + max_range * math.cos(look - f), cy + max_range * math.sin(look - f))
                                      for f in np.linspace(fov[0], fov[1], 15)]
        shade = m.copy()
        cv2.fillPoly(shade, [np.array(wedge)], (255, 215, 160))
        m = cv2.addWeighted(shade, 0.35, m, 0.65, 0)
        cv2.polylines(m, [np.array(trail)], False, ORANGE, 2, cv2.LINE_AA)
        cv2.drawMarker(m, panel.px(start[0, 3], start[1, 3]), BLUE, cv2.MARKER_TILTED_CROSS, 14, 2)
        R = [panel.px(x + dx * math.cos(yaw) - dy * math.sin(yaw), y + dx * math.sin(yaw) + dy * math.cos(yaw))
             for dx, dy in ((.45, 0), (-.3, .28), (-.3, -.28))]
        cv2.fillPoly(m, [np.array(R)], RED, cv2.LINE_AA)
        objs = latest('obj', history, t) or []
        for ox, oy, name, ok, n in sorted(objs, key=lambda o: o[3]):
            p = panel.px(ox, oy)
            if ok:
                cv2.rectangle(m, (p[0] - 7, p[1] - 7), (p[0] + 7, p[1] + 7), GREEN, -1)
                text(m, f'{name} x{n}', (p[0] + 12, p[1] + 5), size=0.5, back=GREEN)
            else:
                cv2.circle(m, p, 5, GREY, -1)
        ok = latest('slam', slam, t)
        text(m, f'{sec:5.1f} s   mapped: {sum(o[3] for o in objs)}   SLAM: ' + ('no data' if ok is None else 'OK' if ok.data else 'FAULT'),
             (10, 24), back=RED if ok is not None and not ok.data else (40, 40, 40))
        L = panel.px(panel.x0 + 0.5, panel.y1 - 2 * panel.half + 0.5)
        cv2.line(m, L, (L[0] + int(panel.s), L[1]), (0, 0, 0), 3)
        text(m, '1 m', (L[0], L[1] - 8), (0, 0, 0), 0.5, None)
        frame = np.hstack([cam, m])
    if frame is not None:
        ff.stdin.write(frame.tobytes())
        written += 1
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError('ffmpeg failed')
    print(f'combined video: {out}/combined.mp4 ({written / FPS:.0f} s)')
