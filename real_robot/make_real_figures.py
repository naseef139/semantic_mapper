#!/usr/bin/env python3
"""Charts of the real-robot tests of 31 Dec 2026 (docs/real_*.png). The numbers are the measured results listed in docs/REAL_ROBOT.md."""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402, F401

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs')
OLD, NEW, INK, SOFT, GRID = '#a9cbf3', '#257de0', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': INK,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False})

# recording, median, lower and upper quartile (deg) of the sideways angle on straight pieces, number of pieces
YAW = [('18 Nov', -3.37, -4.31, -2.32, 15), ('20 Nov', -3.40, -4.34, -2.95, 22), ('22 Nov', -3.42, -4.15, -2.91, 15),
       ('3 Dec', -4.28, -5.02, -3.79, 23), ('31 Dec, main drive', -1.23, -2.14, -0.39, 37)]
# SLAM distance / wheel distance: median, quartiles (None = one single drive)
RATIO = [('18 Nov', .951, .925, .979), ('20 Nov', .945, .902, .956), ('22 Nov', .966, .941, .986), ('3 Dec', .953, .930, .972),
         ('31 Dec, short drive', .937, None, None), ('31 Dec, main drive', .935, .898, .960)]
ALIGN = [('Box at 2 m', 3.5, 0.3), ('Pillar at 6 m', 3.7, 0.1)]
COUNTS = [('chair', 13, 18), ('table', 12, 11), ('computer monitor', 6, 6), ('cabinet', 5, 5), ('potted plant', 5, 3), ('bin', 2, 3),
          ('stool', 0, 3)]


def finish(fig, ax, name, title, xlabel, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(length=0)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc='left', fontsize=12.5, pad=30 if ax.get_legend() else 10)
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, name), dpi=140)
    plt.close(fig)


def legend(ax, old, new):
    ax.plot([], [], 'o', color=OLD, ms=9, label=old)
    ax.plot([], [], 'o', color=NEW, ms=9, label=new)
    ax.legend(loc='lower left', bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, handletextpad=0.2, borderaxespad=0.1)


def yaw():
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for i, (_, m, a, b, n) in enumerate(YAW):
        c = NEW if i == len(YAW) - 1 else OLD
        ax.plot([a, b], [i, i], color=c, lw=3, solid_capstyle='round')
        ax.plot(m, i, 'o', color=c, ms=10, mec='white', mew=1.5)
        ax.text(0.15, i, f'{m:.1f}°', va='center', color=INK)
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_xlim(-5.5, 0.9)
    legend(ax, 'old lidar angle', 'corrected lidar angle')
    finish(fig, ax, 'real_lidar_yaw.png', 'Driving straight: sideways angle seen by the lidar', 'degrees (0 = correct); dot: median, bar: middle half of the pieces',
           [f'{r[0]}  (n={r[4]})' for r in YAW])


def dumbbell(rows, name, title, xlabel, old, new, fmt, xlim, size):
    fig, ax = plt.subplots(figsize=size)
    pad = (xlim[1] - xlim[0]) * 0.025
    for i, (_, a, b) in enumerate(rows):
        ax.plot([a, b], [i, i], color=GRID, lw=3, zorder=1)
        ax.plot(a, i, 'o', color=OLD, ms=10, mec='white', mew=1.5, zorder=2)
        ax.plot(b, i, 'o', color=NEW, ms=10, mec='white', mew=1.5, zorder=3)
        ax.text(max(a, b) + pad, i, (fmt.format(a) + ' → ' + fmt.format(b)) if a != b else fmt.format(a), va='center', color=INK)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    legend(ax, old, new)
    finish(fig, ax, name, title, xlabel, [r[0] for r in rows])


def ratio():
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for i, (_, m, a, b) in enumerate(RATIO):
        if a:
            ax.plot([a, b], [i, i], color=NEW, lw=3, alpha=0.45, solid_capstyle='round')
        ax.plot(m, i, 'o', color=NEW, ms=10, mec='white', mew=1.5)
        ax.text(1.005, i, f'{m:.2f}', va='center', color=INK)
    ax.axvline(1, color=SOFT, lw=1)
    ax.set_xlim(0.88, 1.03)
    finish(fig, ax, 'real_wheel_distance.png', 'SLAM distance divided by wheel distance', '1 = equal; below 1 = the wheels count too much; dot: median, bar: middle half',
           [r[0] for r in RATIO])


def rows(name):
    with open(os.path.join(DOCS, 'data', name)) as f:
        return list(csv.DictReader(f))


def paths():
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    data = rows('main_drive_paths.csv')
    for src, c, label in (('wheels', OLD, 'wheels only'), ('slam', NEW, 'SLAM (lidar + IMU)')):
        x = [-float(r['left_m']) for r in data if r['source'] == src]
        y = [float(r['forward_m']) for r in data if r['source'] == src]
        ax.plot(x, y, color=c, lw=2, label=label)
        ax.plot(x[-1], y[-1], 's', color=c, ms=9, mec='white', mew=1.5)
    ax.plot(0, 0, 'o', color=INK, ms=9, mec='white', mew=1.5)
    ax.plot([], [], 'o', color=INK, label='start')
    ax.plot([], [], 's', color=SOFT, label='end')
    ax.set_aspect('equal')
    ax.grid(color=GRID, lw=0.8)
    ax.set_xlabel('sideways from the start (m), left is negative')
    ax.set_ylabel('forward (m)', color=SOFT)
    ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=4, frameon=False, handlelength=1.2, columnspacing=1.2, fontsize=10)
    ax.set_title('Main drive: path from the wheels and from SLAM', loc='left', fontsize=12.5, pad=30)
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, 'real_paths.png'), dpi=140)
    plt.close(fig)


def servos():
    fig, ax = plt.subplots(figsize=(8, 3.6))
    data = rows('servo_gaps.csv')
    names = ['1', '2', '3', '4']
    for drive, c, dy in (('short drive', OLD, -0.13), ('main drive', NEW, 0.13)):
        for r in (r for r in data if r['drive'] == drive):
            i, v = names.index(r['servo']) + dy, float(r['longest_ms'])
            ax.plot(v, i, 'o', color=c, ms=10, mec='white', mew=1.5)
            ax.text(v + 0.8, i, f'{v:.0f} ms', va='center', fontsize=10)
    ax.axvline(20, color=SOFT, lw=1)
    ax.text(19.6, -0.42, 'normal: 20 ms', ha='right', va='center', color=SOFT, fontsize=10)
    ax.set_xlim(0, 40)
    legend(ax, 'short drive', 'main drive')
    finish(fig, ax, 'real_servo_gaps.png', 'Steering servos: longest time without a message', 'milliseconds', [f'servo {n}' for n in names])


def floor():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    data = rows('floor_height.csv')
    for name, c, label in (('before', OLD, 'before the tilt fix'), ('after', NEW, 'after the tilt fix')):
        x = [float(r['distance_m']) for r in data if r['camera_model'] == name]
        y = [float(r['floor_height_cm']) for r in data if r['camera_model'] == name]
        ax.plot(x, y, 'o-', color=c, lw=2, ms=6, label=label)
        ax.text(x[-1] + 0.05, y[-1], f'{abs(y[-1]):.0f} cm', va='center', fontsize=10)
    ax.set_xlim(1.5, 3.9)
    ax.set_ylim(-3, 24)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_xlabel('distance in front of the robot (m)')
    ax.set_ylabel('measured floor height (cm)', color=SOFT)
    ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False)
    ax.set_title('Flat floor seen by the camera (correct: 0 cm)', loc='left', fontsize=12.5, pad=30)
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, 'real_floor.png'), dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    floor()
    paths()
    servos()
    yaw()
    ratio()
    dumbbell(ALIGN, 'real_camera_lidar.png', 'Direction difference between camera and lidar', 'degrees (0 = perfect)',
             'before', 'after the lidar angle fix', '{:.1f}°', (-0.2, 4.6), (8, 2.6))
    dumbbell(COUNTS, 'real_objects.png', 'Confirmed objects on the map, same recording', 'number of objects',
             'first result', 'after the label and people fixes', '{}', (-0.6, 21.5), (8, 4.3))
