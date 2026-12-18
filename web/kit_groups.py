"""Infer two dominant shirt colours for this clip; no global/player identity claims."""
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _label(bgr):
    h, s, v = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].tolist()
    if s < 59:
        return '白衣队' if v >= 174 else '黑衣队' if v <= 83 else '灰衣队'
    if h < 8 or h >= 170:
        return '红衣队'
    if h < 19:
        return '橙衣队'
    if h < 35:
        return '黄衣队'
    if h < 86:
        return '绿衣队'
    if h < 99:
        return '青衣队'
    if h < 131:
        return '深蓝衣队' if v < 143 else '蓝衣队'
    return '紫衣队' if h < 153 else '粉衣队'


def _features(image, boxes):
    height, width = image.shape[:2]
    background = cv2.resize(image, (350, 175)).astype(np.int16)
    b, g, r = cv2.split(background)
    grass = ((g > r + 5) & (g > b + 10) & (g > 44))
    samples = []
    for x, y, w, h, conf, *_ in boxes:
        if w < 1 or h < 3:
            continue
        # Reduce the influence of grass, arms and neighbouring players.
        left = int(max(0, x - w*.21) * width/700)
        right = int(min(700, x + w*.21) * width/700)
        top = int(max(0, y - h*.84) * height/350)
        bottom = int(min(350, y - h*.33) * height/350)
        if right-left < 2 or bottom-top < 4:
            continue
        crop = cv2.resize(image[top:bottom, left:right], (7, 13), interpolation=cv2.INTER_AREA)
        # Limited, conservative official flag; avoid brightly dressed spectators.
        apron = grass[max(0, int((y - h*.64)/2)):int((y + h*.1)/2)+1,
                      max(0, int((x-h)/2)):int((x+h)/2)+1]
        samples.append([x, y, h, conf, float(apron.mean()) if apron.size else 0., crop])
    if not samples:
        return None
    patches = np.stack([s[-1] for s in samples])
    info = np.array([s[:4] for s in samples], dtype=np.float32)
    shirts = np.median(patches[:, :7], axis=(1, 2))
    shorts = np.median(patches[:, 9:], axis=(1, 2))
    return np.column_stack((info, shirts, shorts, [s[4] for s in samples]))


def _lab(bgr):
    lab = cv2.cvtColor(np.float32(bgr).reshape(1, -1, 3)/255, cv2.COLOR_BGR2LAB)[0]
    lab[:, 0] *= .75
    return lab


def _match(rows, features):
    matches = defaultdict(list)
    for i, (row, opts) in enumerate(zip(rows, features)):
        points = row[2]
        if not points or opts is None:
            continue
        xy = np.array([[p[2], p[3]] for p in points])
        dist = np.linalg.norm(xy[:, None, :] - opts[None, :, :2], axis=2)
        limit = np.clip(.17 * opts[:, 2], 2.2, 7)
        cost = np.where(dist < limit, dist, 1e4)
        for a, b in zip(*linear_sum_assignment(cost)):
            if cost[a, b] < 1e4:
                matches[points[a][0]].append((i, opts[b]))
    return matches


class KitGroups:
    """add() once per frame, then assign team IDs only to supported tracks."""
    def __init__(self):
        self.samples = []

    def add(self, image, boxes):
        self.samples.append(None if image is None or not len(boxes) else _features(image, boxes))

    def finish(self, rows):
        if len(self.samples) != len(rows):
            raise ValueError('画面与短轨迹的帧数不匹配。')
        tracks = _match(rows, self.samples)
        ids = [tid for tid, seq in tracks.items() if len(seq) >= 4]
        labels = ['甲队', '乙队']
        groups = {}
        if len(ids) >= 4:
            data = [np.array([a for i, a in tracks[k]]) for k in ids]
            mid = np.array([np.median(s, axis=0) for s in data])
            colours = mid[:, 4:7]
            lab = _lab(colours)
            lengths = np.array([len(s) for s in data])
            weights = lengths * np.clip(mid[:, 3] * 1.6, .35, 1.)
            distances = np.linalg.norm(lab[:, None, :] - lab, axis=2)
            mass = np.exp(-.5 * (distances / 10.)**2) @ weights
            first = np.argmax(mass)
            second = np.argmax(np.where(distances[first] >= 25., mass, 0))
            seeds = [first, second]
            seeds.sort(key=lambda j: lab[j, 0])
            centres = lab[seeds]
            costs = np.linalg.norm(lab[:, None, :] - centres, axis=2)
            which = costs.argmin(axis=1)
            reliable = (costs.min(axis=1) <= 20.) & (np.abs(costs[:, 0]-costs[:, 1]) >= 8.)
            # Insufficient separation or a solitary goalkeeper is not a second team.
            enough = all(np.sum(lengths[(which == c) & reliable]) >= max(8, .15 * lengths.sum())
                         and np.sum((which == c) & reliable) >= 2 for c in (0, 1))
            if enough and distances[first, second] >= 25.:
                # Combine team medians rather than using a lone exemplar as the name.
                names, shirts = [], []
                for c in (0, 1):
                    selected = mid[reliable & (which == c)]
                    # Shorts can differ from shirts; use only robust torso colour.
                    typical = np.median(selected[:, 4:7], axis=0)
                    shirts.append(typical)
                    colour_name = _label(typical)
                    b, g, r = typical
                    if b > g+6 and b > r+12 and b < 143:
                        colour_name = '深蓝衣队'
                    names.append(colour_name)
                labels = names
                # A common green/cyan cast makes specific hue names unreliable.
                shared_cast = all(g > r + 16 and abs(b-g) < 20 for b,g,r in shirts)
                if labels[0] == labels[1] or shared_cast:
                    labels = ['深色队', '浅色队'] if centres[1, 0]-centres[0, 0] > 20 else ['甲队', '乙队']
                for j, tid in enumerate(ids):
                    # Keep only tracks with a consistent majority across observations.
                    samples = _lab(data[j][:, 4:7])
                    delta = np.linalg.norm(samples[:, None, :] - centres, axis=2)
                    if reliable[j] and np.mean(delta[:, which[j]] < 26.) >= .60:
                        groups[tid] = int(which[j])
                        continue
                    # Referee is tentative: stable distinct top and neutral dark shorts.
                    shorts = mid[j, 7:10]
                    if (lengths[j] >= 15 and mid[j, 10] >= .78 and costs[j].min() >= 26 and shorts.max() < 105
                            and np.ptp(shorts) < 55 and np.ptp(colours[j]) > 42
                            and np.mean(np.linalg.norm(samples-lab[j], axis=1) < 24) >= .56):
                        groups[tid] = -1
        totals = Counter()
        for row in rows:
            for p in row[2]:
                p[1] = groups.get(p[0], 2)
                totals[p[1]] += 1
        return {'labels': labels, 'stats': {
            'team0': totals[0], 'team1': totals[1], 'unknown': totals[2],
            'referee': totals[-1], 'tracks_classified': sum(v >= 0 for v in groups.values()),
            'matched': sum(len(s) for s in tracks.values())}}
