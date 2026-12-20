"""Разбиение Zenodo 24751533 (SauQadam) на обучение и замороженный тест по исходным видео.

    .venv/Scripts/python.exe -I tools/split_zenodo.py data/zenodo data/splits

У клипов с чёрным фоном исходное видео записано в метаданных. У клипов стандартной
обрезки его нет, поэтому оно восстанавливается так:
  1. Опоры: сопоставления matched_clip_pairs.csv с уверенностью high или medium
     (клип стандартной обрезки -> клип с чёрным фоном -> source_video).
  2. Номера cow_NNNN стандартной обрезки сквозные для обоих классов и идут по порядку
     видео. Опоры, нарушающие этот порядок, отбрасываются: оставляется наибольшая
     неубывающая подпоследовательность.
  3. Клип между двумя опорами одного видео получает это видео. Клип между опорами
     разных видео получает обоих кандидатов, и эти видео объединяются в одну группу.
Делим по группам (связным компонентам видео): StratifiedGroupKFold(5). Сид (0..199) и
тестовый фолд выбираются только по составу: доля видео в тесте ближе к 20%, доля lame —
к общей. Остальные четыре фолда — фолды кросс-валидации для обучения. Оба набора
(стандартная обрезка и чёрный фон) делятся одним разбиением. Клип с противоречивой опорой,
кандидаты которого попали в разные части или фолды, помечается excluded.
"""
import bisect
import collections
import csv
import hashlib
import os
import re
import sys

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEEDS = range(200)
N_SPLITS = 5
TEST_FOLD = 0
ANCHOR_CONF = ('high', 'medium')


def read(root, name):
    with open(os.path.join(root, name), encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def clip_number(clip_id):
    return int(re.match(r'cow_(\d+)', clip_id.split('/')[1]).group(1))


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def monotone_anchors(anchors):
    """Наибольшая подпоследовательность опор, где видео идут в неубывающем порядке."""
    pos = collections.defaultdict(list)
    for n, v, *_ in anchors:
        pos[v].append(n)
    order = {v: i for i, v in enumerate(sorted(pos, key=lambda v: (sorted(pos[v])[len(pos[v]) // 2], v)))}
    seq = [order[v] for _, v, *_ in anchors]
    tails, tail_idx, prev = [], [], [-1] * len(seq)
    for i, s in enumerate(seq):
        j = bisect.bisect_right(tails, s)
        if j == len(tails):
            tails.append(s)
            tail_idx.append(i)
        else:
            tails[j] = s
            tail_idx[j] = i
        prev[i] = tail_idx[j - 1] if j else -1
    keep, k = set(), tail_idx[-1]
    while k >= 0:
        keep.add(k)
        k = prev[k]
    kept = [anchors[i] for i in sorted(keep)]
    dropped = [anchors[i] for i in range(len(anchors)) if i not in keep]
    return kept, dropped


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    std = read(root, 'clips_standard_cropping.csv')
    bb = read(root, 'clips_black_background.csv')
    pairs = read(root, 'matched_clip_pairs.csv')
    bb_video = {r['clip_id']: r['source_video'] for r in bb}

    anchors = sorted((clip_number(p['standard_cropping_clip_id']), bb_video[p['black_background_clip_id']],
                      p['match_confidence'], p['standard_cropping_clip_id'])
                     for p in pairs if p['match_confidence'] in ANCHOR_CONF)
    kept, dropped = monotone_anchors(anchors)
    anchor_of = collections.defaultdict(set)   # клип -> видео его опор
    for _, v, conf, cid in kept:
        anchor_of[cid].add((v, conf))
    nums = [n for n, _, _, _ in kept]

    groups = Groups()
    rows = []
    for r in bb:
        groups.find(r['source_video'])
        rows.append(dict(dataset='black_background', clip_id=r['clip_id'], label=r['label'],
                         included_in_analysis=r['included_in_analysis'], source_video=r['source_video'],
                         video_candidates=r['source_video'], video_method='metadata'))
    for r in std:
        n = clip_number(r['clip_id'])
        if r['clip_id'] in anchor_of:
            a = anchor_of[r['clip_id']]
            cand = sorted({v for v, _ in a})
            method = 'anchor_' + ('high' if any(c == 'high' for _, c in a) else 'medium')
        else:
            lo_i = bisect.bisect_left(nums, n) - 1
            hi_i = bisect.bisect_right(nums, n)
            if lo_i + 1 < hi_i:   # тот же номер — опора у клипа с тем же номером в другом классе
                lo_i, hi_i = lo_i + 1, hi_i - 1
            lo = kept[lo_i][1] if lo_i >= 0 else None
            hi = kept[hi_i][1] if hi_i < len(kept) else None
            cand = sorted({v for v in (lo, hi) if v})
            method = 'between_same_video' if lo == hi else ('ambiguous' if len(cand) > 1 else 'edge')
        for v in cand[1:]:
            groups.union(cand[0], v)
        groups.find(cand[0])
        # отброшенная опора противоречит порядку: её видео тоже кандидат, но группы не сливаем
        # (иначе далёкие видео склеиваются в одну огромную группу); такой клип исключается,
        # если кандидаты окажутся в разных частях или фолдах
        extra = {v for _, v, _, cid in dropped if cid == r['clip_id']} - set(cand)
        if extra:
            cand = sorted(set(cand) | extra)
            method = 'conflicting_anchor'
            for v in extra:
                groups.find(v)
        rows.append(dict(dataset='standard_cropping', clip_id=r['clip_id'], label=r['label'],
                         included_in_analysis=r['included_in_analysis'],
                         source_video=cand[0] if len(cand) == 1 else '',
                         video_candidates=';'.join(cand), video_method=method))

    # группы видео: стабильные имена G01.. в порядке наименьшего видео
    members = collections.defaultdict(list)
    for v in list(groups.parent):
        members[groups.find(v)].append(v)
    names = {}
    for k, root_v in enumerate(sorted(members, key=lambda g: min(members[g])), 1):
        names[root_v] = f'G{k:02d}'
    video_group = {v: names[groups.find(v)] for v in groups.parent}
    for r in rows:
        r['video_group'] = ';'.join(sorted({video_group[v] for v in r['video_candidates'].split(';')}))

    # фолды назначаются группам по клипам с одной группой
    fit = [r for r in rows if ';' not in r['video_group']]
    y = np.array([r['label'] == 'lame' for r in fit], int)
    g = np.array([r['video_group'] for r in fit])
    # выбор сида и тестового фолда только по составу (без моделей): доля видео в тесте
    # ближе к 20% и доля lame в тесте ближе к общей
    n_videos = {grp: n for grp, n in collections.Counter(video_group.values()).items()}
    lame_all = y.mean()
    best = None
    for seed in SEEDS:
        folds = list(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed).split(np.zeros(len(fit)), y, g))
        for k, (_, te) in enumerate(folds):
            share = sum(n_videos[grp] for grp in set(g[te])) / len(video_group)
            score = abs(share - 1 / N_SPLITS) + abs(y[te].mean() - lame_all)
            if best is None or score < best[0]:
                best = (score, seed, k, folds)
    _, seed, test_fold, folds = best
    fold_of_group = {}
    for k, (_, te) in enumerate(folds):
        fold_of_group.update({grp: k for grp in g[te]})
    # тестовый фолд получает номер TEST_FOLD
    fold_of_group = {grp: (TEST_FOLD if k == test_fold else (k if k != TEST_FOLD else test_fold))
                     for grp, k in fold_of_group.items()}
    for grp in set(video_group.values()) - set(fold_of_group):   # группы без собственных клипов
        fold_of_group[grp] = (TEST_FOLD + 1) % N_SPLITS
    cv_map = {k: i for i, k in enumerate(k for k in range(N_SPLITS) if k != TEST_FOLD)}
    for r in rows:
        ks = {fold_of_group[grp] for grp in r['video_group'].split(';')}
        if len(ks) > 1:
            r['split'], r['cv_fold'] = 'excluded', ''
        else:
            k = ks.pop()
            r['split'] = 'test' if k == TEST_FOLD else 'train'
            r['cv_fold'] = '' if k == TEST_FOLD else str(cv_map[k])

    # ---- проверки утечек ----
    split_of_group, split_of_video = {}, collections.defaultdict(set)
    for r in rows:
        if r['split'] == 'excluded':
            continue
        for grp in r['video_group'].split(';'):
            assert split_of_group.setdefault(grp, r['split']) == r['split'], grp
        for v in r['video_candidates'].split(';'):
            split_of_video[v].add(r['split'])
    for v in video_group:   # видео без клипов в train/test
        split_of_video.setdefault(v, {'test' if fold_of_group[video_group[v]] == TEST_FOLD else 'train'})
    leaked = [v for v, s in split_of_video.items() if len(s) > 1]
    assert not leaked, f'видео и в обучении, и в тесте: {leaked}'
    split_of_clip = {(r['dataset'], r['clip_id']): r['split'] for r in rows}
    cross = collections.Counter()
    for p in pairs:
        a = split_of_clip[('black_background', p['black_background_clip_id'])]
        b = split_of_clip[('standard_cropping', p['standard_cropping_clip_id'])]
        state = 'excluded' if 'excluded' in (a, b) else ('same' if a == b else 'crossed')
        cross[(p['match_confidence'], state)] += 1
    for conf in ANCHOR_CONF:
        assert cross[(conf, 'crossed')] == 0, f'пара {conf} разделена'
    cv_of_video = collections.defaultdict(set)
    for r in rows:
        if r['split'] == 'train':
            for v in r['video_candidates'].split(';'):
                cv_of_video[v].add(r['cv_fold'])
    assert all(len(s) == 1 for s in cv_of_video.values()), 'видео в двух фолдах CV'

    fields = ['dataset', 'clip_id', 'label', 'included_in_analysis', 'source_video', 'video_candidates',
              'video_method', 'video_group', 'split', 'cv_fold']
    rows.sort(key=lambda r: (r['dataset'], r['clip_id']))

    def write(name, rs, cols):
        with open(os.path.join(out, name), 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, cols, extrasaction='ignore', lineterminator='\n')
            w.writeheader()
            w.writerows(rs)

    write('zenodo_clips.csv', rows, fields)
    write('zenodo_test.csv', [r for r in rows if r['split'] == 'test'],
          ['dataset', 'clip_id', 'label', 'video_group', 'video_candidates'])
    vrows = [dict(video_id=v, video_group=video_group[v], split=split_of_video[v].pop())
             for v in sorted(video_group)]
    write('zenodo_videos.csv', vrows, ['video_id', 'video_group', 'split'])

    # ---- отчёт (на экран и в zenodo_split_report.txt) ----
    lines = []

    def say(*a):
        lines.append(' '.join(str(x) for x in a))

    say(f'StratifiedGroupKFold({N_SPLITS}), seed {seed}, тестовый фолд {test_fold}')
    say(f'опоры {len(anchors)}, оставлено {len(kept)}, отброшено {len(dropped)}:')
    say('  ' + ', '.join(f'{cid}->{v} ({c})' for _, v, c, cid in dropped))
    say('привязка клипов стандартной обрезки:',
        dict(collections.Counter(r['video_method'] for r in rows if r['dataset'] == 'standard_cropping')))
    sizes = collections.Counter(video_group.values())
    say(f'видео {len(video_group)}, групп {len(sizes)}, крупнейшая {max(sizes.values())} видео')
    vs = collections.Counter(r['split'] for r in vrows)
    say(f"видео: train {vs['train']}, test {vs['test']} ({vs['test'] / len(vrows):.1%})")
    say('пары сопоставления (уверенность, состояние):', dict(sorted(cross.items())))
    say()
    say(f"{'набор':<18}{'часть':<9}{'healthy':>8}{'lame':>6}{'всего':>7}{'lame%':>7}{'видео':>7}  | в анализе h/l")
    for ds in ['standard_cropping', 'black_background']:
        for sp in ['train', 'test', 'excluded']:
            rs = [r for r in rows if r['dataset'] == ds and r['split'] == sp]
            if not rs:
                continue
            c = collections.Counter(r['label'] for r in rs)
            ci = collections.Counter(r['label'] for r in rs if r['included_in_analysis'] == 'True')
            nv = len({v for r in rs for v in r['video_candidates'].split(';')})
            say(f"{ds:<18}{sp:<9}{c['healthy']:>8}{c['lame']:>6}{len(rs):>7}{c['lame'] / len(rs):>7.1%}{nv:>7}"
                f"  | {ci['healthy']}/{ci['lame']}")
    say()
    say('фолды CV в обучении (клипы healthy/lame, оба набора):')
    for k in range(N_SPLITS - 1):
        c = collections.Counter(r['label'] for r in rows if r['cv_fold'] == str(k))
        ng = len({r['video_group'] for r in rows if r['cv_fold'] == str(k)})
        say(f'  fold {k}: {c["healthy"]}/{c["lame"]}, групп {ng}')
    with open(os.path.join(out, 'zenodo_test.csv'), 'rb') as f:
        say('sha256 zenodo_test.csv:', hashlib.sha256(f.read()).hexdigest())
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out, 'zenodo_split_report.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    sys.stdout.buffer.write(text.encode('utf-8'))

if __name__ == '__main__':
    main()
