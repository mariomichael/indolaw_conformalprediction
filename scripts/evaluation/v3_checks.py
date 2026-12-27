"""Verified v3 checks on archived predictions and the local indo-law release."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parents[2]


def checks():
    from common import ARCHIVE, CATS, EDGES, SEEDS, cat_from_pred, load_primary, save_csv
    from data.case_search import section, xml_records
    from evaluation.revision_checks import aligned_cases

    runs = load_primary()
    labels = pd.read_csv(ARCHIVE['charge_labels']).set_index('doc_id')
    ids = pd.read_csv(ARCHIVE['outer_splits'] / 'split_seed42.csv').doc_id
    assert ids.is_unique and labels.index.is_unique
    cleaned_ids = set(ids)
    days = labels.days
    unmatched = cleaned_ids.difference(days.index)
    print('Cleaned IDs absent from the separate charge export:', len(unmatched))
    year = {}
    seen = set()
    life, review = [], []
    first = runs[42]
    y, point = first['y_te'], first['g_te']
    lo, hi = first['lo']['MSCN', .9], first['hi']['MSCN', .9]
    outside = np.flatnonzero((y < lo) | (y > hi))
    ordered = outside[np.argsort(-abs(y[outside] - point[outside]))[:20]]
    selected = {first['doc_id'][i]: (rank, i) for rank, i in enumerate(ordered, 1)}
    for root in xml_records(Path(os.environ['THESIS_CORPUS'])):
        key = root.get('id')
        if key not in cleaned_ids:
            continue
        assert key not in seen
        seen.add(key)
        duration = int(root.get('lama_hukuman'))
        if key in days.index:
            assert duration == days[key]
        header = section(root, 'kepala_putusan')
        match = re.search(r'\bpid(?:[a-z]*|\s+[a-z]+){0,3}\s+((?:19|20)\d{2})\b', header)
        if match and int(match[1]) <= 2019:
            year[key] = int(match[1])
        if duration == 8000 or key in selected:
            ruling = section(root, 'amar_putusan')
            life_term = bool(re.search(r'\bseumur\s+hidup\b', ruling))
            if duration == 8000:
                life.append(dict(operative_life=life_term, disposition=root.get('amar')))
            if key in selected:
                rank, i = selected[key]
                assert np.isclose(y[i] * 360, duration)
                review.append(dict(rank=rank, days=duration, direction='above' if y[i] > hi[i] else 'below',
                                   point=point[i], lower=lo[i], upper=hi[i],
                                   acquittal_release='membebaskan terdakwa' in ruling and 'dibebaskan dari tahanan' in ruling,
                                   life=life_term))
    assert len(seen) == len(ids) and len(review) == 20
    reviewed = pd.DataFrame(review).sort_values('rank')
    save_csv(reviewed, 'v3_misses.csv')
    # Keep the lookup local. The manual review is keyed by rank in the published CSV.
    save_csv(pd.DataFrame([dict(rank=rank, doc_id=key) for key, (rank, _) in selected.items()]),
             'local_review_keys.csv')
    life_counts = pd.DataFrame(life).value_counts().reset_index(name='count')
    save_csv(life_counts, 'v3_life.csv')
    print('Life codes',len(life),life_counts.to_dict('records'))
    print('Review', reviewed.groupby('direction').size().to_dict(),reviewed.loc[reviewed.acquittal_release,'days'].tolist())
    print('Ranks',reviewed[['rank','direction','days']].to_dict('records'))
    temporal, widths, crossing, diagnostics = [], [], [], []
    for seed in SEEDS:
        r = runs[seed]
        y, point = r['y_te'], r['g_te']
        lo, hi = r['lo']['MSCN', .9], r['hi']['MSCN', .9]
        covered = (lo <= y) & (y <= hi)
        width = hi - lo
        cal_ids = aligned_cases(seed, r)[1]
        early = np.array([0 < year.get(k, 0) <= 2015 for k in cal_ids])
        late = np.array([2016 <= year.get(k, 0) <= 2019 for k in r['doc_id']])
        # Match both the cases and the point predictions. No fitting or recalibration.
        temporal.append(dict(seed=seed, early_cal=int(early.sum()), original_cal=len(cal_ids),
                             test=int(late.sum()), covered=int(covered[late].sum()),
                             coverage=covered[late].mean(), width=width[late].mean(),
                             full_coverage=covered.mean(), full_width=width.mean()))
        crossed = ((lo[:, None] < EDGES) & (hi[:, None] >= EDGES)).any(axis=1)
        crossing.append(dict(seed=seed, test=len(y), crossing=int(crossed.sum()), share=crossed.mean()))
        moderate = cat_from_pred(point) == CATS[2]
        for label, mask in [('through_3', width <= 3), ('3_to_3.08', (width > 3) & (width <= 3.08)),
                             ('3.08_to_3.10', (width > 3.08) & (width <= 3.10)), ('through_3.10', width <= 3.10),
                             ('moderate', moderate), ('moderate_in_3.08_to_3.10', moderate & (width > 3.08) & (width <= 3.10))]:
            widths.append(dict(seed=seed, subset=label, intervals=int(mask.sum()), covered=int((mask & covered).sum()),
                               share_all=(mask & covered).mean()))
        for label in CATS:
            mask = r['cat_te'] == label
            k, n = int((mask & covered).sum()), int(mask.sum())
            diagnostics.append(dict(seed=seed, group=label, n=n, covered=k,
                                    p_two_sided=binomtest(k, n, .9, alternative='two-sided').pvalue))
    for name, rows in [('temporal_reference', temporal), ('widths', widths), ('crossing', crossing), ('group_check', diagnostics)]:
        save_csv(pd.DataFrame(rows), f'v3_{name}.csv')
    print(pd.DataFrame(temporal).to_string(index=False))
    print(pd.DataFrame(widths).to_string(index=False))
    print(pd.DataFrame(crossing).to_string(index=False))
    print('Diagnostic tests',len(diagnostics))
    return year


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(THESIS_ARCHIVE=str(args.archive.resolve(strict=True)),
                      THESIS_CORPUS=str(args.corpus.resolve(strict=True)),
                      THESIS_RESULTS=str(args.out.resolve()), THESIS_CONFIG=str(HERE / 'config.toml'))
    sys.path.insert(0, str(HERE / 'scripts'))
    checks()


if __name__ == '__main__':
    cli()

