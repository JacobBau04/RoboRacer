"""TRIMODAL side experiment: per run, how often the modes were active, which mode, how often it
switched, and the sample counts. Usage: python tri_summary.py <run_dir> [...]"""
import json
import sys

import numpy as np

for d in sys.argv[1:]:
    z = np.load(f'{d}/raw.npz')
    meta = json.load(open(f'{d}/meta.json'))
    fields = meta['mppi']['stats_fields']
    st = z['stats']
    col = {f: st[:, 1 + i] for i, f in enumerate(fields) if 1 + i < st.shape[1]}
    if 'tri_on' not in col:
        print(f'{d}: no trimodal fields')
        continue
    on = col['tri_on'] > 0.5
    mode = col['tri_mode'].astype(int)
    m_on = mode[on]
    switches = int(np.sum((np.diff(mode) != 0) & on[1:] & on[:-1]))
    res = json.load(open(f'{d}/results.json'))
    enc = res['opponents'].get('A', {}).get('encounters') or 0
    share = {n: float(np.mean(m_on == k)) * 100 if len(m_on) else 0 for k, n in ((0, 'behind'), (1, 'left'), (2, 'right'))}
    n_cols = [c for c in ('tri_n_behind', 'tri_n_left', 'tri_n_right') if c in col]
    counts = {c[6:]: float(np.mean(col[c][on])) if on.any() else 0 for c in n_cols}
    print(f"{d.split('/')[-1]}: active {100 * on.mean():.0f}% of callbacks; when active: behind {share['behind']:.0f}%, "
          f"left {share['left']:.0f}%, right {share['right']:.0f}%; switches {switches} "
          f"({switches / enc:.1f} per encounter); mean samples per mode {counts}" if enc else
          f"{d.split('/')[-1]}: active {100 * on.mean():.0f}%; switches {switches}; modes {share}")
