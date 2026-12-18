"""Compare whole state estimators: 1A / 1C, with and without the tyre model, with and without the residual network.

    python compare.py --data <data> ladder     # every speed model inside the filter -> jf_ladder.json, choice.json
    python compare.py --data <data> yaw        # every yaw model inside the filter (speed model = the ladder's choice)
    python nn2.py     --data <data>            # the residual networks (needs ladder + yaw)
    python compare.py --data <data> methods    # the estimator table, cross-validated, + sensor dropout
    python compare.py --data <data> final      # the LOCKED test runs. Once, after every choice is made

Fair by construction:
- every number on the development runs is cross-validated over whole runs: the physics parameters and the networks used
  on a fold were fitted without that fold's runs;
- every method gets its own noise settings by maximum likelihood (one fixed setting would favour whichever model it
  happened to suit). Exceptions, on purpose: '1A (car)' and '1C (repo)' keep the settings they have today;
- the winner of each stage is picked by a rule fixed in advance, on the development runs only.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np                                            # noqa: E402

import data                                                   # noqa: E402
import fit_ladder as fl                                       # noqa: E402
import jf                                                     # noqa: E402
from yaw_models import YAW                                    # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
CAR_1A = dict(sigma_v=0.025, q_v=1.0, q_z=4.0, q_b=1e-6, sigma_w=0.03, q_r=0.16, q_beta=1e-6)   # ekf1 + prep.yaml
REPO_1C = dict(sigma_v=0.025, q_v=0.02, q_z=1.0, q_b=1e-6, sigma_w=0.03, q_r=0.3, q_beta=1e-6)  # shadow_accel docstring
# complexity for the selection rule: fitted parameters + internal states
COMPLEX = dict(M0=0, CA=1, M1=1, M1d=2, M2=4, M3=5, M4=7, M5=8, M5c=8, M6=4, M6c=8, M7=7, R1=4, R1c=6, gym=0)
SEEDS = (0, 1, 2)


def load(name, default=None):
    p = os.path.join(RES, name)
    if name == 'jf_methods.json' and os.path.exists(os.path.join(RES, 'jf_methods_nn.json')):
        a = json.load(open(p)) if os.path.exists(p) else {}
        return {**a, **json.load(open(os.path.join(RES, 'jf_methods_nn.json')))}
    return json.load(open(p)) if os.path.exists(p) else default


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    json.dump(obj, open(os.path.join(RES, name), 'w'), indent=1)


def winner():
    c = load('choice.json', {})
    return c.get('speed', 'M6'), c.get('bias', False)


@dataclass
class Method:
    name: str
    speed: str
    yaw: str
    bias: bool = False
    nn: str = None                                            # residual network base key, see nn2.py
    noise: dict = None                                        # None: tuned
    note: str = ''
    current: bool = False                                     # motor current as a third sensor

    def model(self, fold='all', seed=0, pose=True):
        sp = load('speed_params.json', {})
        p = sp.get(self.speed, {}).get(str(fold), {})
        y = load('yaw.json', {}).get(self.yaw, {})
        q = y.get('fold_params', {}).get(str(fold), y.get('params', {})) if fold != 'all' else y.get('params', {})
        q = {**YAW[self.yaw].fixed, **q}
        res = None
        if self.nn:
            from nn2 import Residual
            res = Residual.load(os.path.join(RES, 'nn', f'{self.nn}_{fold}_s{seed}.npz'))
        cur = load('current_cal.json') if self.current else None
        return jf.Model(self.speed, p, self.yaw, q, bias=self.bias, pose=pose, residual=res, name=self.name, cur=cur)


def calibrate_current(data_dir, runs):
    """Motor current as a sensor of acceleration: least squares I = alpha a + beta v + gamma on clean driving, with a
    from the smoothed wheel speed (smoothing both ways is fine for a calibration; the filter itself stays causal)."""
    A, b = [], []
    for name in runs:
        r = data.load_run(data_dir, name)
        w, ve = r['wheel'], r['vesc']
        t = np.arange(w[0, 0] + 1, w[-1, 0] - 1, 0.02)
        if len(t) < 100:
            continue
        v = np.convolve(np.interp(t, w[:, 0], w[:, 1]), np.ones(5) / 5, 'same')
        a = np.gradient(v, t)
        ok = np.interp(t, r['ok_t'], r['ok_m'].astype(float)) > 0.999
        m = ok & (v > 0.5)
        m[:5], m[-5:] = False, False
        A.append(np.column_stack([a[m], v[m], np.ones(m.sum())]))
        b.append(np.interp(t[m], ve[:, 0], ve[:, 2]))
    A, b = np.concatenate(A), np.concatenate(b)
    co, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ co
    return dict(alpha=float(co[0]), beta=float(co[1]), gamma=float(co[2]), rms_A=float(np.sqrt(np.mean(res ** 2))),
                r2=float(1 - np.var(res) / np.var(b)), n=int(len(b)))


def methods():
    W, B = winner()
    rows = [
        Method('1A (car)', 'CA', 'hold', noise=CAR_1A, note='1A as configured on the car (its own noise settings)'),
        Method('1A', 'CA', 'hold', note="1A's model: constant acceleration and yaw rate, noise tuned"),
        Method('1A + tyre', 'CA', 'st', note="1A's speed model + the tyre yaw model"),
        Method('1A + NN', 'CA', 'hold', nn='CA-hold', note='1A + residual network'),
        Method('1A + NN + tyre', 'CA', 'st', nn='CA-st', note='1A + tyre yaw model + residual network'),
        Method('1C (repo)', 'gym', 'kin1C', noise=REPO_1C, note="1C as in the repo: the simulator's speed controller"),
        Method('1C', W, 'kinfit', bias=B, note=f'1C with {W} and the fitted kinematic yaw model'),
        Method('1C + tyre', W, 'st', bias=B, note=f'1C with {W} and the tyre yaw model'),
        Method('1C + NN', W, 'kinfit', bias=B, nn=f'{W}-kinfit', note='1C + residual network'),
        Method('1C + NN + tyre', W, 'st', bias=B, nn=f'{W}-st', note='1C + tyre yaw model + residual network'),
        Method('1C + tyre (team values)', W, 'st_team', bias=B, note="tyre values of the 12-06 MPPI refit, not refitted"),
    ]
    if not B:
        rows.append(Method('1C + bias + tyre', W, 'st', bias=True,
                           note='+ a slowly drifting acceleration bias: the classical rival to the network'))
    rows.append(Method('1C + tyre + current', W, 'st', bias=B, current=True,
                       note='+ motor current as a third sensor (force ~ current): use a sensor you already have'))
    return rows


# ------------------------------------------------------------------------------------------------ workers
_G = {}


def _init(data_dir, final=False):
    _G['data_dir'] = data_dir
    dev, test = data.split(data_dir)
    _G['dev'] = jf.EvPieces(data_dir, dev)
    if final:
        _G['test'] = jf.EvPieces(data_dir, test)
    w = data.windows(data_dir, dev, every=0.1)
    f = data.folds(w)
    _G['win'], _G['wfold'] = w, f
    fold_of = {w.names[r]: int(f[np.flatnonzero(w.run == r)[0]]) for r in np.unique(w.run)}
    _G['pfold'] = np.array([fold_of.get(n, -1) for n in _G['dev'].run_names])


def _fit_speed(a):
    m, f = a
    w, fold, spec = _G['win'], _G['wfold'], jf.SPEED[m]
    tr = w.take(np.flatnonzero((fold != f) if f >= 0 else np.ones(len(w), bool))[::3])
    return m, f, fl.fit(spec, tr) if spec.p0 else {}


def merge(outs):
    """Concatenate 'score' / 'dropout' outputs of several folds (pieces are disjoint)."""
    res = dict(nu=np.concatenate([o['nu'] for o, _ in outs], 1), S=np.concatenate([o['S'] for o, _ in outs], 1),
               kind=np.concatenate([o['kind'] for o, _ in outs], 0))
    for key in ('ahead', 'dropout'):
        if key in outs[0][0]:
            parts = []
            for o, rows in outs:
                a = dict(o[key])
                a['rows'] = rows[a['rows']]
                parts.append(a)
            res[key] = {k: ({kk: np.concatenate([p[k][kk] for p in parts]) for kk in parts[0][k]}
                            if isinstance(parts[0][k], dict) else np.concatenate([p[k] for p in parts]))
                        for k in parts[0]}
    return res


def pieces(meth, which='dev'):
    """The pieces for a method: the same pieces, with the motor-current samples added if the method uses them."""
    if not meth.current:
        return _G[which]
    key = which + '_cur'
    if key not in _G:
        dev, test = data.split(_G['data_dir'])
        _G[key] = jf.EvPieces(_G['data_dir'], dev if which == 'dev' else test, current=True)
        assert np.allclose(_G[key].T[:, 0], _G[which].T[:, 0])
    return _G[key]


def cv(method, noise, d, pfold, seed=0, mode='score'):
    outs = []
    for f in range(data.N_FOLDS):
        rows = np.flatnonzero(pfold == f)
        m = method.model(f, seed)
        outs.append((jf.run(m, d.take(rows), {k: [x] for k, x in noise.items()}, mode), rows))
    return merge(outs)


def per_run(o, d):
    names = d.run_names[o['ahead']['rows']]
    a, corner = o['ahead']['held'], o['ahead']['rmax'] > 1.0
    out = {}
    for r in np.unique(names):
        m = names == r
        out[r] = dict(n=int(m.sum()), v60=float(np.sqrt(np.mean(a['v'][m, 0] ** 2))),
                      v200=float(np.sqrt(np.mean(a['v'][m, 2] ** 2))),
                      psi200_c=float(np.rad2deg(np.sqrt(np.mean(a['psi'][m & corner, 2] ** 2)))) if (m & corner).sum() else None,
                      pos200=float(np.sqrt(np.mean(a['pos'][m, 2] ** 2))))
    return out


def drop_summary(o):
    dr = o['dropout']
    out = {}
    for D in jf.DROPS:
        m = dr['D'] == D
        out[str(D)] = dict(v=float(np.sqrt(np.mean(dr['v'][m] ** 2))), r=float(np.sqrt(np.mean(dr['r'][m] ** 2))),
                           psi_deg=float(np.rad2deg(np.sqrt(np.mean(dr['psi'][m] ** 2)))),
                           pos_cm=float(100 * np.sqrt(np.mean(dr['pos'][m] ** 2))),
                           nees=float(np.mean(dr['nees'][m])), n=int(m.sum()))
    return out


def curves(o):
    """Error against prediction time (held commands), for the plots: v [m/s], heading in corners [deg], position [m]."""
    a, corner = o['ahead'], o['ahead']['rmax'] > 1.0
    out = {}
    for k in ('held', 'known'):
        e = a[k]
        out[k] = dict(v=np.sqrt(np.mean(e['v'] ** 2, 0)).tolist(),
                      psi_c=np.rad2deg(np.sqrt(np.mean(e['psi'][corner] ** 2, 0))).tolist(),
                      r=np.sqrt(np.mean(e['r'] ** 2, 0)).tolist(),
                      pos=np.sqrt(np.mean(e['pos'] ** 2, 0)).tolist())
    return out


def _speed_job(m):
    d, pf = _G['dev'], _G['pfold']
    meth = Method(m if isinstance(m, str) else m[0], m if isinstance(m, str) else m[1], 'hold',
                  bias=not isinstance(m, str))
    noise = jf.tune(meth.model('all'), d, parts=('speed',))
    o = cv(meth, noise, d, pf)
    s = jf.summary(o)
    return meth.name, dict(noise=noise, score=s, per_run=per_run(o, d), curves=curves(o))


def _yaw_job(y):
    d, pf = _G['dev'], _G['pfold']
    W, B = winner()
    lad = load('jf_ladder.json')
    meth = Method(y, W, y, bias=B)
    noise = jf.tune(meth.model('all'), d, base=lad[W + (' + bias' if B else '')]['noise'], parts=('yaw',))
    o = cv(meth, noise, d, pf)
    return y, dict(noise=noise, score=jf.summary(o), per_run=per_run(o, d), curves=curves(o))


def _method_job(name):
    meth = {m.name: m for m in methods()}[name]
    d, pf = pieces(meth), _G['pfold']
    noise = meth.noise
    if noise is None:
        lad, yaw = load('jf_ladder.json'), load('jf_yaw.json')
        base = dict(lad.get(meth.speed + (' + bias' if meth.bias else ''), {}).get('noise', {}))
        base.update({k: v for k, v in yaw.get(meth.yaw, {}).get('noise', {}).items()
                     if k in ('sigma_w', 'q_r', 'q_beta')})
        parts = ('yaw',)
        if meth.current:                                      # the current changes what the speed noise should be
            parts = ('current', 'speed', 'current', 'yaw')
        if meth.nn:                                           # start from the same estimator without the network
            twin = load('jf_methods.json', {}).get(name.replace(' + NN', ''), {}).get('noise')
            noise = jf.tune(meth.model('all'), d, base=twin or base, parts=('speed', 'yaw'), local=True)
        else:
            noise = jf.tune(meth.model('all'), d, base=base, parts=parts)
    seeds = SEEDS if meth.nn else (0,)
    rep = dict(noise=noise, note=meth.note, seeds={})
    for s in seeds:
        o = cv(meth, noise, d, pf, seed=s)
        rep['seeds'][str(s)] = dict(score=jf.summary(o), known=jf.summary(o, 'known'), per_run=per_run(o, d),
                                    curves=curves(o))
    o = cv(meth, noise, d, pf, seed=0, mode='dropout')
    rep['dropout'] = drop_summary(o)
    return name, rep


def _final_job(name):
    meth = {m.name: m for m in methods()}[name]
    d = pieces(meth, 'test')
    noise = load('jf_methods.json')[name]['noise']
    m = meth.model('all', 0)
    one = {k: [x] for k, x in noise.items()}
    o = jf.run(m, d, one, 'score')
    od = jf.run(m, d, one, 'dropout')
    return name, dict(score=jf.summary(o), known=jf.summary(o, 'known'), per_run=per_run(o, d), curves=curves(o),
                      dropout=drop_summary(od))


def _final_speed_job(name):
    """The brief's stage 4: speed models alone (yaw = hold), on the locked runs, with their development noise."""
    meth = Method(name, name.split(' ')[0], 'hold', bias='bias' in name)
    noise = load('jf_ladder.json')[name]['noise']
    o = jf.run(meth.model('all'), _G['test'], {k: [x] for k, x in noise.items()}, 'score')
    return name, dict(score=jf.summary(o), per_run=per_run(o, _G['test']))


def pick(results, key='v60', complexity=COMPLEX, tol=0.10):
    """The rule fixed in advance: the SIMPLEST model within 10 % of the best at 60 ms."""
    best = min(r['score'][key] for r in results.values())
    ok = [m for m, r in results.items() if r['score'][key] <= (1 + tol) * best]
    return min(ok, key=lambda m: (complexity.get(m, 99), results[m]['score'][key])), best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('stage', choices=('ladder', 'yaw', 'methods', 'final'))
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument('--out', default='jf_methods.json', help='methods stage: results file (merged at every save)')
    a = ap.parse_args()
    final = a.stage == 'final'
    if a.stage == 'methods' and load('current_cal.json') is None:
        cal = calibrate_current(a.data, data.split(a.data)[0])
        save('current_cal.json', cal)
        print('motor current calibration (development runs):', cal, flush=True)
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.data, final)) as ex:
        if a.stage == 'ladder':
            models = [m for m in jf.SPEED if m != 'gym']
            fits = list(ex.map(_fit_speed, [(m, f) for m in jf.SPEED for f in list(range(data.N_FOLDS)) + [-1]]))
            sp = {}
            for m, f, p in fits:
                sp.setdefault(m, {})[str(f) if f >= 0 else 'all'] = p
            save('speed_params.json', sp)
            jobs = models + [('M6 + bias', 'M6'), ('M7 + bias', 'M7')]
            rep = dict(ex.map(_speed_job, jobs))
            for m in models + ['M6 + bias', 'M7 + bias']:
                s = rep[m]['score']
                print(f"{m:10s} innov {1000 * s['innov_v']:5.1f}  60 ms {1000 * s['v60']:5.1f}  100 ms {1000 * s['v100']:5.1f}"
                      f"  200 ms {1000 * s['v200']:5.1f} mm/s  NIS {s['nis_v']:.2f}  | {rep[m]['noise']}", flush=True)
            cx = dict(COMPLEX, **{'M6 + bias': 5, 'M7 + bias': 8})
            win, best = pick(rep, complexity=cx)
            print(f'rule: simplest within 10 % of the best at 60 ms ({1000 * best:.1f} mm/s) -> {win}')
            save('jf_ladder.json', rep)
            save('choice.json', dict(load('choice.json', {}), speed=win.split(' ')[0], bias='bias' in win))
        elif a.stage == 'yaw':
            rep = dict(ex.map(_yaw_job, list(YAW)))
            for y, r in rep.items():
                s = r['score']
                print(f"{y:8s} gyro innov {s['innov_r']:.3f} NIS {s['nis_r']:.2f} | heading corners 60/100/200 ms "
                      f"{s['psi60_c']:.2f} {s['psi100_c']:.2f} {s['psi200_c']:.2f} deg | yaw rate 200 ms {s['r200']:.3f} | "
                      f"position 200 ms {100 * s['pos200']:.2f} cm | {r['noise']}", flush=True)
            save('jf_yaw.json', rep)
        elif a.stage == 'methods':
            names = a.only or [m.name for m in methods()]
            for n, r in ex.map(_method_job, names):
                rep = load(a.out, {})                         # merge at save time: other runs may write too
                rep[n] = r
                s = r['seeds']['0']['score']
                print(f"{n:24s} v60 {1000 * s['v60']:5.1f} v200 {1000 * s['v200']:5.1f} mm/s | heading corners 60/200 "
                      f"{s['psi60_c']:.2f} {s['psi200_c']:.2f} deg | pos 200 {100 * s['pos200']:.2f} cm | 1 s dropout "
                      f"{r['dropout']['1.0']['psi_deg']:.2f} deg {r['dropout']['1.0']['pos_cm']:.1f} cm", flush=True)
                save(a.out, rep)
        else:
            W, B = winner()
            sp = dict(ex.map(_final_speed_job, ['M0', 'CA', 'M6', W + (' + bias' if B else '')]))
            for n, r in sp.items():
                s = r['score']
                print(f"speed model {n:10s} v60 {1000 * s['v60']:5.1f}  v100 {1000 * s['v100']:5.1f}  "
                      f"v200 {1000 * s['v200']:5.1f} mm/s", flush=True)
            save('jf_final_speed.json', sp)
            rep = dict(ex.map(_final_job, a.only or [m.name for m in methods()]))
            for n, r in rep.items():
                s = r['score']
                print(f"{n:24s} v60 {1000 * s['v60']:5.1f} v200 {1000 * s['v200']:5.1f} mm/s | heading corners 60/200 "
                      f"{s['psi60_c']:.2f} {s['psi200_c']:.2f} deg | pos 200 {100 * s['pos200']:.2f} cm", flush=True)
            save('jf_final.json', dict(load('jf_final.json', {}), **rep))


if __name__ == '__main__':
    main()
