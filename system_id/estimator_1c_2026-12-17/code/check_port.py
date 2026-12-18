"""Check that the car's estimator 1C (RoboRacer/state_estimation: model_1c.py + ekf1c_core.py, one message at a time)
is the filter this study scored (jf.py, batched over pieces).

    python check_port.py --data <data> [--repo <RoboRacer>] [--pieces 724] [--write-network]

1. exact: on development pieces, the same events in the same order -> the posterior after every event must agree
   (h_max = inf: two Euler sub-steps per interval, as jf.py). With and without the network.
2. live setting (h_max = 10 ms: longer intervals get more sub-steps): how much that changes the posterior.
3. writes a golden case for the repo's unit test (results/golden_1c.json) and, with --write-network, the network as
   JSON for the car (state_estimation/config/ekf1c_residual.json, from results/nn/M6-st_all_s0.npz).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import compare as C
import data
import jf

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')


def repo_modules(repo):
    sys.path.insert(0, os.path.join(repo, 'state_estimation'))
    from state_estimation import ekf1c_core, model_1c
    return model_1c, ekf1c_core


def params_from_study(M):
    sp = C.load('speed_params.json')['M6']['all']
    q = C.load('yaw.json')['st']['params']
    return M.Params1C(ku=sp['ku'], ta=sp['ta'], td_speed=sp['td'], C_SF=q['C_SF'], C_SR=q['C_SR'], I=q['I'],
                      td_steer=q['td'], d0=q['d0'])


def noise_from_study(core, name):
    src = 'jf_methods_nn.json' if 'NN' in name else 'jf_methods.json'
    n = C.load(src)[name]['noise']
    return core.Noise1C(**{k: n[k] for k in ('sigma_v', 'sigma_w', 'q_v', 'q_z', 'q_b', 'q_r', 'q_beta')})


def study_net(M, repo):
    """The network: (as nn2.Residual for jf.py, as model_1c.Residual for the car's code, where it came from).
    From results/nn/M6-st_all_s0.npz if it is here (the study folder), else from the JSON the car loads (the repo:
    *.npz is not in git), which then also checks the deployed file."""
    from nn2 import Residual
    npz = os.path.join(RES, 'nn', 'M6-st_all_s0.npz')
    if os.path.exists(npz):
        r, src = Residual.load(npz), npz
    else:
        src = os.path.join(repo, 'state_estimation', 'config', 'ekf1c_residual.json')
        j = M.Residual.from_json(src)
        r = Residual(j.mean, j.std, j.layers, j.max_v, j.max_r, 'M6-st')
    return r, M.Residual(r.mean, r.std, r.layers, r.max_v, r.max_r), src


def jf_model(name, nn2_net):
    """The study's filter model for a method, with the network given (not loaded from results/nn)."""
    import dataclasses
    meth = {x.name: x for x in C.methods()}[name]
    if not meth.nn:
        return meth.model('all', 0)
    return dataclasses.replace(meth, nn=None).model('all', 0).with_(residual=nn2_net, name=name)


def run_piece(core, M, d, k, params, noise, net, h_max):
    """Filter1C over piece k of EvPieces d. Returns the state after every event (NaN where padding)."""
    run = d.runs[d.src[k]]
    T, E, Y = d.T[k], d.E[k], d.Y[k]
    f = core.Filter1C(params, noise, net, sub=jf.SUB, h_max=h_max, cmd_timeout=1.0)
    dr, ve = run['drive'], run['vesc']
    ic = iv = 0
    out = np.full((len(T), M.N), np.nan)

    def feed(t):
        nonlocal ic, iv
        while ic < len(dr) and dr[ic, 0] <= t:
            f.add_command(dr[ic, 0], dr[ic, 1], dr[ic, 2])
            ic += 1
        while iv < len(ve) and ve[iv, 0] <= t:
            f.add_battery(ve[iv, 0], ve[iv, 1])
            iv += 1

    feed(T[0])
    f.init(T[0], Y[0], float(data.hold(run['gyro'], np.array([T[0]]), 1)[0]), keep_pose=False)
    out[0] = f.X
    for j in range(1, len(T)):
        if E[j] < 0:
            break
        feed(T[j])
        f.measure(T[j], 'wheel' if E[j] == 0 else 'gyro', Y[j])
        out[j] = f.X
    return out, f


def compare(core, M, d, rows, name, mm, net, params, noise, h_max):
    nz = C.load('jf_methods_nn.json' if 'NN' in name else 'jf_methods.json')[name]['noise']
    sub = d.take(rows)
    o = jf.run(mm, sub, {k: [v] for k, v in nz.items()}, 'post')
    ref = o['post']                                          # (pieces, events, n); row 0 is never written (zeros)
    errs, t_ev, n_ev = [], 0.0, 0
    for i, k in enumerate(rows):
        t0 = time.perf_counter()
        X, f = run_piece(core, M, d, k, params, noise, net, h_max)
        t_ev += time.perf_counter() - t0
        n_ev += f.c.updates
        ok = np.isfinite(X[:, 0])
        ok[0] = False
        errs.append(np.abs(X[ok] - ref[i, ok]))
    e = np.concatenate(errs)
    return dict(max_abs=dict(zip(M.STATE, e.max(0).tolist())), rms=dict(zip(M.STATE, np.sqrt((e ** 2).mean(0)).tolist())),
                events=int(n_ev), us_per_event=1e6 * t_ev / max(n_ev, 1))


def golden_case(core, M, params, noise, net, mm):
    """A synthetic 1.5-s drive (steering sine, speed steps) through jf.py and through Filter1C: the repo test checks
    Filter1C still gives jf.py's numbers without needing this study's data."""
    rng = np.random.default_rng(0)
    t_w = np.round(np.arange(0.0, 1.5, 0.02) + 0.0013, 6)                     # wheel 50 Hz
    t_g = np.round(np.arange(0.0, 1.5, 0.02) + 0.0107, 6)                     # gyro 50 Hz, offset
    t_c = np.round(np.arange(-0.4, 1.5, 0.08) + 0.003, 6)                     # commands 12.5 Hz
    t_b = np.round(np.arange(-0.4, 1.5, 0.02), 6)
    cmd = np.column_stack([t_c, 3.0 + 0.8 * (t_c > 0.6), 0.25 * np.sin(2 * np.pi * 0.7 * t_c)])
    vb = np.column_stack([t_b, 12.2 - 0.1 * t_b])
    v_meas = 3.0 + 0.5 * np.clip(t_w - 0.65, 0, None) + 0.002 * rng.standard_normal(len(t_w))
    r_meas = 1.6 * np.sin(2 * np.pi * 0.7 * (t_g - 0.12)) + 0.03 * rng.standard_normal(len(t_g))

    class Fake:
        pass
    run = dict(drive=cmd, vesc=np.column_stack([vb[:, 0], vb[:, 1], np.zeros((len(vb), 5))]),
               gyro=np.column_stack([t_g, r_meas]), wheel=np.column_stack([t_w, v_meas]))
    ev = np.concatenate([np.column_stack([t_w, np.zeros(len(t_w)), v_meas]),
                         np.column_stack([t_g, np.ones(len(t_g)), r_meas])])
    ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]
    d = object.__new__(jf.EvPieces)
    d.runs, d.names = [run], ['synthetic']
    d.T, d.E, d.Y = ev[None, :, 0], ev[None, :, 1].astype(int), ev[None, :, 2]
    d.src = np.array([0])
    d.WI = np.where(d.E == 0, np.cumsum(d.E == 0, 1) - 1, -1)
    nz = C.load('jf_methods_nn.json')['1C + NN + tyre']['noise']
    ref = jf.run(mm, d, {k: [v] for k, v in nz.items()}, 'post')['post'][0, -1]
    X, _ = run_piece(core, M, d, 0, params, noise, net, np.inf)
    return dict(wheel=np.column_stack([t_w, v_meas]).tolist(), gyro=np.column_stack([t_g, r_meas]).tolist(),
                cmd=cmd.tolist(), vbat=vb.tolist(), r0=float(data.hold(run['gyro'], np.array([t_w[0]]), 1)[0]),
                expected_final=ref.tolist(), filter1c_final=X[-1].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    inside = os.path.join(HERE, '..', '..', '..')               # this folder inside the repo: system_id/<study>/code
    ap.add_argument('--repo', default=inside if os.path.isdir(os.path.join(inside, 'state_estimation'))
                    else os.path.join(HERE, '..', '..', '..', 'RoboRacer'))
    ap.add_argument('--pieces', type=int, default=724, help='development pieces to compare (724 = all)')
    ap.add_argument('--write-network', action='store_true')
    a = ap.parse_args()
    M, core = repo_modules(os.path.abspath(a.repo))
    dev, _ = data.split(a.data)
    d = jf.EvPieces(a.data, dev)
    rows = np.unique(np.linspace(0, len(d.T) - 1, a.pieces).astype(int))
    params = params_from_study(M)
    nn2_net, net, src = study_net(M, os.path.abspath(a.repo))
    print('network from', src)
    out = {}
    for name, nn in (('1C + NN + tyre', net), ('1C + tyre', None)):
        noise = noise_from_study(core, name)
        mm = jf_model(name, nn2_net)
        for label, hm in (('exact (2 sub-steps)', np.inf), ('live (h_max 10 ms)', 0.01)):
            r = compare(core, M, d, rows, name, mm, nn, params, noise, hm)
            out[f'{name}, {label}'] = r
            print(f"{name:16s} {label:20s} max |diff|: v {r['max_abs']['v']:.2e} m/s, r {r['max_abs']['r']:.2e} rad/s, "
                  f"psi {r['max_abs']['psi']:.2e} rad, x {r['max_abs']['x']:.2e} m  ({r['events']} events, "
                  f"{r['us_per_event']:.0f} us/event)")
    g = golden_case(core, M, params, noise_from_study(core, '1C + NN + tyre'), net, jf_model('1C + NN + tyre', nn2_net))
    gd = np.max(np.abs(np.array(g['expected_final']) - np.array(g['filter1c_final'])))
    print(f'golden synthetic case: max |Filter1C - jf.py| = {gd:.2e}')
    out['golden_max_abs'] = float(gd)
    with open(os.path.join(RES, 'check_port.json'), 'w') as f:
        json.dump(out, f, indent=1)
    gpath = os.path.join(RES, 'golden_1c.json')
    with open(gpath, 'w') as f:
        json.dump(g, f)
    if not a.write_network:
        return
    if not src.endswith('.npz'):
        sys.exit('--write-network needs results/nn/M6-st_all_s0.npz (run nn2.py)')
    # the network for the car
    meta = dict(name='1C + NN + tyre residual network (M6-st, all development runs, seed 0)',
                trained_on='23 development runs of 2026-12-06 (locked test runs 11-26-53, 16-43-42, 19-07-41 not used)',
                base_model='speed M6 + acceleration bias, yaw single-track tyres (st)', made='2026-12-17',
                source='1C_dynamics_pack results/nn/M6-st_all_s0.npz (nn2.py)',
                inputs='v, u - v, r, d, v r, a base, dr base, d - d(-40 ms), d - d(-80 ms), u - u(-80 ms), vbat',
                outputs='added dv/dt [m/s^2] = max_v tanh(o0), added dr/dt [rad/s^2] = max_r tanh(o1)')
    net.meta = meta
    jpath = os.path.join(os.path.abspath(a.repo), 'state_estimation', 'config', 'ekf1c_residual.json')
    net.to_json(jpath)
    back = M.Residual.from_json(jpath)
    F = np.random.default_rng(1).normal(size=(50, len(M.FEATURES))) * net.std + net.mean
    print('network JSON round trip: max |diff|', max(np.abs(np.array(net(F)) - np.array(back(F))).max(), 0.0), '->', jpath)


if __name__ == '__main__':
    main()
