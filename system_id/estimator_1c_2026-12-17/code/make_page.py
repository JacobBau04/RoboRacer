"""The website page (RoboRacer state estimation section), from results/summary.json and results/figures.

    python make_page.py      -> ../web/index.html (standalone), ../web/artifact.html (content only), ../web/figures/
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
WEB = os.path.join(HERE, '..', 'web')
RACE = '2026-12-06_19-07-41'

CSS = """:root{color-scheme:light dark;--bg:light-dark(#ffffff,#101418);--ink:light-dark(#101418,#e9edf1);--ink2:light-dark(#4b5563,#a3acb7);
--line:light-dark(#e3e6ea,#262c33);--slab:#ffd84a;--slate:light-dark(#f2f4f6,#171c21);--a:#6a4ce2;--k:#f47230;--t:#00b894;--nn:#257de0;--g:#8b8f97}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{background:var(--bg);color:var(--ink);font:16.5px/1.6 Manrope,system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;overflow-x:clip}
.band{padding-block:clamp(28px,4vw,64px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
.in{max-width:1180px;margin:0 auto}
.alt{background:var(--slate)}
h1{font-size:clamp(32px,4.6vw,50px);line-height:1.06;font-weight:800;letter-spacing:-.02em;margin:0 0 14px;max-width:22ch}
h2{font-size:clamp(24px,2.6vw,32px);line-height:1.12;font-weight:800;letter-spacing:-.01em;margin:0 0 12px;max-width:30ch}
h3{font-size:17px;margin:22px 0 6px;font-weight:700}
p,li{max-width:68ch}
.lede{font-size:clamp(17px,1.6vw,19px);color:var(--ink2);max-width:64ch;margin:0 0 26px}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:2px;background:var(--line);border:2px solid var(--line);margin:0 0 26px}
.kpis>div{background:var(--bg);padding:16px 18px}
.kpis b{display:block;font-size:clamp(24px,3vw,38px);line-height:1.05;font-weight:800;letter-spacing:-.02em}
.kpis span{display:block;font-size:14px;color:var(--ink2);margin-top:6px}
.kpis .key{background:var(--slab);color:#101418}.kpis .key span{color:#3d3a2a}
figure{margin:0}figure img{display:block;width:100%;height:auto;background:#fff;border:1px solid var(--line);padding:clamp(6px,1.2vw,14px)}
figcaption{font-size:14px;color:var(--ink2);margin-top:8px;max-width:90ch}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:clamp(20px,3vw,44px);align-items:start}
.bar{display:grid;grid-template-columns:minmax(0,13em) minmax(0,1fr) 6.5em;gap:10px;align-items:center;margin:7px 0;font-size:15px}
.bt{background:var(--bg);height:22px;display:block}
.bt i{display:block;height:100%}
.bv{font-variant-numeric:tabular-nums;text-align:right}
.flow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:2px;background:var(--line);border:2px solid var(--line);margin:18px 0}
.flow>div{background:var(--bg);padding:14px 16px}.flow b{display:block;font-size:15px}.flow span{font-size:14px;color:var(--ink2)}
.alt .flow>div{background:var(--bg)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px 10px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
th{font-size:13px;color:var(--ink2);font-weight:600}tr.hl td{font-weight:800}tr.grp td{font-size:13px;color:var(--ink2);font-weight:700;padding-top:16px}
code{font-size:.92em;overflow-wrap:anywhere}
ul{padding-left:1.2em}li{margin:4px 0}
.note{font-size:14px;color:var(--ink2)}
@media(max-width:820px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.two,.flow{grid-template-columns:minmax(0,1fr)}.bar{grid-template-columns:minmax(0,1fr) 5.5em}.bar .bt{grid-column:1/-1;grid-row:2}}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px}.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:10em;text-align:start}.stack td::before{content:attr(data-l);float:inline-start;width:9.5em;margin-inline-start:-10em;white-space:normal;color:var(--ink2)}.stack td:empty{display:none}}"""

STACK_JS = ("<script>new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])')){let i=0,p=c;"
            "while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}})"
            ".observe(document,{childList:true,subtree:true})</script>")
COLOR = {'1A (car)': 'var(--a)', '1A': 'var(--a)', '1A + tyre': 'var(--a)', '1A + NN': 'var(--a)', '1A + NN + tyre': 'var(--a)',
         '1C (repo)': 'var(--g)', '1C': 'var(--k)', '1C + tyre': 'var(--t)', '1C + NN': 'var(--nn)', '1C + NN + tyre': 'var(--nn)',
         '1C + tyre (team values)': 'var(--t)', '1C + tyre + current': 'var(--t)'}
LABEL = {'1A (car)': '1A as configured on the car', '1A': '1A, noise tuned', '1A + tyre': '1A + tyre model',
         '1A + NN': '1A + neural network', '1A + NN + tyre': '1A + tyre model + neural network',
         '1C (repo)': '1C as in the repo (simulator model)', '1C': '1C, kinematic yaw', '1C + tyre': '1C + tyre model',
         '1C + NN': '1C, kinematic yaw + neural network', '1C + NN + tyre': '1C + tyre model + neural network',
         '1C + tyre (team values)': '1C + tyre model, team values', '1C + tyre + current': '1C + tyre model + motor current'}


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def bars(items, fmt, unit=''):
    top = max(v for _, v in items)
    return '\n'.join(f'<div class="bar"><span>{esc(LABEL.get(n, n))}</span><span class="bt"><i style="width:{100 * v / top:.1f}%;'
                     f'background:{COLOR.get(n, "var(--g)")}"></i></span><span class="bv">{fmt(v)}{unit}</span></div>'
                     for n, v in items)


def sgn(x, d=0):
    return f'{x:+.{d}f}'.replace('-', '−')


def build(S):
    R, F = S['rows'], S['final']
    A, C, CT = R['1A'], R['1C'], R['1C + tyre']
    nnf = S['nn_filter'].get('1C + NN + tyre', {})
    d1 = lambda n, k: R[n]['dropout']['1.0'][k]                                 # noqa: E731
    drift_a, drift_c = d1('1A', 'psi_deg'), d1('1C + tyre', 'psi_deg')
    pos_a, pos_c = d1('1A', 'pos_cm'), d1('1C + tyre', 'pos_cm')
    v_gain = 100 * (1 - CT['score']['v60'] / A['score']['v60'])
    h_gain = 100 * (1 - CT['score']['psi200_c'] / A['score']['psi200_c'])
    nn_pos = nnf.get('pos200', {}).get('pct', float('nan'))
    nn_psi = nnf.get('psi200_c', {}).get('pct', float('nan'))
    nn_v = nnf.get('v60', {}).get('pct', float('nan'))
    W = S['choice']['speed'] + (' + bias' if S['choice'].get('bias') else '')
    lad, yw = S['ladder'], S['yaw']
    tp, kp = S['tyre_params'], S['kin_params']
    nn_runs = nnf.get('psi200_c', {}).get('wins', [(0, 0)])
    nn_all_runs = all(w == n for w, n in nn_runs)
    nn_v200 = nnf.get('v200', {}).get('pct', float('nan'))
    cur = R.get('1C + tyre + current', {}).get('score')
    cur_v60 = 100 * (cur['v60'] / CT['score']['v60'] - 1) if cur else float('nan')
    cur_inn = 100 * (cur['innov_v'] / CT['score']['innov_v'] - 1) if cur else float('nan')
    first_sim = first_filt = None
    v1, v1f = (json.load(open(os.path.join(RES, f))) if os.path.exists(os.path.join(RES, f)) else None
               for f in ('residual.json', 'ekf_pack_residual.json'))
    if v1 and v1f:
        k = v1['horizons'].index(0.2)
        first_sim = 100 * (sum(n[k] for n in v1['nn_rms']) / len(v1['nn_rms']) / v1['base_rms'][k] - 1)
        first_filt = 100 * (v1f['M6+NN']['p200'] / v1f['M6']['p200'] - 1)
    wins_a = S['wins'].get('1C + tyre vs 1A', {}).get('psi200_c', (0, 0))

    # table rows (development runs, cross-validated) and the locked test runs
    groups = [('1A: constant acceleration and yaw rate, no commands', ['1A (car)', '1A', '1A + tyre', '1A + NN', '1A + NN + tyre']),
              ('1C: predicts from the speed and steering commands', ['1C (repo)', '1C', '1C + tyre', '1C + NN', '1C + NN + tyre',
                                                                      '1C + tyre (team values)', '1C + tyre + current'])]
    trs = []
    for g, names in groups:
        trs.append(f'<tr class="grp"><td colspan="6">{esc(g)}</td></tr>')
        for n in names:
            if n not in R:
                continue
            s, d = R[n]['score'], R[n]['dropout']['1.0']
            hl = ' class="hl"' if n == '1C + tyre' else ''
            trs.append(f'<tr{hl}><td>{esc(LABEL[n])}</td><td>{1000 * s["v60"]:.1f}</td><td>{s["psi200_c"]:.2f}</td>'
                       f'<td>{100 * s["pos200"]:.2f}</td><td>{d["psi_deg"]:.1f}</td><td>{d["pos_cm"]:.0f}</td></tr>')
    table = ('<div class="scroll"><table class="stack"><thead><tr><th>estimator</th><th>speed, 60 ms ahead [mm/s]</th>'
             '<th>heading in corners, 200 ms ahead [deg]</th><th>position, 200 ms ahead [cm]</th>'
             '<th>1 s without sensors: heading [deg]</th><th>1 s without sensors: position [cm]</th></tr></thead><tbody>'
             + '\n'.join(trs) + '</tbody></table></div>')
    ftr = []
    for n in ['1A (car)', '1A', '1C (repo)', '1C', '1C + tyre', '1C + NN + tyre', '1C + tyre + current']:
        if n not in F:
            continue
        s, d = F[n]['score'], F[n]['dropout']['1.0']
        race = F[n]['per_run'].get(RACE, {})
        hl = ' class="hl"' if n == '1C + tyre' else ''
        ftr.append(f'<tr{hl}><td>{esc(LABEL[n])}</td><td>{1000 * s["v60"]:.1f}</td><td>{s["psi200_c"]:.2f}</td>'
                   f'<td>{100 * s["pos200"]:.2f}</td><td>{d["psi_deg"]:.1f}</td>'
                   f'<td>{(race.get("psi200_c") or float("nan")):.2f}</td></tr>')
    ftable = ('<div class="scroll"><table class="stack"><thead><tr><th>estimator</th><th>speed, 60 ms [mm/s]</th>'
              '<th>heading in corners, 200 ms [deg]</th><th>position, 200 ms [cm]</th><th>1 s without sensors: heading [deg]</th>'
              '<th>race run only: heading in corners, 200 ms [deg]</th></tr></thead><tbody>' + '\n'.join(ftr) +
              '</tbody></table></div>') if ftr else '<p class="note">Locked test runs: not scored yet.</p>'
    order_kept = None
    if F:                                                     # the ranking that matters: 1A, 1C, + tyre, + network
        key = [n for n in ('1A', '1C', '1C + tyre', '1C + NN + tyre') if n in F]
        order_kept = all([n for n in sorted(key, key=lambda n: F[n]['score'][m])] ==
                         [n for n in sorted(key, key=lambda n: R[n]['score'][m])] for m in ('psi200_c', 'pos200'))
    fA, fC = F.get('1A'), F.get('1C + tyre')

    title = 'RoboRacer state estimation'
    h1 = (f'Telling the state estimator how our car moves cuts its drift {drift_a / drift_c:.0f}× when the sensors drop out')
    html = f"""<title>{title}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="claude:search" content="Project write-up comparing state estimators for an autonomous 1/10-scale race car: a constant-acceleration EKF against one that predicts from the speed and steering commands with fitted speed and tyre models, with and without a residual neural network, tested on race-day logs. Figure-first technical report with charts of prediction error, sensor-dropout drift, model selection and a results table. Also: EKF, system identification, vehicle dynamics, machine-learning case study.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
{CSS}
</style>

<section class="band"><div class="in">
  <h1>{esc(h1)}</h1>
  <p class="lede">Twelve state estimators for our 1/10-scale autonomous race car (Penn ESE 6150, RoboRacer / F1TENTH), scored on
  race-day logs: the one that drove the race, one that predicts from the commands it sends with a fitted speed model and a
  fitted tyre model, and both with a residual neural network on top. Cross-validated by run, then tested once on runs
  locked away from the start, the race among them.</p>
  <div class="kpis">
    <div class="key"><b>{drift_a:.0f}° → {drift_c:.1f}°</b><span>heading error after 1 s without wheel speed and gyro (1A → 1C with the tyre model)</span></div>
    <div><b>−{v_gain:.0f} %</b><span>speed error 60 ms ahead, the delay the localisation has to bridge</span></div>
    <div><b>−{h_gain:.0f} %</b><span>heading error 200 ms ahead in corners</span></div>
    <div><b>{sgn(nn_psi)} %</b><span>heading error in corners when a residual neural network is added on top{', on every held-out run' if nn_all_runs else ''}</span></div>
  </div>
  <figure><img src="figures/horizon.png" alt="Prediction error against prediction time, 0 to 200 ms, for speed, heading in corners and position. 1C with the tyre model has the lowest error in all three; 1A's grows fastest.">
  <figcaption>Each estimator predicts ahead from its own live estimate, with the last command it knows held, as it must on the
  car. Development runs, cross-validated by run. 1C and 1C + tyre share a speed model, so their speed curves coincide.</figcaption></figure>
</div></section>

<section class="band alt"><div class="in two">
  <div>
    <h2>The estimator that drove the race ignored the commands it sent</h2>
    <p><b>1A</b> fuses wheel speed and a gyro in an EKF that assumes constant acceleration and constant yaw rate. <b>1C</b>
    predicts instead from the speed and steering commands the planner sends. Until now 1C only existed with the simulator's
    speed controller, and with that it predicts speed worse than 1A on the real car.</p>
    <p>Between two 20-ms sensor readings the model hardly matters. It matters when the estimator has to predict: over the
    60 ms the LiDAR localisation lags, over the planner's 200-ms delay, and above all when the motor controller's data drops
    out and wheel speed and gyro go at once. Then the model is all the estimator has.</p>
  </div>
  <div>
    <h3>Heading error after 1 s without wheel speed and gyro</h3>
    {bars([(n, d1(n, 'psi_deg')) for n in ('1A', '1C (repo)', '1C', '1C + tyre', '1C + NN + tyre') if n in R], lambda v: f'{v:.1f}', '°')}
    <p class="note">Commands keep arriving during the gap. Development runs, cross-validated; position after the same gap:
    {pos_a:.0f} cm for 1A, {pos_c:.0f} cm for 1C with the tyre model.</p>
  </div>
</div></section>

<section class="band"><div class="in">
  <h2>How it was tested</h2>
  <div class="flow">
    <div><b>Race-day logs</b><span>{S['data']['dev_runs_with_pieces']} practice runs, {S['data']['dev_scored_min']:.0f} minutes of clean driving scored, up to {S['data']['dev_vmax']:.1f} m/s. Joystick takeovers, wall hits and a run where the steering was not acting are cut.</span></div>
    <div><b>Split by whole run</b><span>4 folds. The physics parameters and networks used on a fold never saw its runs.</span></div>
    <div><b>Rules fixed in advance</b><span>The simplest speed model within 10 % of the best at 60 ms; the network only if it beats the spread between seeds, on most runs.</span></div>
    <div><b>Locked test runs</b><span>Two practice runs and the race, {S['data']['test_scored_min']:.0f} minutes, scored once at the end. Nothing was chosen from them.</span></div>
  </div>
  <p>Every estimator gets its own noise settings by maximum likelihood of its innovations: one fixed setting would favour
  whichever model it happened to suit. The truth is the wheel speed and the integrated gyro; predictions start from each
  filter's own live estimate, not from a clean sample.</p>
</div></section>

<section class="band alt"><div class="in">
  <h2>Speed: a lag, a gain and a slowly drifting bias</h2>
  <div class="two">
    <p>Sixteen speed models, from "speed stays constant" to the VESC's internal ramp, each fitted by simulating 0.5 s of
    driving and scored inside the filter. The winner, <b>{esc(W)}</b>, has three physical parameters: the speed loop's gain
    ({S['speed_params']['ku']:.2f} 1/s), the time acceleration needs to build up ({1000 * S['speed_params']['ta']:.0f} ms),
    and a bias state that the filter estimates as it drives. The bias soaks up battery sag, grip and gain errors.</p>
    <p>Acceleration limits, a power limit and a friction circle added nothing: the planner never asked for more than the car
    could give, so this data cannot show the limits. Those models are not wrong, they are untestable here. Without the
    bias state, M6 is {100 * (lad['M6']['v60'] / lad[W]['v60'] - 1):.0f} % worse, just outside the 10 % band.</p>
  </div>
  <figure><img src="figures/ladder.png" alt="Speed error 60 ms ahead for 16 speed models inside the filter. M6 with a drifting bias state is lowest at {1000 * lad[W]['v60']:.1f} mm/s; 1A's constant-acceleration model is at {1000 * lad['CA']['v60']:.1f}."></figure>
</div></section>

<section class="band"><div class="in">
  <h2>Yaw: the tyre model wins, and the team's tyre values were already close</h2>
  <div class="two">
    <p>The yaw rate is where a model pays most. 1C's original yaw model, <code>v·tan(steer)/L</code>, predicts heading
    barely better than holding the yaw rate. A kinematic model with understeer, a {1000 * kp['td']:.0f}-ms steering delay
    and a {kp['d0']:.3f}-rad steering trim does much better. A single-track model with tyres does best: cornering stiffness
    per unit load {tp['C_SF']:.1f} front and {tp['C_SR']:.1f} rear, yaw inertia {tp['I']:.3f} kg·m², nearly identical in
    every fold.</p>
    <p>The tyre values the team fitted for the MPPI planner on race day, used as they are, come within
    {100 * (yw['st_team']['psi200_c'] / yw['st']['psi200_c'] - 1):.0f} % of the refit. Two independent fits agree: the
    tyre values imply an understeer gradient close to the one the kinematic model finds on its own.</p>
  </div>
  <figure><img src="figures/yaw.png" alt="Heading error 200 ms ahead in corners for five yaw models: constant yaw rate {yw['hold']['psi200_c']:.2f} degrees, 1C as in the repo {yw['kin1C']['psi200_c']:.2f}, kinematic fitted {yw['kinfit']['psi200_c']:.2f}, tyre model team values {yw['st_team']['psi200_c']:.2f}, tyre model refit {yw['st']['psi200_c']:.2f}."></figure>
</div></section>

<section class="band alt"><div class="in">
  <h2>A residual network on top: better heading, not better speed</h2>
  <div class="two">
    <div>
    <p>A small network (11 inputs, two hidden layers of 32, tanh) adds a bounded correction to the speed and yaw-rate
    dynamics. Its last layer starts at zero, so training starts exactly at the physics. Inputs are what a live filter has:
    speed, yaw rate, the steering and speed commands with 80 ms of history, battery voltage.</p>
    <p><b>The first version failed in a useful way.</b> Trained like most residual models, from raw samples and with the
    commands that were really sent, it looked {abs(first_sim or 0):.0f} % better in simulation and was {first_filt or 0:.0f} % worse inside
    the filter. Much of what it learned was the planner's next command, which a live filter does not know yet.</p>
    </div>
    <div>
    <p><b>Trained the way the filter uses it</b>, starting every simulation from the filter's own estimate and holding the
    commands in half of them, it keeps its gain inside the filter: {sgn(nn_v200)} % speed error and {sgn(nn_psi)} % heading error
    in corners at 200 ms, with three seeds{', better on every held-out run' if nn_all_runs else ''}. At 60 ms it does
    nothing for speed ({sgn(nn_v, 1)} %).</p>
    <p>The rule, fixed before the results: the network counts only if it beats its base by more than the spread between
    seeds, on most runs, for both outputs (speed at 60 ms, heading at 200 ms). Heading passes; speed does not. So the
    selected estimator stays the physics one, 1C with the tyre model, and the network's yaw correction is the next thing
    to try on the car.</p>
    </div>
  </div>
  <figure><img src="figures/nn_sim_vs_filter.png" alt="Change in error from the residual network at 200 ms. First network: 19 percent better in simulation, 17 percent worse inside the filter. Redesigned network: 11 percent better in simulation and 10 percent better inside the filter for speed; 19 percent better for heading inside the filter.">
  <figcaption>Change in error at 200 ms, against the same filter without the network. Dots: three seeds. The first network
  is the starter pack's (speed only, M6 base), scored on runs it was trained on, which flatters it.</figcaption></figure>
</div></section>

<section class="band"><div class="in">
  <h2>All twelve estimators</h2>
  {table}
  <p class="note">Development runs, cross-validated by run; networks: mean of three seeds. 1A as configured on the car keeps
  its own noise settings, which trust the wheel speed ten times less than it deserves.</p>
  <figure><img src="figures/dropout.png" alt="Heading and position error at the end of a sensor dropout of 0.1 to 1 s, log scale. 1A reaches about {drift_a:.0f} degrees and {pos_a:.0f} cm after 1 s; 1C with the tyre model {drift_c:.1f} degrees and {pos_c:.0f} cm."></figure>
</div></section>

<section class="band alt"><div class="in">
  <h2>Locked test runs, scored once</h2>
  {ftable}
  <p class="note">{'1A, 1C, 1C with the tyre model and 1C with the tyre model and the network rank in the same order as on the development runs, for heading and for position; nothing was re-tuned. Estimators within about 2 % of each other swap places.' if order_kept else ('The order of 1A, 1C, 1C with the tyre model and the network changed from the development runs; nothing was re-tuned.' if order_kept is not None else '')}
  {f"On the test runs 1A drifts {fA['dropout']['1.0']['psi_deg']:.0f}° after a 1-s sensor gap and 1C with the tyre model {fC['dropout']['1.0']['psi_deg']:.1f}°." if fA and fC else ''}</p>
</div></section>

<section class="band"><div class="in two">
  <div>
    <h2>What did not work, and what is not known</h2>
    <ul>
      <li><b>The simulator's speed controller.</b> 1C as it was in the repo predicts speed {R['1C (repo)']['score']['v60'] / A['score']['v60']:.0f}× worse than 1A at 60 ms: a model of the wrong car is worse than none.</li>
      <li><b>The first network</b>, trained on commands it would not have live (above).</li>
      <li><b>Motor current as a third sensor.</b> Current is force, and it does improve the estimate of right now ({sgn(cur_inn)} % on the next wheel-speed reading), but the 60-ms prediction gets {sgn(cur_v60)} % worse. It says what the car does now, not next.</li>
      <li><b>Wheel slip is not checked.</b> Every score uses wheel speed as the truth. The LiDAR ground-speed check needs the original race-day bags.</li>
      <li><b>Grip limits are invisible.</b> The planner never pushed the car to them, so acceleration limits and friction circles cannot be fitted from this data.</li>
      <li><b>One day, one track.</b> More days, and a deliberate test of the limits, are the most valuable next data.</li>
    </ul>
  </div>
  <div>
    <h2>Built with</h2>
    <p>Python, NumPy and SciPy for the batched EKF and the system identification, PyTorch for training through the
    simulation, ROS 2 logs from the car. A test suite checks the new filter against the team's tested filter code.</p>
    <p class="note">Offline so far: the selected estimator needs a ROS node before it can run on the car.</p>
  </div>
</div></section>
{STACK_JS}"""
    return html


def main():
    S = json.load(open(os.path.join(RES, 'summary.json')))
    S['speed_params'] = json.load(open(os.path.join(RES, 'speed_params.json')))[S['choice']['speed']]['all']
    S['data'] = json.load(open(os.path.join(RES, 'data_summary.json')))
    body = build(S)
    os.makedirs(os.path.join(WEB, 'figures'), exist_ok=True)
    for f in ('horizon.png', 'ladder.png', 'yaw.png', 'nn_sim_vs_filter.png', 'dropout.png', 'methods.png'):
        p = os.path.join(RES, 'figures', f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(WEB, 'figures', f))
    open(os.path.join(WEB, 'artifact.html'), 'w', encoding='utf-8').write(body)
    full = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n' + body.replace('<section', '</head><body>\n<section', 1)
            + '\n</body></html>\n')
    open(os.path.join(WEB, 'index.html'), 'w', encoding='utf-8').write(full)
    print('->', os.path.normpath(WEB))


if __name__ == '__main__':
    main()
