# real-anatomy test: python exp_real.py 10000, then 5000
import sys, json, time
import numpy as np
import exp_main as E
from exp_main import *

I0 = float(sys.argv[1])
TUNE, TEST, SEEDS = 73, [49, 90, 122], [0, 1, 2]

E.PM_K = [2.5, 5, 10]; E.PM_N = [5, 10, 30]
E.TV_W = [h * HU for h in [1.25, 2.5, 5, 10]]
E.BM_S = [h * HU for h in [2.5, 5, 10, 20]]
LAM_R = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]; KS_R = [1.0, 2.5, 5.0]
GRIDS = {'PWLS-Q': [('PWLS-Q', l, None) for l in [1e-4, 3e-4, 1e-3, 3e-3]],
         'PWLS-TV': [('PWLS-TV', l, None) for l in [0.001, 0.002, 0.005, 0.01, 0.02]]}
for m in ['PWLS-U', 'PWLS-CB', 'PWLS-NA']:
    GRIDS[m] = [(m, l, k) for l in LAM_R for k in KS_R]


def load(i):
    z = np.load(f'data/real_slice_{i:03d}.npz')
    return z['gt'], z['sino']


t0 = time.time()
x, p = load(TUNE); M = masks(x)
ph, w, u_fbp, sig, cert = realise(p, I0, 9000 + int(I0) % 997)
best, tune_log = {}, {}
for m, lst in image_methods(u_fbp).items():
    sc = [(q, metrics(u, x, M)['rmse']) for q, u in lst]
    best[m] = min(sc, key=lambda t: t[1])[0]; tune_log[m] = sc
for m, grid in GRIDS.items():
    ims = pwls_family(ph, w, u_fbp, sig, cert, M[0], grid)
    sc = [(c, metrics(u, x, M)['rmse']) for c, u in zip(grid, ims)]
    best[m] = min(sc, key=lambda t: t[1])[0]; tune_log[m] = sc
print('tuned', best, round(time.time() - t0), flush=True)

rest = ['PWLS-TV', 'PWLS-U', 'PWLS-CB', 'PWLS-NA']
res = {m: [] for m in ['FBP', 'FBP+PM', 'FBP+TV', 'FBP+BM3D'] + list(GRIDS)}
cases = []
for i in TEST:
    x, p = load(i); M = masks(x)
    for sd in SEEDS:
        ph, w, u_fbp, sig, cert = realise(p, I0, 100 * i + sd + int(I0) % 997)
        imgs = {'FBP': u_fbp}
        for m, lst in image_methods(u_fbp, best).items():
            imgs[m] = lst[0][1]
        imgs['PWLS-Q'] = pwls_family(ph, w, u_fbp, sig, cert, M[0], [best['PWLS-Q']])[0]
        for m, u in zip(rest, pwls_family(ph, w, u_fbp, sig, cert, M[0], [best[m] for m in rest])):
            imgs[m] = u
        for m, u in imgs.items():
            res[m].append(metrics(u, x, M))
        cases.append((i, sd))
        if i == TEST[0] and sd == 0:
            np.savez_compressed(f'results/img_real_{int(I0)}.npz', gt=x, sig=sig, cert=cert,
                                **{m.replace('+', '_').replace('-', '_'): u for m, u in imgs.items()})
        print('case', i, sd, round(time.time() - t0), flush=True)
json.dump(dict(best=best, tune=tune_log, test=res, cases=cases),
          open(f'results/res_real_{int(I0)}.json', 'w'), default=str)
