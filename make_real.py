# Table 10 (tables/tab_real.tex), paired tests and Fig. 6 (figs/) from results/res_real_*.json
import json, os
import numpy as np
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ctsim import mu2hu

M = ['FBP', 'FBP+PM', 'FBP+TV', 'FBP+BM3D', 'PWLS-Q', 'PWLS-TV', 'PWLS-U', 'PWLS-CB', 'PWLS-NA']
K = ['rmse', 'rmse_smooth', 'rmse_edge', 'ssim']
D = [10000, 5000]
R = {d: json.load(open(f'results/res_real_{d}.json'))['test'] for d in D}
os.makedirs('tables', exist_ok=True); os.makedirs('figs', exist_ok=True)

V = {(d, m, k): np.array([r[k] for r in R[d][m]]) for d in D for m in M for k in K}
fmt = lambda k, x: f'{x:.3f}' if k == 'ssim' else f'{x:.1f}'
best = {(d, k): (max if k == 'ssim' else min)(round(V[d, m, k].mean(), 3 if k == 'ssim' else 1) for m in M) for d in D for k in K}
rows = []
for m in M:
    cells = []
    for d in D:
        for k in K:
            x = V[d, m, k]; c = fmt(k, x.mean())
            if float(c) == best[d, k]: c = r'\textbf{' + c + '}'
            if k == 'rmse': c += rf' $\pm$ {x.std(ddof=1):.1f}'
            cells.append(c)
    rows.append(f'{m} & ' + ' & '.join(cells) + r'\\')
open('tables/tab_real.tex', 'w').write('\n'.join(rows) + '\n')
print('\n'.join(rows))

for a, b in [('PWLS-CB', 'PWLS-NA'), ('PWLS-NA', 'PWLS-U'), ('PWLS-CB', 'PWLS-U')]:
    for k in K:
        x = np.concatenate([V[d, a, k] for d in D]); y = np.concatenate([V[d, b, k] for d in D]); dl = x - y
        wins = int((dl > 0).sum() if k == 'ssim' else (dl < 0).sum())
        print(f'{a} vs {b} {k}: median {np.median(dl):+.4f}, wins {wins}/{len(dl)}, p={wilcoxon(x, y).pvalue:.2g}')

z = np.load('results/img_real_5000.npz')
gt = mu2hu(z['gt'])
keys = [('gt', 'Ground truth'), ('FBP', 'FBP'), ('PWLS_U', 'PWLS-U'), ('PWLS_CB', 'PWLS-CB'), ('PWLS_NA', 'PWLS-NA')]
c0 = (256 - 174) // 2; sl = np.s_[c0:c0 + 174, c0:c0 + 174]
rot = lambda a: np.rot90(a[sl], k=-1)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica'],
                     'font.size': 8, 'axes.titlesize': 8, 'pdf.fonttype': 42})
fig, ax = plt.subplots(2, 5, figsize=(6.85, 3.3), gridspec_kw=dict(wspace=0.04, hspace=0.14))
for j, (k, lab) in enumerate(keys):
    u = mu2hu(z[k])
    im0 = ax[0, j].imshow(rot(u), cmap='gray', vmin=-1000, vmax=400); ax[0, j].set_title(lab); ax[0, j].set_axis_off()
    ax[1, j].set_axis_off()
    if j > 0:
        im1 = ax[1, j].imshow(rot(u - gt), cmap='RdBu_r', vmin=-150, vmax=150)
c1 = fig.colorbar(im0, ax=ax[0, :], fraction=0.012, pad=0.01); c1.set_label('HU'); c1.set_ticks([-1000, -300, 400])
c2 = fig.colorbar(im1, ax=ax[1, :], fraction=0.012, pad=0.01); c2.set_label('Error (HU)'); c2.set_ticks([-150, 0, 150])
ax[1, 0].text(0.5, 0.5, 'Error maps\n(image $-$\nground truth)', ha='center', va='center', transform=ax[1, 0].transAxes, fontsize=7)
fig.savefig('figs/Fig6.pdf', bbox_inches='tight'); fig.savefig('figs/Fig6.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})
plt.close(fig)
