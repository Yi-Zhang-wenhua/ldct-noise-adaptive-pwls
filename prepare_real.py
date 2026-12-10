# LoDoPaB-CT slices -> data/real_slice_XXX.npz (ground truth on the 256 grid, sinogram from a 512 grid)
import sys
import numpy as np
import h5py
from scipy.ndimage import map_coordinates
from ctsim import Geometry, MU_W, _ramp_int

SRC = sys.argv[1] if len(sys.argv) > 1 else 'data/ground_truth_train_000.hdf5'
SLICES = [49, 73, 90, 122]
MU_MAX, MU_W_LD = 0.08135858, 0.020

g = Geometry(); N = g.N
ghi = Geometry(N=512, h=0.75); ghi.ds, ghi.nd, ghi.s = g.ds, g.nd, g.s
src_h = 260.0 / 362


def to_hi(img):
    mu = img * MU_MAX * (MU_W / MU_W_LD); c = (362 - 1) / 2
    col = ghi.X / src_h + c; row = -ghi.Y / src_h + c
    return map_coordinates(mu, [row, col], order=1, mode='constant', cval=0.0).astype(np.float32)


def down2(a):
    return a.reshape(N, 2, N, 2).mean(axis=(1, 3)).astype(np.float32)


def project_hi(u):
    nd, ds, h = ghi.nd, ghi.ds, ghi.h
    Xf, Yf = ghi.X.ravel(), ghi.Y.ravel(); uf = u.ravel().astype(np.float64)
    out = np.zeros((ghi.n_views, nd))
    for m, th in enumerate(ghi.theta):
        a = max(0.5 * h * abs(np.cos(th)), 1e-3 * h); b = max(0.5 * h * abs(np.sin(th)), 1e-3 * h)
        C = lambda s: (_ramp_int(s + a + b) - _ramp_int(s + a - b) - _ramp_int(s - a + b) + _ramp_int(s - a - b)) / (4 * a * b)
        sc = Xf * np.cos(th) + Yf * np.sin(th); kc = np.round(sc / ds + (nd - 1) / 2.0).astype(np.int64)
        for off in (-2, -1, 0, 1, 2):
            k = kc + off; sk = (k - (nd - 1) / 2.0) * ds
            v = (h * h / ds) * (C(sk + ds / 2 - sc) - C(sk - ds / 2 - sc)); ok = (k >= 0) & (k < nd) & (v > 1e-9)
            out[m] += np.bincount(k[ok], weights=v[ok] * uf[ok], minlength=nd)
    return out.astype(np.float32)


X = h5py.File(SRC, 'r')['data']
for i in SLICES:
    hi = to_hi(X[i][:])
    np.savez_compressed(f'data/real_slice_{i:03d}.npz', gt=down2(hi), sino=project_hi(hi))
    print('slice', i, 'done')
