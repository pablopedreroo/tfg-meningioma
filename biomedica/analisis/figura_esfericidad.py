"""Superficies 3D de tres GTV de volumen parecido y esfericidad decreciente, vistas de frente y de canto.
Las mallas se rotan a sus ejes principales, de modo que la vista de canto muestra el grosor.
Uso: python3 figura_esfericidad.py <carpeta_TFG> <morfometria.json> <salida.png>"""
import sys, json, numpy as np, nibabel as nib, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from skimage import measure
from scipy import ndimage as ndi
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10})
TFG, MORF, OUT = sys.argv[1], json.load(open(sys.argv[2]))['casos'], sys.argv[3]
DS = TFG + '/DATASET/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2/'
CASOS = [('0103', 'Compacta'), ('0086', 'Irregular'), ('0077', 'En placa')]
mallas, L = [], 0
for c, _ in CASOS:
    b = f'BraTS-MEN-RT-{c}-1'
    im = nib.as_closest_canonical(nib.load(DS + f'{b}/{b}_gtv.nii.gz'))
    g = np.asanyarray(im.dataobj) > 0
    idx = np.argwhere(g); lo = idx.min(0) - 2; hi = idx.max(0) + 3
    sub = ndi.gaussian_filter(g[tuple(slice(a, b) for a, b in zip(lo, hi))].astype(np.float32), 1.0)
    v, f, _, _ = measure.marching_cubes(sub, 0.5, spacing=im.header.get_zooms()[:3])
    v -= v.mean(0)
    w, V = np.linalg.eigh(np.cov(v.T)); v = v @ V[:, ::-1]   # x: eje mayor, z: eje menor
    L = max(L, np.abs(v).max()); mallas.append((v, f))
ls = LightSource(azdeg=300, altdeg=40)
fig = plt.figure(figsize=(6.11, 3.7))
vistas = [(90, -90, 'de frente'), (0, -90, 'de canto')]
for k, ((c, nombre), (v, f)) in enumerate(zip(CASOS, mallas)):
    m = MORF[f'BraTS-MEN-RT-{c}-1']
    for r, (el, az, _) in enumerate(vistas):
        ax = fig.add_subplot(2, 3, r * 3 + k + 1, projection='3d')
        ax.plot_trisurf(v[:, 0], v[:, 1], v[:, 2], triangles=f, color='#d9784a', lightsource=ls,
                        shade=True, linewidth=0, antialiased=False)
        for s in (ax.set_xlim, ax.set_ylim, ax.set_zlim): s(-L, L)
        ax.set_box_aspect((1, 1, 1), zoom=1.45); ax.view_init(elev=el, azim=az); ax.set_axis_off()
        ax.set_proj_type('ortho')
        if r == 1 and k == 2:  # barra de escala de 20 mm (vista de canto: plano x-z)
            ax.plot([L - 25, L - 5], [0, 0], [-0.75 * L] * 2, color='black', lw=1.5)
            ax.text(L - 15, 0, -0.75 * L - 7, '20 mm', ha='center', va='top', fontsize=10)
        if r == 0:
            ax.set_title(f'({"abc"[k]}) {nombre}\nesfericidad {m["esfericidad_IBSI"]:.2f} · {m["vol_mL"]:.1f} mL'.replace('.', ','),
                         fontsize=10, pad=0)
fig.text(0.005, 0.66, 'De frente', rotation=90, va='center', fontsize=10)
fig.text(0.005, 0.22, 'De canto', rotation=90, va='center', fontsize=10)
plt.subplots_adjust(left=0.03, right=1, top=0.86, bottom=0.0, wspace=0.0, hspace=0.0)
fig.savefig(OUT, dpi=300, facecolor='white'); print('semilado (mm) =', round(L, 1))
