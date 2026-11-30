"""Figuras de contornos de la memoria de Biomédica (referencia en verde, predicción en magenta).
Uso: python3 figuras_contornos.py <carpeta_TFG> <carpeta_salida>"""
import sys, numpy as np, nibabel as nib, matplotlib
import matplotlib.patheffects as pe
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import ndimage as ndi
plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10})
TFG, OUT = sys.argv[1], sys.argv[2]
DS = TFG + '/DATASET/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2/'
FOLD = {'0031': 0, '0116': 0, '0105': 0, '0057': 0, '0092': 2}
VERDE, MAG = '#2ECC71', '#FF2D95'
EST = ndi.generate_binary_structure(3, 3)

def cargar(c):
    b = f'BraTS-MEN-RT-{c}-1'
    I = nib.as_closest_canonical(nib.load(DS + f'{b}/{b}_t1c.nii.gz'))
    g = np.asanyarray(nib.as_closest_canonical(nib.load(DS + f'{b}/{b}_gtv.nii.gz')).dataobj) > 0
    p = np.asanyarray(nib.as_closest_canonical(nib.load(f'{TFG}/predicciones/plain_fold{FOLD[c]}/validation/{b}.nii.gz')).dataobj) > 0
    img = np.asanyarray(I.dataobj).astype(np.float32)
    lo, hi = np.percentile(img, [1, 99.5]); img = np.clip((img - lo) / (hi - lo), 0, 1)
    return img, g, p, I.header.get_zooms()[:3]

def corte(vol, eje, k):
    return np.take(vol, k, axis=eje).T  # se muestra con origin='lower'

def panel(ax, img, g, p, sp, eje, k, letra, recorte_mm=None, centro=None):
    im2, g2, p2 = corte(img, eje, k), corte(g, eje, k), corte(p, eje, k)
    sx, sy = [s for i, s in enumerate(sp) if i != eje]
    F = 4  # sobremuestreo solo para dibujar: contornos suaves, sin escalones de vóxel
    im2 = np.clip(ndi.zoom(im2, F, order=3), 0, 1)
    g2 = ndi.zoom(g2.astype(np.float32), F, order=1) if g2.any() else g2
    p2 = ndi.zoom(p2.astype(np.float32), F, order=1) if p2.any() else p2
    sx, sy = sx / F, sy / F
    ext = [0, im2.shape[1] * sx, 0, im2.shape[0] * sy]
    ax.imshow(im2, cmap='gray', origin='lower', extent=ext, interpolation='bilinear')
    kw = dict(origin='lower', extent=ext)
    if g2.any(): ax.contour(g2, [0.5], colors=VERDE, linewidths=1.1, **kw)
    if p2.any(): ax.contour(p2, [0.5], colors=MAG, linewidths=1.1, **kw)
    if recorte_mm and centro is not None:
        cx, cy = centro; h = recorte_mm / 2
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy - h, cy + h)
    else:  # recorte a la cabeza
        m = ndi.binary_opening(im2 > 0.08, iterations=8); ys, xs = np.nonzero(m)
        if len(xs):
            x0, x1, y0, y1 = xs.min() * sx, xs.max() * sx, ys.min() * sy, ys.max() * sy
            L = max(x1 - x0, y1 - y0) / 2 + 5; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            ax.set_xlim(cx - L, cx + L); ax.set_ylim(cy - L, cy + L)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); bar = 20 if (x1 - x0) > 60 else 10
    ax.plot([x1 - 0.06 * (x1 - x0) - bar, x1 - 0.06 * (x1 - x0)], [y0 + 0.06 * (y1 - y0)] * 2, color='white', lw=1.5,
            path_effects=[pe.Stroke(linewidth=3, foreground='black'), pe.Normal()])
    ax.text(x1 - 0.06 * (x1 - x0), y0 + 0.075 * (y1 - y0), f'{bar} mm', color='white', ha='right',
            va='bottom', fontsize=10, path_effects=[pe.withStroke(linewidth=1.8, foreground='black')])
    ax.set_facecolor('black'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.text(0.03, 0.97, letra, transform=ax.transAxes, va='top', ha='left', color='white', fontsize=10,
            fontweight='bold')

def centro_2d(m, eje, sp):
    c = ndi.center_of_mass(m); idx = [i for i in range(3) if i != eje]
    return c[idx[0]] * sp[idx[0]], c[idx[1]] * sp[idx[1]]

def k_max(m, eje):
    return int(np.argmax(m.sum(axis=tuple(i for i in range(3) if i != eje))))

def mayor_fp(p, g):
    lab, n = ndi.label(p, EST); mejor, tam = None, 0
    for i in range(1, n + 1):
        c = lab == i
        if not (c & g).any() and c.sum() > tam: mejor, tam = c, c.sum()
    return mejor

def leyenda(fig, y):
    fig.legend(handles=[Line2D([], [], color=VERDE, lw=2, label='Referencia (experto)'),
                        Line2D([], [], color=MAG, lw=2, label='Predicción del modelo')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, y), fontsize=10.5)

# ---------- Figura 1: cuatro perfiles (una columna por caso, cortes axiales) ----------
def k_otro_foco(g, k0, eje=2, sep=6):
    lab, n = ndi.label(g, EST); mejor, kb = -1, k0
    for k in range(g.shape[eje]):
        if abs(k - k0) < sep: continue
        sl = np.take(lab, k, axis=eje); m = len(set(np.unique(sl)) - {0})
        a = (sl > 0).sum()
        if (m, a) > (mejor, 0) and a > 0 and m >= mejor: mejor, kb = m, k
    return kb

fig = plt.figure(figsize=(6.11, 3.75))
gs = fig.add_gridspec(2, 4, left=0.005, right=0.995, top=0.90, bottom=0.085, wspace=0.03, hspace=0.03)
axs = np.array([[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)])
titulos = ['Caso favorable\n(0031)', 'Falso positivo lejano\n(0116)', 'Meningioma en placa\n(0105)', 'Multifocal\n(0057)']
for c, t in enumerate(titulos):
    axs[0, c].set_title(t, fontsize=10, pad=4, linespacing=1.15)
img, g, p, sp = cargar('0031')
panel(axs[0, 0], img, g, p, sp, 2, k_max(g, 2), '(a)')
panel(axs[1, 0], img, g, p, sp, 2, k_max(g, 2), '(b)', 60, centro_2d(g, 2, sp))
img, g, p, sp = cargar('0116'); fp = mayor_fp(p, g)
panel(axs[0, 1], img, g, p, sp, 2, k_max(g, 2), '(c)')
panel(axs[1, 1], img, g, p, sp, 2, k_max(fp, 2), '(d)')
img, g, p, sp = cargar('0105'); fp = mayor_fp(p, g)
panel(axs[0, 2], img, g, p, sp, 2, k_max(g, 2), '(e)')
panel(axs[1, 2], img, g, p, sp, 2, k_max(fp, 2), '(f)')
img, g, p, sp = cargar('0057'); k0 = k_max(g, 2)
panel(axs[0, 3], img, g, p, sp, 2, k0, '(g)')
panel(axs[1, 3], img, g, p, sp, 2, k_otro_foco(g, k0), '(h)')
leyenda(fig, -0.01)
fig.savefig(OUT + '/contornos_perfiles.png', dpi=300, facecolor='white'); plt.close(fig)

# ---------- Figura 2: caso 0092 ----------
img, g, p, sp = cargar('0092')
fig, axs = plt.subplots(1, 3, figsize=(6.11, 2.45))
panel(axs[0], img, g, p, sp, 2, k_max(g, 2), '(a)')
panel(axs[1], img, g, p, sp, 1, int(round(ndi.center_of_mass(g)[1])), '(b)')
panel(axs[2], img, g, p, sp, 2, k_max(p, 2), '(c)')
plt.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.13, wspace=0.03)
leyenda(fig, -0.02)
fig.savefig(OUT + '/caso_0092.png', dpi=300, facecolor='white'); plt.close(fig)
print('ok')
