"""Ejemplos del conjunto BraTS-MEN-RT: tres adquisiciones distintas en su espacio nativo, con el GTV.
Uso: python3 figura_datos.py <carpeta_TFG> <salida.png>"""
import sys, numpy as np, nibabel as nib, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10})
TFG, OUT = sys.argv[1], sys.argv[2]
DS = TFG + '/DATASET/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2/'
CASOS = ['0031', '0105', '0093']
fig, axs = plt.subplots(1, 3, figsize=(6.11, 2.75))
for k, (ax, c) in enumerate(zip(axs, CASOS)):
    b = f'BraTS-MEN-RT-{c}-1'
    raw = nib.load(DS + f'{b}/{b}_t1c.nii.gz'); forma, sp0 = raw.shape, raw.header.get_zooms()[:3]
    I = nib.as_closest_canonical(raw); img = np.asanyarray(I.dataobj).astype(np.float32)
    g = np.asanyarray(nib.as_closest_canonical(nib.load(DS + f'{b}/{b}_gtv.nii.gz')).dataobj) > 0
    sp = I.header.get_zooms()[:3]; z = int(np.argmax(g.sum((0, 1))))
    lo, hi = np.percentile(img, [1, 99.5]); im2 = np.clip((img[:, :, z] - lo) / (hi - lo), 0, 1).T
    ext = [0, img.shape[0] * sp[0], 0, img.shape[1] * sp[1]]
    ax.imshow(im2, cmap='gray', origin='lower', extent=ext, interpolation='bilinear')
    ax.contour(g[:, :, z].T, [0.5], colors='#2ECC71', linewidths=1.1, origin='lower', extent=ext)
    cx, cy = ext[1] / 2, ext[3] / 2; h = 0.5 * max(ext[1], ext[3]) * 0.92
    ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy - h, cy + h); ax.set_facecolor('black')
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.plot([cx + h - 55, cx + h - 15], [cy - h + 12] * 2, color='white', lw=1.6)
    ax.text(cx + h - 15, cy - h + 16, '40 mm', color='white', ha='right', va='bottom', fontsize=10)
    ax.text(0.03, 0.97, f'({"abc"[k]})', transform=ax.transAxes, color='white', va='top', fontsize=11, fontweight='bold')
    vox = '$\\times$'.join(str(n) for n in forma); mm = '$\\times$'.join(f'{s:.2f}'.replace('.', ',') for s in sp0)
    ax.set_xlabel(f'{vox} vóxeles\n{mm} mm', fontsize=10)
plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.17, wspace=0.03)
fig.savefig(OUT, dpi=300, facecolor='white'); print('ok')
