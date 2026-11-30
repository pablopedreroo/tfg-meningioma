"""Figuras de resultados de la memoria de Biomédica (60 casos). Uso: python3 figuras_resultados.py distancias_60.json <salida>"""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
F = json.load(open(sys.argv[1])); OUT = sys.argv[2]
COL = {0: '#2a6fb0', 1: '#d1495b', 2: '#3a9a5b'}; GRID = '#e4e3df'
coma = FuncFormatter(lambda v, p: ('%g' % v).replace('.', ','))
FALLO_FORMA, FALLO_TAM = {'0105', '0077', '0086'}, {'0009', '0020'}
cid = lambda r: r['caso'][-6:-2]

# 1. DSC por caso (60), ordenado
R = sorted(F, key=lambda r: r['dice'])
fig, ax = plt.subplots(figsize=(6.11, 3.0))
ax.bar(range(60), [r['dice'] for r in R], color=[COL[r['particion']] for r in R], width=0.8)
ax.axhline(0.10, color='#777', lw=0.8, ls='--')
ax.set_xlim(-1, 60); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_xlabel('Casos de validación, ordenados por DSC')
ax.set_ylabel('DSC'); ax.yaxis.set_major_formatter(coma); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker='s', ls='', color=COL[k], label=f'Partición {k}') for k in (0, 1, 2)]
          + [Line2D([], [], color='#777', lw=0.8, ls='--', label='Umbral de fallo total')],
          loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(OUT + '/dice_por_caso_60.png', dpi=300); plt.close(fig)

# 2. DSC frente a volumen y esfericidad
fig, axs = plt.subplots(1, 2, figsize=(6.11, 3.0), sharey=True)
for ax, k, xl in [(axs[0], 'vol_mL', 'Volumen del GTV (mL, escala logarítmica)'),
                  (axs[1], 'esfericidad', 'Esfericidad (1 = esfera)')]:
    for r in F:
        c = cid(r); m = 's' if c in FALLO_FORMA else '^' if c in FALLO_TAM else 'D' if r['dice'] < 0.1 else 'o'
        ax.scatter(r[k], r['dice'], s=34 if m != 'o' else 20, marker=m, color=COL[r['particion']],
                   edgecolor='black', linewidth=0.4, zorder=3)
    ax.axhline(0.10, color='#777', lw=0.8, ls='--'); ax.set_xlabel(xl, fontsize=10)
    ax.yaxis.grid(True, color=GRID); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(coma)
axs[0].set_xscale('log'); axs[0].axvline(1, color='#777', lw=0.8, ls=':'); axs[0].xaxis.set_major_formatter(coma)
axs[1].invert_xaxis(); axs[1].axvline(0.40, color='#d1495b', lw=0.8, ls=':')
axs[1].text(0.392, 0.55, 'en placa', rotation=90, color='#d1495b', fontsize=10, va='center', ha='left')
axs[0].set_ylabel('DSC'); axs[0].yaxis.set_major_formatter(coma); axs[0].set_ylim(-0.05, 1.03)
for ax, l in zip(axs, '(a) (b)'.split()):
    ax.text(-0.02, 1.06, l, transform=ax.transAxes, va='bottom', fontsize=11, fontweight='bold')
h = [Line2D([], [], marker='o', ls='', color=COL[k], markeredgecolor='k', label=f'Partición {k}') for k in (0, 1, 2)]
h += [Line2D([], [], marker=m, ls='', color='white', markeredgecolor='k', label=t) for m, t in
      [('s', 'Fallo: forma'), ('^', 'Fallo: tamaño < 1 mL'), ('D', 'Fallo: otro')]]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.12, 1, 0.97)); fig.savefig(OUT + '/forma_tamano_vs_dice.png', dpi=300); plt.close(fig)

# 3. HD95 sin y con postprocesado por componente mayor
P = [r for r in F if r['hd95'] is not None and r['hd95_lcc'] is not None]
fig, ax = plt.subplots(figsize=(4.4, 4.3))
for r in P:
    multi = (r['ncomp_ref'] or 1) > 1
    ax.scatter(r['hd95'], r['hd95_lcc'], s=26, marker='o' if not multi else 's',
               color='#2a6fb0' if not multi else '#e08a1e', edgecolor='black', linewidth=0.4, zorder=3)
lim = (0.8, 250); ax.plot(lim, lim, color='#777', lw=0.8, ls='--', zorder=1)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(coma)
ax.set_xlabel('HD95 sin postprocesado (mm)'); ax.set_ylabel('HD95 con componente mayor (mm)')
ax.grid(True, color=GRID, which='major'); ax.set_axisbelow(True)
ax.text(150, 1.1, 'mejora', ha='right', fontsize=10, color='#555'); ax.text(12, 190, 'empeora', fontsize=10, color='#555')
ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#2a6fb0', markeredgecolor='k', label='Referencia con un foco'),
                   Line2D([], [], marker='s', ls='', color='#e08a1e', markeredgecolor='k', label='Referencia multifocal')],
          loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=10, handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(); fig.savefig(OUT + '/postprocesado_hd95.png', dpi=300); plt.close(fig)
print('ok')
