"""Comparación pareada por caso de PlainConvUNet y ResEnc M (partición 0), a partir de los summary.json de nnU-Net.
Uso: python3 figura_arquitecturas.py <summary_plain.json> <summary_resenc.json> <salida.png>"""
import sys, json, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False})
def leer(p):
    return {os.path.basename(c['prediction_file'])[13:17]: c['metrics']['1']['Dice'] for c in json.load(open(p))['metric_per_case']}
P, R = leer(sys.argv[1]), leer(sys.argv[2]); assert P.keys() == R.keys()
casos = sorted(P, key=lambda c: R[c] - P[c])
AZ, NA = '#2a6fb0', '#d9784a'
fig, ax = plt.subplots(figsize=(6.11, 4.2))
for i, c in enumerate(casos):
    d = R[c] - P[c]
    ax.plot([P[c], R[c]], [i, i], color='#3a9a5b' if d > 0.02 else '#c0392b' if d < -0.02 else '#b5b5b5', lw=1.6, zorder=1)
    ax.scatter(P[c], i, color=AZ, s=26, zorder=3, edgecolor='white', linewidth=0.5)
    ax.scatter(R[c], i, color=NA, s=26, zorder=3, edgecolor='white', linewidth=0.5)
ax.set_yticks(range(len(casos))); ax.set_yticklabels(casos, fontsize=10)
ax.set_ylabel('Caso'); ax.set_xlim(-0.02, 1.0); ax.set_xlabel('DSC de validación (imagen completa)')
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: ('%g' % v).replace('.', ',')))
ax.xaxis.grid(True, color='#e4e3df'); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=AZ, label='PlainConvUNet'),
                   Line2D([], [], marker='o', ls='', color=NA, label='ResEnc M'),
                   Line2D([], [], color='#3a9a5b', lw=1.6, label='mejora ResEnc M (> 0,02)'),
                   Line2D([], [], color='#c0392b', lw=1.6, label='empeora ResEnc M (< −0,02)')],
          loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=10, columnspacing=1.6)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=300, facecolor='white')
print('mejor ResEnc:', sum(R[c] > P[c] for c in casos), ' media P %.3f R %.3f' % (sum(P.values()) / 20, sum(R.values()) / 20))
