"""Localización de los fallos totales en los 400 casos de test (análisis exploratorio).
(a) Posición de cada GTV: distancia del centroide al plano medio y distancia bajo el vértice.
(b) Tasa de fallo por cuadrante (divisiones en las medianas), con IC de Wilson al 95 %.
Uso: python3 figura_localizacion.py <localizacion_test400.csv> <salida.png>"""
import sys, math, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h

d = pd.read_csv(sys.argv[1], dtype={'caso': str})
mx, my = d.lat_cen.median(), d.bajo_vertex.median()
fig, (a, b) = plt.subplots(1, 2, figsize=(6.11, 3.3), gridspec_kw={'width_ratios': [1.15, 1]})

ok, f = d[d.fallo == 0], d[d.fallo == 1]
a.scatter(ok.lat_cen, ok.bajo_vertex, s=9, c='#b9cfe6', edgecolors='none', label='Segmentado')
a.scatter(f.lat_cen, f.bajo_vertex, s=14, c='#1f4e7a', marker='x', linewidths=0.9, label='Fallo total')
a.axvline(mx, color='#888888', lw=0.7, ls='--'); a.axhline(my, color='#888888', lw=0.7, ls='--')
a.set_xlim(0, 62); a.set_ylim(160, 0)
a.set_xlabel('Distancia al plano medio (mm)'); a.set_ylabel('Distancia bajo el vértice (mm)')
fig.legend(*a.get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))
a.set_title('(a)', fontsize=11, fontweight='bold', loc='left')

cuad = [('Medial\ninferior', True, True), ('Medial\nsuperior', True, False),
        ('Lateral\ninferior', False, True), ('Lateral\nsuperior', False, False)]
res = []
for nom, med, inf in cuad:
    g = d[((d.lat_cen < mx) == med) & ((d.bajo_vertex > my) == inf)]
    res.append((nom, int(g.fallo.sum()), len(g)))
x = np.arange(4); p = [100 * k / n for _, k, n in res]; ci = [wilson(k, n) for _, k, n in res]
err = [[p[i] - 100 * ci[i][0] for i in range(4)], [100 * ci[i][1] - p[i] for i in range(4)]]
b.bar(x, p, 0.6, color='#2a6fb0', yerr=err, capsize=3, error_kw=dict(lw=0.8, ecolor='#444'))
for i, (_, k, n) in enumerate(res):
    b.text(x[i], 100 * ci[i][1] + 1.2, f'{k}/{n}', ha='center', va='bottom', fontsize=10, color='#333333')
b.axhline(100 * d.fallo.mean(), color='#999999', lw=0.7, ls=':')
b.set_xticks(x); b.set_xticklabels([r[0] for r in res], fontsize=10)
b.set_ylabel('Fallos totales (%)'); b.set_ylim(0, 40)
b.yaxis.set_major_formatter(FuncFormatter(lambda v, q: '%g' % v)); b.yaxis.grid(True, color='#e4e3df'); b.set_axisbelow(True)
b.set_title('(b)', fontsize=11, fontweight='bold', loc='left')
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(sys.argv[2], dpi=300, facecolor='white')
print(res, round(mx, 1), round(my, 1))
