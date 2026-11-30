"""Tasa de fallo total por perfil de riesgo: validación (60, exploratorio) frente a test hipótesis registrada (400).
Uso: python3 figura_test400.py <salida.png>"""
import sys, math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False})
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
grupos = ['Resto', 'Perfil de riesgo', 'En placa', 'Menos de 1 mL']
val = [(3, 50), (4, 10), (2, 5), (2, 5)]          # 60 casos de validación (análisis exploratorio)
tst = [(33, 351), (19, 49), (5, 10), (14, 39)]    # 400 casos de test (hipótesis registrada)
x = np.arange(len(grupos)); w = 0.36
fig, ax = plt.subplots(figsize=(6.11, 3.1))
for off, datos, col, lab in [(-w / 2, val, '#b9cfe6', 'Validación (60 casos, exploratorio)'),
                             (w / 2, tst, '#2a6fb0', 'Test (400 casos, hipótesis registrada)')]:
    p = [100 * k / n for k, n in datos]; ci = [wilson(k, n) for k, n in datos]
    err = [[p[i] - 100 * ci[i][0] for i in range(4)], [100 * ci[i][1] - p[i] for i in range(4)]]
    ax.bar(x + off, p, w, color=col, label=lab, yerr=err, capsize=3, error_kw=dict(lw=0.8, ecolor='#444'))
    for i, (k, n) in enumerate(datos):
        ax.text(x[i] + off, 100 * ci[i][1] + 1.5, f'{k}/{n}', ha='center', va='bottom', fontsize=10, color='#333333')
ax.axvline(1.5, color='#bbbbbb', lw=0.8, ls=':')
ax.set_xticks(x); ax.set_xticklabels(grupos); ax.set_ylabel('Fallos totales (%)'); ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v)); ax.yaxis.grid(True, color='#e4e3df'); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=10, loc='upper left')
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=300, facecolor='white'); print('ok')
