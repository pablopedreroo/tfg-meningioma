"""Acuerdo INT8 explícito-FP32 por caso en la previsión de Colab (ONNX Runtime, parche centrado en el tumor).
Uso: python3 figura_prevision.py <prevision_int8.json> <salida.pdf>"""
import sys, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10.5, 'axes.labelsize': 10.5,
                     'xtick.labelsize': 10, 'ytick.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False})
C = json.load(open(sys.argv[1]))['casos']
C = sorted(C, key=lambda c: c['dice_int8_vs_fp32'])
NOTA = {'0074': 'multifocal: parche entre las 2 lesiones', '0105': 'en placa (esfericidad 0,25)', '0093': 'fallo total del modelo'}
coma = FuncFormatter(lambda v, p: ('%.1f' % v).replace('.', ','))
fig, ax = plt.subplots(figsize=(6.11, 4.0))
for i, c in enumerate(C):
    k = c['caso'][13:17]; v = c['dice_int8_vs_fp32']; esp = k in NOTA
    ax.barh(i, v, 0.7, color='#8fb8e8' if esp else '#2a6fb0')
    if esp:
        ax.text(v + 0.01, i, ('%.3f' % v).replace('.', ',') + ' · ' + NOTA[k], va='center', fontsize=10)
ax.set_yticks(range(len(C))); ax.set_yticklabels([c['caso'][13:17] for c in C], fontsize=9.5)
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(coma); ax.set_ylim(-0.6, len(C) - 0.4)
ax.set_xlabel('Acuerdo INT8 explícito–FP32 (DSC entre las dos máscaras)'); ax.set_ylabel('Caso')
ax.xaxis.grid(True, color='#e4e3df'); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(sys.argv[2], facecolor='white')
