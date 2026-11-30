"""Curvas de entrenamiento de la partición 2 a partir de sus registros de nnU-Net.
Uso: python3 figura_curvas.py <curvas_fold2.json> <salida.png>"""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False})
E = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}; ep = np.array(sorted(E))
g = lambda k: np.array([E[e].get(k, np.nan) for e in ep])
tl, vl, pd, lr = g('train_loss'), g('val_loss'), g('pseudo_dice'), g('lr')
ema = np.zeros_like(pd); ema[0] = pd[0]
for i in range(1, len(pd)): ema[i] = 0.9 * ema[i - 1] + 0.1 * pd[i]   # media móvil de nnU-Net
coma = FuncFormatter(lambda v, p: ('%g' % v).replace('.', ','))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.11, 2.7))
a1.plot(ep, tl, color='#2a6fb0', lw=1, label='entrenamiento'); a1.plot(ep, vl, color='#d9784a', lw=1, label='validación')
a1.set_xlabel('Época'); a1.set_ylabel('Pérdida (Dice + entropía cruzada)'); a1.legend(frameon=False, fontsize=10)
a2.plot(ep, pd, color='#bbbbbb', lw=0.7, label='por época'); a2.plot(ep, ema, color='#3a9a5b', lw=1.4, label='media móvil')
a2.set_xlabel('Época'); a2.set_ylabel('Pseudo-Dice (parches)'); a2.set_ylim(0.4, 1); a2.legend(frameon=False, fontsize=10, loc='lower right')
for a, l in zip((a1, a2), '(a) (b)'.split()):
    a.yaxis.set_major_formatter(coma); a.grid(True, color='#e4e3df'); a.set_axisbelow(True)
    a.text(-0.02, 1.03, l, transform=a.transAxes, fontsize=11, fontweight='bold', va='bottom')
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=300, facecolor='white')
print('EMA final %.3f; EMA 200-249 min %.3f max %.3f' % (ema[-1], ema[200:].min(), ema[200:].max()))
