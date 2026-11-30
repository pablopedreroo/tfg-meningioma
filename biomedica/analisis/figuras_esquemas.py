"""Esquemas de la memoria de Biomédica: procedimiento y arquitectura PlainConvUNet.
Uso: python3 figuras_esquemas.py <carpeta_salida>"""
import sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10})
OUT = sys.argv[1]
INK, INK2, AZUL, CLARO, NAR, NARB = '#1b1b1b', '#55534f', '#2a6fb0', '#dbe8f6', '#f6e3d6', '#c0662e'

# ---------------- 1. Procedimiento ----------------
fig, ax = plt.subplots(figsize=(6.11, 3.35)); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis('off')
def caja(x, y, w, h, titulo, cuerpo, fc='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=AZUL, lw=1))
    ax.text(x + w / 2, y + h - 2.2, titulo, ha='center', va='top', fontsize=10, fontweight='bold', color=INK)
    ax.text(x + w / 2, y + h - 7.0, cuerpo, ha='center', va='top', fontsize=10, color=INK, linespacing=1.25)
def flecha(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1))
W, H, Y = 18.2, 25, 27
xs = [0.5, 20.9, 41.3, 61.7, 82.1]
pasos = [('1. Datos', 'BraTS-MEN-RT\n2024: 500 casos\nsubconjunto: 100\nT1c en espacio\nnativo, con cráneo'),
         ('2. Preproceso', 'automático\n(nnU-Net)\nremuestreo a\n1,40×0,94×0,94 mm\nnormalización z'),
         ('3. Entrenamiento', 'validación cruzada\nen 3 particiones\n80 entrenan,\n20 validan\n250 épocas'),
         ('4. Evaluación', '60 pacientes\nno vistos\nDSC, HD95\ny ASSD\nfallo: DSC < 0,10'),
         ('5. Fallos', 'esfericidad\ny volumen\nperfiles de riesgo\nfalsos positivos\npostprocesado')]
for i, (x, (t, c)) in enumerate(zip(xs, pasos)):
    caja(x, Y, W, H, t, c, fc=CLARO if i in (2, 4) else 'white')
    if i < 4: flecha(x + W + 0.3, Y + H / 2, xs[i + 1] - 0.3, Y + H / 2)
caja(36.5, 2, 27.8, 16, 'Comparación de arquitecturas', 'ResEnc M frente a PlainConvUNet\npartición 0, pareada por paciente')
flecha(50.4, 18.4, 50.4, 26.7)
caja(70.5, 2, 29.3, 16, 'Despliegue (otro TFG)', 'modelo FP32 de la partición 0\ncuantizado a INT8 en una\nJetson Orin Nano', fc=NAR)
flecha(59.8, 27.5, 72, 18.6)
fig.savefig(OUT + '/procedimiento.pdf', facecolor='white', bbox_inches='tight', pad_inches=0.02); plt.close(fig)

# ---------------- 2. Arquitectura ----------------
canales = [32, 64, 128, 256, 320, 320]
tam = ['80×192×160', '40×96×80', '20×48×40', '10×24×20', '5×12×10', '5×6×5']
fig, ax = plt.subplots(figsize=(6.11, 3.7)); ax.set_xlim(0, 100); ax.set_ylim(-15, 60); ax.axis('off')
dy, x0, xd, h = 9.0, 6, 70, 5.4
anchos = [3 + c / 320 * 8 for c in canales]
for n in range(6):
    y = 52 - n * dy; w = anchos[n]; xe = x0 + n * 4.8
    ax.add_patch(Rectangle((xe, y - h / 2), w, h, fc=CLARO, ec=AZUL, lw=0.9))
    ax.text(xe + w / 2, y, str(canales[n]), ha='center', va='center', fontsize=10)
    if n < 5:
        xdn = xd - n * 4.8
        ax.add_patch(Rectangle((xdn, y - h / 2), w, h, fc=NAR, ec=NARB, lw=0.9))
        ax.text(xdn + w / 2, y, str(canales[n]), ha='center', va='center', fontsize=10)
        ax.annotate('', xy=(xdn - 0.5, y), xytext=(xe + w + 0.5, y),
                    arrowprops=dict(arrowstyle='-|>', color='#8a8a8a', lw=0.8, ls=(0, (3, 2))))
        ax.text((xe + w + xdn) / 2, y + 0.9, tam[n], ha='center', va='bottom', fontsize=10, color=INK2)
        # bajada en el codificador
        ax.annotate('', xy=(x0 + (n + 1) * 4.8 + 1.2, y - dy + h / 2 + 0.2), xytext=(xe + 1.2, y - h / 2 - 0.2),
                    arrowprops=dict(arrowstyle='-|>', color=AZUL, lw=0.9))
        # subida en el decodificador
        xprev = xd - (n + 1) * 4.8 if n < 4 else x0 + 5 * 4.8
        ax.annotate('', xy=(xdn + w - 1.2, y - h / 2 - 0.2), xytext=(xprev + anchos[n + 1] - 1.2, y - dy + h / 2 + 0.2),
                    arrowprops=dict(arrowstyle='-|>', color=NARB, lw=0.9))
    else:
        ax.text(xe + w + 1.5, y, tam[n] + ' (nivel más profundo)', ha='left', va='center', fontsize=10, color=INK2)
ax.annotate('', xy=(x0 - 0.3, 52), xytext=(x0 - 5, 52), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1))
ax.text(x0 - 5.2, 55.2, 'T1c', ha='left', fontsize=10)
ax.annotate('', xy=(xd + anchos[0] + 5, 52), xytext=(xd + anchos[0] + 0.4, 52), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1))
ax.text(xd + anchos[0] + 5.5, 52, 'fondo / GTV', ha='left', va='center', fontsize=10)
leyenda = [(CLARO, AZUL, 'Codificador: 2 × (conv. 3×3×3, InstanceNorm, LeakyReLU)'),
           (NAR, NARB, 'Decodificador: conv. transpuesta, concatenación, 2 conv.')]
for i, (fc, ec, t) in enumerate(leyenda):
    yy = -0.5 - i * 4.3
    ax.add_patch(Rectangle((2, yy - 1.1), 3, 2.2, fc=fc, ec=ec, lw=0.9)); ax.text(6.3, yy, t, va='center', fontsize=10)
ax.plot([2, 5], [-9.1, -9.1], color='#8a8a8a', lw=0.8, ls=(0, (3, 2))); ax.text(6.3, -9.1, 'Conexión de salto', va='center', fontsize=10)
ax.annotate('', xy=(4.6, -13.4 - 1.2), xytext=(2.4, -13.4 + 1.2), arrowprops=dict(arrowstyle='-|>', color=AZUL, lw=0.9))
ax.text(6.3, -13.4, 'Reducción de resolución (codificador) y', va='center', fontsize=10)
ax.annotate('', xy=(59.6, -13.4 + 1.2), xytext=(57.4, -13.4 - 1.2), arrowprops=dict(arrowstyle='-|>', color=NARB, lw=0.9))
ax.text(61.3, -13.4, 'aumento (decodificador)', va='center', fontsize=10)
fig.savefig(OUT + '/arquitectura_unet.pdf', facecolor='white', bbox_inches='tight', pad_inches=0.02); plt.close(fig)
print('ok')
