"""Rellena el capítulo de resultados de la memoria de Electrónica con la salida de la Jetson.

Entrada (la carpeta de trabajo de la placa, tal cual, o el zip descomprimido):
  motores/resultados_motores.json        <- 03_construir_y_auditar.py (+ quinto motor)
  motores/capas_<motor>.json             <- trtexec --exportLayerInfo
  resultados/<motor>/tiempos.json        <- 05_inferir_y_cronometrar.py

Salida:
  <memoria>/capitulos/jetson/*.tex       tablas (se cargan con \\input desde 04_resultados.tex y el apéndice B)
  <memoria>/figuras/jetson_*.pdf         figuras
  <memoria>/capitulos/jetson/resumen.json

Uso: python3 rellenar_electronica.py <carpeta_placa> <carpeta_memoria_electronica>
"""
import sys, os, json, collections, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
PLACA, MEM = sys.argv[1], sys.argv[2]
MOT = ['fp32', 'fp16', 'int8_implicito', 'int8_explicito', 'int8_explicito_v2']
NOM = {'fp32': 'FP32', 'fp16': 'FP16', 'int8_implicito': 'INT8 implícito', 'int8_explicito': 'INT8 explícito',
       'int8_explicito_v2': 'INT8 explícito v2'}
COL = {'fp32': '#7a7a7a', 'fp16': '#2a6fb0', 'int8_implicito': '#d9784a', 'int8_explicito': '#8fbf9f',
       'int8_explicito_v2': '#2e7d4f'}
TIPOS = [('CaskConvolution', 'Conv.', 23), ('CaskDeconvolutionV2', 'Transp.', 5),
         ('PluginV2', 'InstanceNorm', 22), ('PointWiseV2', 'LeakyReLU', 22)]
OUT_T, OUT_F = os.path.join(MEM, 'capitulos', 'jetson'), os.path.join(MEM, 'figuras')
os.makedirs(OUT_T, exist_ok=True); os.makedirs(OUT_F, exist_ok=True)
c = lambda x, n=2: '---' if x is None else (f'{x:.{n}f}').replace('.', ',')
coma = FuncFormatter(lambda v, p: ('%g' % v).replace('.', ','))

motores = json.load(open(os.path.join(PLACA, 'motores', 'resultados_motores.json')))
T = {m: json.load(open(os.path.join(PLACA, 'resultados', m, 'tiempos.json')))
     for m in MOT if os.path.exists(os.path.join(PLACA, 'resultados', m, 'tiempos.json'))}
MOT = [m for m in MOT if m in T and m in motores]
R = {m: {} for m in MOT}

def prec(capa):
    ins = capa.get('Inputs') or []
    f = str(ins[0].get('Format/Datatype', '')).lower() if ins and isinstance(ins[0], dict) else ''
    return 'INT8' if 'int8' in f else 'FP16' if ('fp16' in f or 'half' in f) else 'FP32'

# ---------- Auditoría por tipo de capa (a partir del JSON de capas de trtexec) ----------
AUD = {}
for m in MOT:
    L = json.load(open(os.path.join(PLACA, 'motores', 'capas_%s.json' % m)))['Layers']
    cnt = collections.Counter((l['LayerType'], prec(l)) for l in L)
    d = {'total': len(L), 'reformat': sum(v for (t, p), v in cnt.items() if t == 'Reformat')}
    for t, _, n in TIPOS:
        d[t] = {p: cnt.get((t, p), 0) for p in ('INT8', 'FP16', 'FP32')}
    d['calc_int8'] = sum(d[t]['INT8'] for t, _, _ in TIPOS)
    d['calc_fp16'] = sum(d[t]['FP16'] for t, _, _ in TIPOS)
    d['calc_total'] = sum(n for _, _, n in TIPOS)
    d['pct_int8_script'] = (motores[m].get('auditoria') or {}).get('pct_int8')
    AUD[m] = d
    R[m].update(capas_motor=len(L), reformat=d['reformat'], calc_int8=d['calc_int8'],
                calc_total=d['calc_total'], pct_int8_script=d['pct_int8_script'],
                conv_int8=d['CaskConvolution']['INT8'], in_int8=d['PluginV2']['INT8'],
                motor_MB=motores[m].get('tam_MB'), lat_trtexec_ms=motores[m].get('latencia_ms'))

with open(os.path.join(OUT_T, 'tabla_cobertura.tex'), 'w') as f:
    f.write('\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lcccccccc}\n\\toprule\n'
            ' & & \\multicolumn{4}{c}{\\textbf{Capas de cálculo en INT8}} & & & \\\\\n\\cmidrule(lr){3-6}\n'
            '\\textbf{Motor} & \\textbf{Capas} & \\textbf{Conv.} & \\textbf{Transp.} & \\textbf{InstNorm} & '
            '\\textbf{LReLU} & \\textbf{Total} & \\textbf{Reformat} & \\textbf{INT8 (\\%)}\\\\\n'
            ' & & (23) & (5) & (22) & (22) & (72) & & \\\\\n\\midrule\n')
    for m in MOT:
        a = AUD[m]
        f.write(f"{NOM[m]} & {a['total']} & {a['CaskConvolution']['INT8']} & {a['CaskDeconvolutionV2']['INT8']} & "
                f"{a['PluginV2']['INT8']} & {a['PointWiseV2']['INT8']} & {a['calc_int8']} & {a['reformat']} & "
                f"{c(a['pct_int8_script'], 1)}\\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')

# ---------- Exactitud y seguridad ----------
def casos(m): return {k['caso'].replace('BraTS-MEN-RT-', '').replace('-1', ''): k for k in T[m]['casos']}
C = {m: casos(m) for m in MOT}
IDS = sorted(C['fp32'])
validos = [k for k in IDS if C['fp32'][k].get('dice_pytorch_ref', 1) >= 0.10]
with open(os.path.join(OUT_T, 'tabla_exactitud.tex'), 'w') as f:
    f.write('\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lcccccccc}\n\\toprule\n\\textbf{Motor} & \\textbf{DSC} & \\textbf{Mediana} & '
            '\\textbf{Acuerdo} & \\textbf{Ac.\\,mín.} & \\textbf{HD95} & \\textbf{ASSD} & \\textbf{Fallos} & '
            '\\textbf{Vuelcos}\\\\\n\\midrule\n')
    for m in MOT:
        s = T[m]['resumen']; v = s.get('vuelcos', [])
        acmin = min(C[m][k]['dice_vs_pytorch'] for k in validos)
        n_bajo = sum(C[m][k]['dice_vs_pytorch'] < 0.90 for k in validos)
        R[m].update(dice_medio=s['dice_medio'], dice_mediana=s['dice_mediana'], acuerdo=s['acuerdo_medio_con_pytorch'],
                    acuerdo_min_validos=acmin, validos_acuerdo_menor_090=n_bajo, hd95=s['hd95_mediana_mm'],
                    hd95_medio=s.get('hd95_medio_mm'), assd=s['assd_mediana_mm'], fallos=s['fallos_totales'], vuelcos=v)
        f.write(f"{NOM[m]} & {c(s['dice_medio'], 3)} & {c(s['dice_mediana'], 3)} & {c(s['acuerdo_medio_con_pytorch'], 3)} & "
                f"{c(acmin, 3)} & {c(s['hd95_mediana_mm'])} & {c(s['assd_mediana_mm'])} & {s['fallos_totales']}/{s['n_casos']} & "
                f"{'---' if m == 'fp32' else len(v)}\\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')

# ---------- Tiempos ----------
base = T['fp32']['resumen']['t_total_s']
with open(os.path.join(OUT_T, 'tabla_tiempos.tex'), 'w') as f:
    f.write('\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lccccccc}\n\\toprule\n\\textbf{Motor} & \\textbf{ms/parche} & \\textbf{Total} & '
            '\\textbf{GPU} & \\textbf{GPU (\\%)} & \\textbf{Transf.} & \\textbf{Orquest.} & \\textbf{Aceleración}\\\\\n\\midrule\n')
    for m in MOT:
        s = T[m]['resumen']; ac = base / s['t_total_s']
        R[m].update(t_total=s['t_total_s'], t_gpu=s['t_gpu_s'], pct_gpu=s['pct_gpu'], t_transf=s['t_transfer_s'],
                    t_orq=s['t_orquestacion_s'], aceleracion=round(ac, 2))
        f.write(f"{NOM[m]} & {c(motores[m].get('latencia_ms'), 0)} & {c(s['t_total_s'])} & {c(s['t_gpu_s'])} & "
                f"{c(s['pct_gpu'], 1)} & {c(s['t_transfer_s'])} & {c(s['t_orquestacion_s'])} & {c(ac)}$\\times$\\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')

# ---------- Recursos ----------
with open(os.path.join(OUT_T, 'tabla_recursos.tex'), 'w') as f:
    f.write('\\begin{tabularx}{\\textwidth}{l*{6}{>{\\centering\\arraybackslash}X}}\n\\toprule\n\\textbf{Motor} & '
            '\\textbf{Motor (MB)} & \\textbf{RAM pico (MB)} & \\textbf{Incr. RAM (MB)} & \\textbf{Potencia media (W)} & '
            '\\textbf{Potencia dinámica (W)} & \\textbf{Energía (J/vol.)}\\\\\n\\midrule\n')
    for m in MOT:
        r = T[m]['resumen']['recursos']; inf = r['inferencia']
        R[m].update(ram_pico=inf['ram_pico_mb'], ram_inc=r['ram_incremento_mb'], potencia_W=inf['potencia_media_mw'] / 1000,
                    potencia_din_W=r['potencia_dinamica_mw'] / 1000, energia_J=r['energia_por_volumen_J'],
                    potencia_reposo_W=r['reposo']['potencia_media_mw'] / 1000)
        f.write(f"{NOM[m]} & {c(motores[m].get('tam_MB'), 1)} & {inf['ram_pico_mb']} & {r['ram_incremento_mb']} & "
                f"{c(inf['potencia_media_mw'] / 1000)} & {c(r['potencia_dinamica_mw'] / 1000)} & {c(r['energia_por_volumen_J'], 1)}\\\\\n")
    f.write('\\bottomrule\n\\end{tabularx}\n')

# ---------- Apéndice B: tres tablas por caso ----------
def tabla_caso(nombre, clave, n, ref=False):
    with open(os.path.join(OUT_T, nombre), 'w') as f:
        cols = (['PyTorch'] if ref else []) + [NOM[m].replace('INT8 ', 'INT8\\,') for m in MOT]
        f.write('\\begin{tabular}{l' + 'c' * len(cols) + '}\n\\toprule\n\\textbf{Caso} & ' +
                ' & '.join('\\textbf{%s}' % x for x in cols) + '\\\\\n\\midrule\n')
        for k in IDS:
            fila = [k] + ([c(C['fp32'][k].get('dice_pytorch_ref'), n)] if ref else [])
            fila += [c(C[m][k].get(clave), n) for m in MOT]
            f.write(' & '.join(fila) + '\\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
tabla_caso('tabla_caso_dsc.tex', 'dice_vs_gt', 3, ref=True)
tabla_caso('tabla_caso_acuerdo.tex', 'dice_vs_pytorch', 3)
tabla_caso('tabla_caso_hd95.tex', 'hd95_mm', 1)

# ---------- Figura: descomposición del tiempo ----------
fig, ax = plt.subplots(figsize=(6.11, 2.7)); y = np.arange(len(MOT))[::-1]
g = [T[m]['resumen']['t_gpu_s'] for m in MOT]; t = [T[m]['resumen']['t_transfer_s'] for m in MOT]
o = [T[m]['resumen']['t_orquestacion_s'] for m in MOT]
ax.barh(y, g, color='#2a6fb0', label='cálculo en GPU', height=0.62)
ax.barh(y, t, left=g, color='#9cc3e8', label='transferencias CPU–GPU', height=0.62)
ax.barh(y, o, left=np.add(g, t), color='#d9d6cf', label='orquestación (CPU)', height=0.62)
for yy, m in zip(y, MOT):
    tot = T[m]['resumen']['t_total_s']
    ax.text(tot + 0.25, yy, c(tot, 1) + ' s', va='center', fontsize=10, color='#333333')
ax.set_yticks(y); ax.set_yticklabels([NOM[m] for m in MOT]); ax.set_xlabel('Tiempo medio por volumen (s)')
ax.set_xlim(0, max(T[m]['resumen']['t_total_s'] for m in MOT) * 1.13)
ax.xaxis.set_major_formatter(coma); ax.xaxis.grid(True, color='#e4e3df'); ax.set_axisbelow(True)
ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT_F, 'jetson_tiempos.pdf'), bbox_inches='tight', pad_inches=0.04); plt.close(fig)

# ---------- Figura: precisión de las 72 capas de cálculo, por tipo ----------
fig, axs = plt.subplots(1, 4, figsize=(6.11, 2.5), sharey=True, gridspec_kw={'wspace': 0.28})
pcol = {'INT8': '#2e7d4f', 'FP16': '#2a6fb0', 'FP32': '#c9c6bf'}
y = np.arange(len(MOT))[::-1]
for ax, (t, nt, n) in zip(axs, TIPOS):
    left = np.zeros(len(MOT))
    for p in ('INT8', 'FP16', 'FP32'):
        v = np.array([AUD[m][t][p] for m in MOT])
        ax.barh(y, v, left=left, color=pcol[p], height=0.62, label=p if t == 'CaskConvolution' else None)
        left += v
    ax.set_xlim(0, n); ax.set_xticks([0, n]); ax.tick_params(axis='x', labelsize=8.5); ax.set_title('%s (%d)' % (nt, n), fontsize=10)
    ax.tick_params(axis='y', length=0)
axs[0].set_yticks(y); axs[0].set_yticklabels([NOM[m] for m in MOT])
fig.legend(loc='lower center', bbox_to_anchor=(0.55, 0.99), ncol=3, frameon=False, fontsize=10)
fig.savefig(os.path.join(OUT_F, 'jetson_cobertura.pdf'), bbox_inches='tight', pad_inches=0.04); plt.close(fig)

# ---------- Figura: acuerdo por caso con PyTorch ----------
fig, ax = plt.subplots(figsize=(6.11, 2.9))
for j, m in enumerate(MOT):
    ks = IDS; v = np.array([C[m][k]['dice_vs_pytorch'] for k in ks])
    x = np.full(len(v), j) + np.linspace(-0.2, 0.2, len(v))
    falla = np.array([k not in validos for k in ks])
    ax.scatter(x[~falla], v[~falla], s=17, color=COL[m], edgecolor='white', linewidth=0.4, zorder=3)
    ax.scatter(x[falla], v[falla], s=17, facecolor='white', edgecolor=COL[m], linewidth=0.9, zorder=3)
    for k, xx, vv in zip(ks, x, v):
        if k in validos and k in T[m]['resumen'].get('vuelcos', []) or (k in validos and vv < 0.2):
            ax.annotate(k, (xx, vv), xytext=(6, 2), textcoords='offset points', fontsize=10, color='#b03a2e')
ax.set_xticks(range(len(MOT))); ax.set_xticklabels([NOM[m] for m in MOT], fontsize=10)
ax.set_ylabel('Acuerdo con PyTorch (DSC)'); ax.set_ylim(0, 1.04); ax.yaxis.set_major_formatter(coma)
ax.yaxis.grid(True, color='#e4e3df'); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUT_F, 'jetson_acuerdo.pdf'), bbox_inches='tight', pad_inches=0.04); plt.close(fig)

# ---------- Figura: compromiso velocidad frente a fidelidad ----------
fig, ax = plt.subplots(figsize=(6.11, 3.3))
for m in MOT:
    xx, yy = R[m]['aceleracion'], R[m]['acuerdo_min_validos']
    ax.scatter(xx, yy, s=30 + 0.9 * R[m]['energia_J'], color=COL[m], edgecolor='white', linewidth=0.8, zorder=3, alpha=0.95)
    dx, dy, ha = {'fp32': (11, 13, 'left'), 'fp16': (10, 0, 'left'), 'int8_implicito': (-12, 20, 'right'),
                  'int8_explicito': (-13, -12, 'right'), 'int8_explicito_v2': (13, -6, 'left')}[m]
    ax.annotate('%s\n%s J' % (NOM[m], c(R[m]['energia_J'], 0)), (xx, yy), xytext=(dx, dy), textcoords='offset points',
                fontsize=10, ha=ha, va='center')
ax.axhline(0.10, color='#b03a2e', lw=0.8, ls='--'); ax.text(0.08, 0.12, 'umbral de fallo total (0,10)', color='#b03a2e',
                                                           fontsize=10, ha='left')
ax.set_xlim(0, 4.8); ax.set_ylim(0, 1.18)
ax.set_xlabel('Aceleración respecto al motor FP32 (tiempo por volumen)')
ax.set_ylabel('Acuerdo mínimo con PyTorch\n(18 casos válidos)')
ax.xaxis.set_major_formatter(coma); ax.yaxis.set_major_formatter(coma)
ax.grid(True, color='#e4e3df'); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUT_F, 'jetson_compromiso.pdf'), bbox_inches='tight', pad_inches=0.04); plt.close(fig)

json.dump(R, open(os.path.join(OUT_T, 'resumen.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
print('\nTablas en', OUT_T, '| figuras en', OUT_F)
