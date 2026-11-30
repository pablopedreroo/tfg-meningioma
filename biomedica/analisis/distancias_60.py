"""HD95, ASSD y componentes conexas en los 60 casos de validación (particiones 0-2, PlainConvUNet).
Mismo método que el cálculo previo de la partición 0: superficie = máscara menos su erosión,
distancias euclídeas en mm con el espaciado original, conjunto de distancias en ambos sentidos.
Para acelerar, se recorta al cubo que contiene ambas máscaras (no cambia el resultado).
Uso: python3 distancias_60.py <carpeta_TFG>"""
import os, glob, json, sys
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

TFG = sys.argv[1]
GT = TFG + '/DATASET/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2'
FOLDS = {f: f'{TFG}/predicciones/plain_fold{f}/validation' for f in (0, 1, 2)}
MORF = json.load(open(TFG + '/morfometria_100_casos.json'))['casos']
EST = ndi.generate_binary_structure(3, 3)  # 26-conectividad

def cargar(p):
    im = nib.load(p)
    return np.asanyarray(im.dataobj) > 0, tuple(float(x) for x in im.header.get_zooms()[:3])

def recorte(*ms, margen=3):
    u = np.zeros_like(ms[0])
    for m in ms: u |= m
    if not u.any(): return ms
    idx = np.argwhere(u); lo = np.maximum(idx.min(0) - margen, 0); hi = idx.max(0) + margen + 1
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    return tuple(m[sl] for m in ms)

def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float('nan')

def hd95_assd(a, b, sp):
    if a.sum() == 0 or b.sum() == 0: return None, None
    a, b = recorte(a, b)
    sa = a ^ ndi.binary_erosion(a); sb = b ^ ndi.binary_erosion(b)
    d = np.concatenate([ndi.distance_transform_edt(~sb, sampling=sp)[sa],
                        ndi.distance_transform_edt(~sa, sampling=sp)[sb]])
    return float(np.percentile(d, 95)), float(d.mean())

def lcc(m):
    lab, n = ndi.label(m, EST)
    if n <= 1: return m, n
    tam = ndi.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(tam))), n

def fp_aislados(p, g, sp):
    """Componentes de la predicción sin solape con la referencia: tamaño y distancia mínima (mm) al GTV."""
    if g.sum() == 0 or p.sum() == 0: return []
    p, g = recorte(p, g)
    lab, n = ndi.label(p, EST); dt = ndi.distance_transform_edt(~g, sampling=sp); out = []
    for k in range(1, n + 1):
        c = lab == k
        if not np.logical_and(c, g).any():
            out.append(dict(vox=int(c.sum()), dist_mm=round(float(dt[c].min()), 1)))
    return out

filas = []
for f, carpeta in FOLDS.items():
    for p in sorted(glob.glob(carpeta + '/*.nii.gz')):
        caso = os.path.basename(p)[:-7]
        P, sp = cargar(p); G, _ = cargar(f'{GT}/{caso}/{caso}_gtv.nii.gz')
        assert P.shape == G.shape, caso
        h, s = hd95_assd(P, G, sp)
        Pl, ncp = lcc(P); hl, sl = hd95_assd(Pl, G, sp)
        m = MORF.get(caso, {})
        filas.append(dict(caso=caso, particion=f, dice=round(dice(P, G), 4),
            hd95=None if h is None else round(h, 2), assd=None if s is None else round(s, 2),
            dice_lcc=round(dice(Pl, G), 4), hd95_lcc=None if hl is None else round(hl, 2),
            assd_lcc=None if sl is None else round(sl, 2),
            ncomp_pred=int(ncp), ncomp_ref=m.get('ncomp'), vol_mL=m.get('vol_mL'),
            esfericidad=m.get('esfericidad_IBSI'),
            vol_pred_mL=round(float(P.sum()) * float(np.prod(sp)) / 1000, 3),
            espaciado=[round(x, 4) for x in sp], fp_aislados=fp_aislados(P, G, sp)))
        r = filas[-1]
        print('%d %s DSC=%.4f HD95=%s ASSD=%s comp=%d/%s FP=%s' % (f, caso, r['dice'], r['hd95'], r['assd'], ncp, r['ncomp_ref'], r['fp_aislados']), flush=True)

json.dump(filas, open('distancias_60.json', 'w'), indent=1, ensure_ascii=False)
print('guardado', len(filas))
