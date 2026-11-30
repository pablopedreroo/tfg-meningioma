"""Descriptores automáticos de localización del GTV (TFG Biomédica, Pedrero).
Para cada caso: lee T1c y GTV del zip, reorienta a RAS, segmenta la cabeza
(umbral de Otsu + mayor componente + relleno) y calcula, en mm:
  - prof_min: distancia mínima de un vóxel del GTV a la superficie de la cabeza
  - lat_min / lat_cen: distancia al plano medio (mínima y del centroide)
  - bajo_vertex: distancia del centroide al vértice craneal (eje craneocaudal)
  - n_comp: componentes conexas del GTV (multifocalidad)
Uso: python3 descriptores_localizacion.py <zip> <salida.json> [max_casos]
Reanudable: los casos ya presentes en la salida no se recalculan."""
import sys, json, os, io, gzip, tempfile, time, zipfile
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

def cargar(z, nombre):
    with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as f:
        f.write(z.read(nombre)); ruta = f.name
    img = nib.as_closest_canonical(nib.load(ruta))
    datos = np.asarray(img.dataobj); zooms = img.header.get_zooms()[:3]
    os.unlink(ruta)
    return datos, np.array(zooms, float)

def otsu(v):
    h, b = np.histogram(v, 256); c = (b[:-1] + b[1:]) / 2
    w = np.cumsum(h); m = np.cumsum(h * c); wt, mt = w[-1], m[-1]
    var = (mt * w - m * wt) ** 2 / np.maximum(w * (wt - w), 1e-9)
    return c[np.argmax(var)]

def cabeza(t1):
    v = t1[t1 > 0]; v = v[v < np.percentile(v, 99.5)]
    m = t1 > otsu(v) * 0.5
    m = ndi.binary_opening(m, iterations=2)
    m = ndi.binary_closing(m, iterations=2)
    lab, n = ndi.label(m)
    if n > 1:
        tam = ndi.sum(m, lab, range(1, n + 1)); m = lab == (np.argmax(tam) + 1)
    for k in range(m.shape[2]):
        m[:, :, k] = ndi.binary_fill_holes(m[:, :, k])
    return m

def submuestrear(t1, gtv, zo, paso_mm=2.0):
    st = [max(1, int(round(paso_mm / z))) for z in zo]
    t = t1[::st[0], ::st[1], ::st[2]]
    sh = [int(np.ceil(n / k)) * k for n, k in zip(gtv.shape, st)]
    gp = np.zeros(sh, bool); gp[:gtv.shape[0], :gtv.shape[1], :gtv.shape[2]] = gtv > 0
    g = gp.reshape(sh[0]//st[0], st[0], sh[1]//st[1], st[1], sh[2]//st[2], st[2]).any(axis=(1, 3, 5))
    g = g[:t.shape[0], :t.shape[1], :t.shape[2]]
    return t, g, zo * np.array(st)

def descriptores(t1, gtv, zo):
    if not (gtv > 0).any(): return None
    _, n = ndi.label(gtv > 0, structure=np.ones((3, 3, 3)))
    t1, g, zo = submuestrear(t1, gtv, zo)
    h = cabeza(t1) | g
    edt = ndi.distance_transform_edt(h, sampling=zo)
    idx = np.argwhere(g); cen = idx.mean(0)
    zlo, zhi = idx[:, 2].min(), idx[:, 2].max()
    xv = np.nonzero(h[:, :, zlo:zhi + 1])[0]
    p2, p98 = np.percentile(xv, [2, 98]); mid = (p2 + p98) / 2.0
    xs = np.array([p2, p98])
    zs = np.argwhere(h.any(axis=(0, 1)))[:, 0]
    return dict(prof_min=float(edt[g].min()), prof_cen=float(edt[tuple(np.round(cen).astype(int))]),
                lat_min=float(np.abs(idx[:, 0] - mid).min() * zo[0]),
                lat_cen=float(abs(cen[0] - mid) * zo[0]),
                lado='D' if cen[0] > mid else 'I',
                bajo_vertex=float((zs.max() - cen[2]) * zo[2]),
                vertex_truncado=bool(h[:, :, -1].sum() > 50),
                altura_cabeza=float((zs.max() - zs.min()) * zo[2]),
                ancho_cabeza=float((xs.max() - xs.min()) * zo[0]),
                n_comp=int(n), zooms=[float(x) for x in zo])

def main():
    zp, out = sys.argv[1], sys.argv[2]; lim = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    res = json.load(open(out)) if os.path.exists(out) else {}
    z = zipfile.ZipFile(zp); casos = sorted({n.split('/')[0] for n in z.namelist()})
    desde = int(os.environ.get('DESDE', '0'))
    hasta = int(os.environ.get('HASTA', '100000'))
    casos = [c for c in casos if desde <= int(c.split('-')[3]) < hasta]
    hechos = 0; t0 = time.time()
    for c in casos:
        if c in res: continue
        if hechos >= lim: break
        t1, zo = cargar(z, f'{c}/{c}_t1c.nii.gz'); g, _ = cargar(z, f'{c}/{c}_gtv.nii.gz')
        try: res[c] = descriptores(t1.astype(np.float32), g, zo)
        except Exception as e: res[c] = {'error': str(e)}
        hechos += 1
        with open(out + '.tmp', 'w') as f: json.dump(res, f)
        os.replace(out + '.tmp', out)
    print(f'{hechos} casos en {time.time()-t0:.0f} s; total {len(res)}/{len(casos)}')

if __name__ == '__main__': main()
