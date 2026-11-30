#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_evaluar_por_caso.py   [PC, Colab o Jetson - solo necesita las mascaras]
=====================================================================
Evalua un conjunto de segmentaciones predichas frente a la referencia, y
—esto es lo que lo diferencia del procedimiento habitual— lo hace CASO A
CASO, no solo en promedio.

QUE CALCULA Y POR QUE:
  * DSC (Dice)        : solapamiento global. La metrica clasica.
  * HD95              : distancia de Hausdorff al percentil 95, en mm.
                        Mide el peor desajuste del BORDE (descartando el 5%
                        de valores extremos). En radioterapia esto importa
                        mas que el Dice: el borde del contorno es el que
                        define hasta donde llega la dosis.
  * ASSD              : distancia media entre superficies, en mm.
  * TASA DE FALLO     : porcentaje de casos con DSC = 0 (falso negativo
                        total). En radioterapia no es un error graduable,
                        es un fallo de seguridad.
  * VUELCOS DE CASO   : si se pasa un resultado de referencia (--baseline),
                        detecta que casos eran validos y han pasado a fallo
                        tras cuantizar. ESTA es la metrica de seguridad del
                        TFG, y no aparece en los trabajos previos.

USO:
  python3 04_evaluar_por_caso.py \
      --pred  ./pred_int8_explicito \
      --ref   /ruta/gt_segmentations \
      --etiqueta int8_explicito \
      --baseline resultados_fp32.json \
      --out resultados_int8_explicito.json
=====================================================================
"""
import argparse, glob, json, os, sys
import numpy as np


def log(m): print("[eval] " + m, flush=True)


def dice(a, b):
    inter = np.logical_and(a, b).sum()
    s = a.sum() + b.sum()
    return float(2.0 * inter / s) if s > 0 else float("nan")


def distancias_superficie(a, b, spacing):
    """Distancias (mm) de cada punto de la superficie de A a la superficie de B
    y viceversa. Usa la transformada de distancia euclidea con espaciado real."""
    from scipy import ndimage as ndi
    if a.sum() == 0 or b.sum() == 0:
        return None, None
    # superficie = voxeles del objeto que tocan el exterior
    sa = np.logical_xor(a, ndi.binary_erosion(a))
    sb = np.logical_xor(b, ndi.binary_erosion(b))
    if sa.sum() == 0 or sb.sum() == 0:
        return None, None
    # distancia al objeto B para cada voxel
    dt_b = ndi.distance_transform_edt(~sb, sampling=spacing)
    dt_a = ndi.distance_transform_edt(~sa, sampling=spacing)
    return dt_b[sa], dt_a[sb]


def hd95_assd(a, b, spacing):
    d_ab, d_ba = distancias_superficie(a, b, spacing)
    if d_ab is None:
        return None, None
    todas = np.concatenate([d_ab, d_ba])
    hd95 = float(np.percentile(todas, 95))
    assd = float(todas.mean())
    return hd95, assd


def cargar(path):
    import nibabel as nib
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj)
    spacing = tuple(float(x) for x in img.header.get_zooms()[:3])
    return arr, spacing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="Carpeta con las mascaras predichas (.nii.gz)")
    ap.add_argument("--ref", required=True, help="Carpeta con las referencias (.nii.gz)")
    ap.add_argument("--etiqueta", default="modelo")
    ap.add_argument("--baseline", default=None,
                    help="JSON de un run previo (p.ej. FP32) para detectar vuelcos")
    ap.add_argument("--sin_hd95", action="store_true", help="Salta HD95/ASSD (mas rapido)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    preds = sorted(glob.glob(os.path.join(args.pred, "*.nii.gz")))
    preds = [p for p in preds if not os.path.basename(p).startswith(".")]
    assert preds, "No hay .nii.gz en " + args.pred
    log("Casos a evaluar: %d" % len(preds))

    filas = []
    for p in preds:
        nombre = os.path.basename(p).replace(".nii.gz", "")
        r = os.path.join(args.ref, nombre + ".nii.gz")
        if not os.path.exists(r):
            log("  AVISO: sin referencia para %s, lo salto" % nombre); continue
        ap_, sp = cargar(p)
        ar_, _ = cargar(r)
        A = ap_ > 0
        B = ar_ > 0
        if A.shape != B.shape:
            log("  AVISO: formas distintas en %s (%s vs %s), lo salto" % (nombre, A.shape, B.shape))
            continue
        d = dice(A, B)
        h, s = (None, None)
        if not args.sin_hd95:
            try:
                h, s = hd95_assd(A, B, sp)
            except Exception as e:
                log("  aviso HD95 en %s: %s" % (nombre, e))
        filas.append(dict(caso=nombre, dice=round(d, 4),
                          hd95_mm=round(h, 2) if h is not None else None,
                          assd_mm=round(s, 2) if s is not None else None,
                          vox_pred=int(A.sum()), vox_ref=int(B.sum())))
        log("  %-28s DSC=%.4f  HD95=%s" % (nombre, d, ("%.2f" % h) if h is not None else "n/d"))

    ds = [f["dice"] for f in filas]
    fallos = [f["caso"] for f in filas if f["dice"] == 0.0]
    hs = [f["hd95_mm"] for f in filas if f["hd95_mm"] is not None]

    import statistics as st
    resumen = dict(
        etiqueta=args.etiqueta, n=len(filas),
        dice_medio=round(st.mean(ds), 4) if ds else None,
        dice_mediana=round(st.median(ds), 4) if ds else None,
        dice_desv=round(st.stdev(ds), 4) if len(ds) > 1 else None,
        hd95_medio=round(st.mean(hs), 2) if hs else None,
        hd95_mediana=round(st.median(hs), 2) if hs else None,
        n_fallos=len(fallos), tasa_fallo_pct=round(100.0 * len(fallos) / len(filas), 1) if filas else None,
        casos_fallo=fallos)

    # ---- comparacion con la referencia: vuelcos de caso ----
    comparacion = None
    if args.baseline and os.path.exists(args.baseline):
        base = json.load(open(args.baseline))
        bd = {f["caso"]: f["dice"] for f in base.get("casos", [])}
        vuelcos, recuperados, deltas = [], [], []
        for f in filas:
            if f["caso"] in bd:
                antes, ahora = bd[f["caso"]], f["dice"]
                deltas.append(ahora - antes)
                if antes > 0 and ahora == 0: vuelcos.append(f["caso"])
                if antes == 0 and ahora > 0: recuperados.append(f["caso"])
        comparacion = dict(
            baseline=base.get("resumen", {}).get("etiqueta", base.get("etiqueta", "referencia")),
            delta_dice_medio=round(st.mean(deltas), 4) if deltas else None,
            peor_caida=round(min(deltas), 4) if deltas else None,
            casos_vueltos_a_fallo=vuelcos, n_vuelcos=len(vuelcos),
            casos_recuperados=recuperados)

    salida = dict(resumen=resumen, comparacion=comparacion, casos=filas)
    json.dump(salida, open(args.out, "w"), indent=2)

    print("\n" + "=" * 68)
    print("RESUMEN  [%s]" % args.etiqueta)
    print("=" * 68)
    print("  casos            : %d" % resumen["n"])
    print("  DSC medio        : %s" % resumen["dice_medio"])
    print("  DSC mediana      : %s" % resumen["dice_mediana"])
    print("  HD95 mediana (mm): %s" % resumen["hd95_mediana"])
    print("  fallos totales   : %d  (%.1f %%)  %s" %
          (resumen["n_fallos"], resumen["tasa_fallo_pct"] or 0, resumen["casos_fallo"]))
    if comparacion:
        print("\n  --- frente a %s ---" % comparacion["baseline"])
        print("  variacion media del DSC : %+.4f" % (comparacion["delta_dice_medio"] or 0))
        print("  peor caida en un caso   : %+.4f" % (comparacion["peor_caida"] or 0))
        print("  CASOS QUE PASAN A FALLO : %d  %s" %
              (comparacion["n_vuelcos"], comparacion["casos_vueltos_a_fallo"]))
        if comparacion["n_vuelcos"] > 0:
            print("  >> ALERTA DE SEGURIDAD: la cuantizacion ha convertido casos validos")
            print("     en falsos negativos totales. Esto NO lo detecta el DSC medio.")
        else:
            print("  >> Sin vuelcos: ningun caso valido se ha perdido al cuantizar.")
    print("\nGuardado: %s" % args.out)


if __name__ == "__main__":
    main()
