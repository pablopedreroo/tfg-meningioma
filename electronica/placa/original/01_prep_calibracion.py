#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_prep_calibracion.py   [se ejecuta en COLAB / PC, no en la Jetson]
=====================================================================
Prepara el CONJUNTO DE CALIBRACION que necesita la cuantizacion INT8.

QUE ES CALIBRAR (analogia): cuantizar es como pasar de una regla con
milimetros (FP32) a una regla con solo 256 marcas (INT8). Para que las
marcas caigan donde importa, hay que mirar antes que rango de valores
maneja de verdad la red. Eso es calibrar: se le pasan unos cuantos
volumenes reales y se observa por donde se mueven los numeros.

IMPORTANTE (rigor): los casos de calibracion deben salir del conjunto de
ENTRENAMIENTO, nunca de los 20 de validacion. Si calibras con los mismos
casos con los que luego mides, el resultado esta contaminado.

Usa los datos YA PREPROCESADOS por nnU-Net, de modo que los parches que
ve el calibrador son identicos a los que vera el motor en inferencia.

USO:
  python 01_prep_calibracion.py \
      --preprocessed /content/nnUNet_preprocessed/Dataset011_MenRT/nnUNetPlans_3d_fullres \
      --splits /content/nnUNet_preprocessed/Dataset011_MenRT/splits_final.json \
      --fold 0 --n_casos 20 --parches_por_caso 4 \
      --out /content/drive/MyDrive/TFG_nnunet/calib

SALIDA: calib/calib_data.npy  (N, 1, 80, 192, 160) float32
        calib/calib_info.json (trazabilidad: que casos se usaron)
=====================================================================
"""
import argparse, glob, json, os, sys
import numpy as np


def log(m): print("[calib] " + m, flush=True)


def cargar_caso(npz_path):
    """Lee un caso preprocesado de nnU-Net (.npz con 'data' y 'seg')."""
    z = np.load(npz_path)
    claves = list(z.keys())
    if "data" not in claves:
        raise KeyError("El .npz no tiene la clave 'data'. Claves: %s" % claves)
    data = z["data"].astype(np.float32)          # (C, Z, Y, X)
    seg = z["seg"] if "seg" in claves else None
    return data, seg


def parches_de(data, seg, patch, n, rng, prob_fg=0.6):
    """Extrae n parches. Con probabilidad prob_fg centra el parche en tumor,
    para que la calibracion vea tambien la clase de interes y no solo fondo."""
    C, Z, Y, X = data.shape
    pz, py, px = patch
    # pad si el volumen es menor que el parche
    pad = [(0, 0), (0, max(0, pz - Z)), (0, max(0, py - Y)), (0, max(0, px - X))]
    if any(p[1] for p in pad):
        data = np.pad(data, pad, mode="constant")
        if seg is not None:
            seg = np.pad(seg, pad, mode="constant")
        C, Z, Y, X = data.shape

    fg = None
    if seg is not None:
        s = seg[0] if seg.ndim == 4 else seg
        idx = np.argwhere(s > 0)
        if len(idx):
            fg = idx

    salida = []
    for _ in range(n):
        if fg is not None and rng.random() < prob_fg:
            c = fg[rng.integers(0, len(fg))]
            z0 = int(np.clip(c[0] - pz // 2, 0, Z - pz))
            y0 = int(np.clip(c[1] - py // 2, 0, Y - py))
            x0 = int(np.clip(c[2] - px // 2, 0, X - px))
        else:
            z0 = int(rng.integers(0, Z - pz + 1))
            y0 = int(rng.integers(0, Y - py + 1))
            x0 = int(rng.integers(0, X - px + 1))
        salida.append(data[:, z0:z0 + pz, y0:y0 + py, x0:x0 + px])
    return salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preprocessed", required=True,
                    help="Carpeta con los .npz preprocesados (nnUNetPlans_3d_fullres)")
    ap.add_argument("--splits", default=None,
                    help="splits_final.json para excluir los casos de validacion")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_casos", type=int, default=20)
    ap.add_argument("--parches_por_caso", type=int, default=4)
    ap.add_argument("--patch", type=int, nargs=3, default=[80, 192, 160])
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.semilla)

    ficheros = sorted(glob.glob(os.path.join(args.preprocessed, "*.npz")))
    assert ficheros, "No hay .npz en " + args.preprocessed
    log("Casos preprocesados disponibles: %d" % len(ficheros))

    # --- excluir los casos de validacion (rigor metodologico) ---
    val = set()
    if args.splits and os.path.exists(args.splits):
        sp = json.load(open(args.splits))
        val = set(sp[args.fold]["val"])
        log("Excluyo %d casos de validacion del fold %d" % (len(val), args.fold))
    else:
        log("AVISO: no se paso splits_final.json -> no puedo excluir validacion.")

    candidatos = [f for f in ficheros
                  if os.path.basename(f).replace(".npz", "") not in val]
    log("Candidatos de entrenamiento: %d" % len(candidatos))
    assert len(candidatos) >= args.n_casos, \
        "Solo %d candidatos, pedidos %d" % (len(candidatos), args.n_casos)

    sel_idx = rng.choice(len(candidatos), size=args.n_casos, replace=False)
    seleccion = [candidatos[i] for i in sorted(sel_idx)]

    todos = []
    usados = []
    for f in seleccion:
        nombre = os.path.basename(f).replace(".npz", "")
        try:
            data, seg = cargar_caso(f)
            ps = parches_de(data, seg, tuple(args.patch), args.parches_por_caso, rng)
            todos.extend(ps)
            usados.append(nombre)
            log("  %s -> %d parches" % (nombre, len(ps)))
        except Exception as e:
            log("  AVISO: salto %s (%s)" % (nombre, e))

    arr = np.stack(todos).astype(np.float32)     # (N, C, Z, Y, X)
    ruta = os.path.join(args.out, "calib_data.npy")
    np.save(ruta, arr)

    info = dict(n_parches=int(arr.shape[0]), forma=list(arr.shape),
                casos_usados=usados, fold=args.fold, semilla=args.semilla,
                excluidos_validacion=sorted(val),
                nota="Parches de calibracion extraidos SOLO de casos de entrenamiento.")
    json.dump(info, open(os.path.join(args.out, "calib_info.json"), "w"), indent=2)

    log("OK -> %s  forma=%s  (%.1f MB)" %
        (ruta, arr.shape, arr.nbytes / 1e6))
    log("OK -> calib_info.json (trazabilidad)")


if __name__ == "__main__":
    main()
