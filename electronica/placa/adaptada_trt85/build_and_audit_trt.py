#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_and_audit_trt.py
=====================================================================
Se ejecuta EN LA JETSON Orin Nano (tiene TensorRT/trtexec en JetPack).
NO se ha podido probar en el entorno donde se escribio (no hay Jetson ni
TensorRT alli). Los comandos y flags estan verificados en la doc oficial de
NVIDIA, pero valida las salidas la primera vez con calma.

Que hace:
  1) Construye el motor en FP16  (linea base de velocidad).
  2) Construye el motor en INT8   (con fallback FP16) y vuelca info por capa.
  3) AUDITA la precision por capa: cuenta cuantas corren en INT8 y cuantas
     caen a FP16/FP32. Marca en especial las ConvTranspose (deconvoluciones),
     que en Orin (SM87) NO tienen kernel INT8 y se quedan en precision alta.
  4) Compara la latencia FP16 vs INT8.

Por que importa: demostrar y CUANTIFICAR ese "INT8 parcial" es la contribucion
honesta de la vertiente electronica. No se trata de decir "cuantice y fue mas
rapido", sino de medir que se acelera de verdad y que no.

Uso:
    python3 build_and_audit_trt.py --onnx modelo.onnx --workdir ./trt_out

Requisitos en la Jetson: trtexec en PATH (suele estar en
/usr/src/tensorrt/bin/trtexec). Si no, pasa --trtexec /ruta/a/trtexec
=====================================================================
"""
import argparse, json, os, re, shutil, subprocess, sys

def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-4000:])
    if p.returncode != 0:
        print(p.stderr[-2000:])
    return p.stdout + "\n" + p.stderr

def median_latency_ms(log):
    # trtexec imprime: "GPU Compute Time: ... median = X ms ..."
    m = re.search(r"GPU Compute Time:.*?median\s*=\s*([0-9.]+)\s*ms", log, re.S)
    if not m:
        m = re.search(r"median\s*=\s*([0-9.]+)\s*ms", log)
    return float(m.group(1)) if m else None

def audit_precision(layer_json_path):
    """Cuenta capas por precision de forma defensiva (el nombre del campo
    puede variar entre versiones de TensorRT)."""
    with open(layer_json_path) as f:
        data = json.load(f)
    layers = data.get("Layers", data if isinstance(data, list) else [])
    counts, convtr_high, total = {}, [], 0
    for ly in layers:
        if not isinstance(ly, dict):
            continue
        total += 1
        # buscar cualquier clave que contenga 'precision'
        prec = None
        for k, v in ly.items():
            if "precision" in k.lower():
                prec = str(v); break
        prec = prec or "DESCONOCIDA"
        counts[prec] = counts.get(prec, 0) + 1
        name = str(ly.get("Name", ""))
        ltype = str(ly.get("LayerType", ""))
        if ("deconv" in name.lower() or "convtranspose" in name.lower()
                or "deconv" in ltype.lower()):
            if prec.upper() not in ("INT8",):
                convtr_high.append((name[:60], prec))
    return total, counts, convtr_high

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--workdir", default="./trt_out")
    ap.add_argument("--trtexec", default=shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    assert os.path.exists(args.onnx), "No existe el ONNX: " + args.onnx
    assert os.path.exists(args.trtexec), "No encuentro trtexec en: " + args.trtexec

    fp16_engine = os.path.join(args.workdir, "model_fp16.engine")
    int8_engine = os.path.join(args.workdir, "model_int8.engine")
    int8_layers = os.path.join(args.workdir, "int8_layers.json")

    # 1) FP16 (linea base)
    log_fp16 = run([args.trtexec, "--onnx=" + args.onnx, "--fp16",
                    "--saveEngine=" + fp16_engine,
                    "--profilingVerbosity=detailed"])
    lat_fp16 = median_latency_ms(log_fp16)

    # 2) INT8 con fallback FP16 + volcado de info por capa
    #    (sin calibracion: primer sondeo de COBERTURA y velocidad; la INT8
    #     rigurosa con calibracion sobre datos reales es el paso siguiente)
    log_int8 = run([args.trtexec, "--onnx=" + args.onnx, "--int8", "--fp16",
                    "--saveEngine=" + int8_engine,
                    "--exportLayerInfo=" + int8_layers,
                    "--profilingVerbosity=detailed", "--dumpLayerInfo"])
    lat_int8 = median_latency_ms(log_int8)

    # 3) Auditoria de precision por capa
    print("\n" + "=" * 60)
    print("AUDITORIA DE PRECISION (motor INT8)")
    print("=" * 60)
    if os.path.exists(int8_layers):
        total, counts, convtr_high = audit_precision(int8_layers)
        print("Capas totales:", total)
        for p, c in sorted(counts.items(), key=lambda x: -x[1]):
            pct = 100.0 * c / total if total else 0
            print("  %-12s %4d  (%.1f%%)" % (p, c, pct))
        if convtr_high:
            print("\nConvTranspose/Deconv que NO corren en INT8 (esperado en SM87):")
            for name, prec in convtr_high:
                print("  - %s  -> %s" % (name, prec))
        else:
            print("\n(No detecte deconvoluciones en precision alta; revisa nombres de capa.)")
    else:
        print("No se genero el JSON de capas; revisa la salida de trtexec arriba.")

    # 4) Comparacion de latencia
    print("\n" + "=" * 60)
    print("LATENCIA (mediana GPU compute, por parche)")
    print("=" * 60)
    print("  FP16:", ("%.3f ms" % lat_fp16) if lat_fp16 else "no medida")
    print("  INT8:", ("%.3f ms" % lat_int8) if lat_int8 else "no medida")
    if lat_fp16 and lat_int8:
        print("  Speedup INT8 vs FP16: %.2fx" % (lat_fp16 / lat_int8))
    print("\nNota honesta: parte del speedup teorico de INT8 se pierde porque")
    print("las deconvoluciones se quedan en FP. Ese es precisamente el resultado")
    print("a documentar (y a mejorar en el paso B4: sustituirlas por Upsample+Conv3d).")

if __name__ == "__main__":
    main()
