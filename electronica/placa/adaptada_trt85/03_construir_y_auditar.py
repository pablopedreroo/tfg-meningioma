#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_construir_y_auditar.py   [SE EJECUTA EN LA JETSON ORIN NANO]
=====================================================================
Construye los CUATRO motores del experimento y audita, capa por capa, en
que precision corre realmente cada uno.

LOS CUATRO MOTORES (este es el diseno experimental del TFG):
  1. FP32              -> referencia. Sirve para validar que la conversion
                          a TensorRT no ha cambiado nada por si misma.
  2. FP16              -> linea base de eficiencia.
  3. INT8 IMPLICITO    -> calibrador de entropia. Reproduce el metodo del
                          trabajo previo del grupo. Es el GRUPO DE CONTROL.
  4. INT8 EXPLICITO    -> a partir del ONNX con nodos Q/DQ (script 02).
                          Es la CONDICION EXPERIMENTAL NUEVA.

La comparacion 3 vs 4, con el mismo modelo y la misma placa, es lo que
responde a la pregunta de investigacion: si el techo de cobertura INT8 es
del metodo o del hardware.

REQUISITOS EN LA JETSON: trtexec (viene con JetPack), normalmente en
/usr/src/tensorrt/bin/trtexec

USO:
  python3 03_construir_y_auditar.py \
      --onnx_fp32 modelo_fold0.onnx \
      --onnx_qdq  modelo_fold0_int8_explicito.onnx \
      --calib_cache calib.cache \
      --workdir ./motores

NOTA HONESTA: no se ha podido probar en una Jetson real desde el entorno
donde se escribio. Los flags estan tomados de la documentacion oficial de
TensorRT. Revisa la salida de la primera ejecucion con calma.
=====================================================================
"""
import argparse, json, os, re, shutil, subprocess, sys


def log(m): print("[trt] " + m, flush=True)


def run(cmd, logfile=None):
    log("$ " + " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    salida = (p.stdout or "") + "\n" + (p.stderr or "")
    if logfile:
        open(logfile, "w").write(salida)
    if p.returncode != 0:
        log("  (codigo de salida %d - revisa %s)" % (p.returncode, logfile or "la salida"))
    return salida, p.returncode


def latencia_mediana(txt):
    m = re.search(r"GPU Compute Time:.*?median\s*=\s*([0-9.]+)\s*ms", txt, re.S)
    if not m:
        m = re.search(r"median\s*=\s*([0-9.]+)\s*ms", txt)
    return float(m.group(1)) if m else None


def throughput(txt):
    m = re.search(r"Throughput:\s*([0-9.]+)\s*qps", txt)
    return float(m.group(1)) if m else None


def auditar(json_capas):
    """Cuenta capas por precision. Defensivo: el nombre del campo cambia
    entre versiones de TensorRT."""
    if not os.path.exists(json_capas):
        return None
    try:
        data = json.load(open(json_capas))
    except Exception:
        return None
    capas = data.get("Layers", data if isinstance(data, list) else [])
    total, cuenta, sospechosas = 0, {}, []
    for ly in capas:
        if not isinstance(ly, dict):
            # algunas versiones guardan las capas como cadenas
            total += 1
            cuenta["DESCONOCIDA"] = cuenta.get("DESCONOCIDA", 0) + 1
            continue
        total += 1
        prec = None
        for k, v in ly.items():
            if "precision" in k.lower():
                prec = str(v); break
        if prec is None:
            # [TRT 8.5] el JSON de capas no trae campo de precision: se toma el tipo de dato de la
            # primera entrada (en el que calcula el kernel), p. ej. "Row major linear Int8 format"
            ios = ly.get("Inputs") or ly.get("Outputs") or []
            fmt = str(ios[0].get("Format/Datatype", "")) if ios and isinstance(ios[0], dict) else ""
            for clave, p_ in (("int8", "INT8"), ("fp16", "FP16"), ("half", "FP16"),
                              ("fp32", "FP32"), ("float", "FP32")):
                if clave in fmt.lower():
                    prec = p_; break
        prec = (prec or "DESCONOCIDA").upper().replace("KINT8", "INT8") \
                                              .replace("KHALF", "FP16") \
                                              .replace("KFLOAT", "FP32")
        cuenta[prec] = cuenta.get(prec, 0) + 1
        nombre = str(ly.get("Name", ""))[:70]
        tipo = str(ly.get("LayerType", ""))
        if "INT8" not in prec and any(s in (nombre + tipo).lower()
                                      for s in ("norm", "instance", "deconv", "convtranspose")):
            sospechosas.append((nombre, prec))
    pct_int8 = 100.0 * cuenta.get("INT8", 0) / total if total else 0.0
    return dict(total=total, cuenta=cuenta, pct_int8=round(pct_int8, 1),
                no_int8_relevantes=sospechosas[:25])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx_fp32", required=True)
    ap.add_argument("--onnx_qdq", default=None,
                    help="ONNX con Q/DQ del script 02 (motor INT8 explicito)")
    ap.add_argument("--calib_cache", default=None,
                    help="Tabla de calibracion del INT8 implicito (generada con 03a_calibrar_implicito.py)")
    ap.add_argument("--config", default=None, help="*.config.json del export (para la forma de entrada)")
    ap.add_argument("--forma", type=int, nargs=5, default=[1, 1, 80, 192, 160],
                    help="Forma de entrada N C Z Y X (si no hay --config)")
    ap.add_argument("--workdir", default="./motores")
    ap.add_argument("--trtexec", default=shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec")
    ap.add_argument("--iteraciones", type=int, default=50)
    ap.add_argument("--solo_auditar", action="store_true",
                    help="[anadido en la Jetson] no compilar: reutilizar motores, log_*.txt y capas_*.json ya generados")
    args = ap.parse_args()

    assert os.path.exists(args.onnx_fp32), "No existe " + args.onnx_fp32
    assert os.path.exists(args.trtexec), "No encuentro trtexec en " + args.trtexec
    os.makedirs(args.workdir, exist_ok=True)
    W = args.workdir

    forma = list(args.forma)
    if args.config and os.path.exists(args.config):
        cfg = json.load(open(args.config))
        forma = [1, int(cfg.get("num_input_channels", 1))] + [int(v) for v in cfg["patch_size"]]
    shp = "input:" + "x".join(str(v) for v in forma)
    log("forma de entrada: " + shp)
    base = ["--profilingVerbosity=detailed", "--dumpLayerInfo", "--shapes=" + shp,
            "--iterations=%d" % args.iteraciones,
            # [TRT 8.5 / Jetson 8 GB] sin cuDNN/cuBLAS/cuBLASLt, igual que el defecto de TRT 10 y que 03a:
            # con CUDA 11.4 cargan todos sus kernels y la compilacion se queda sin memoria. Igual en los 4 motores.
            "--tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT"]

    configs = [
        ("fp32", args.onnx_fp32, []),
        ("fp16", args.onnx_fp32, ["--fp16"]),
    ]
    if args.calib_cache and os.path.exists(args.calib_cache):
        # INT8 implicito con la tabla de calibracion REAL (sin ella trtexec usa escalas de relleno)
        # Solo --int8 (sin --fp16), igual que el trabajo previo del grupo: lo que no va en INT8 queda en FP32.
        # Asi el control reproduce su configuracion (44 % INT8 / 56 % FP32) y los dos INT8 se compilan igual.
        configs.append(("int8_implicito", args.onnx_fp32, ["--int8", "--calib=" + args.calib_cache]))
    else:
        log("AVISO: sin --calib_cache -> NO se construye el INT8 implicito. Ejecuta antes 03a_calibrar_implicito.py")
    if args.onnx_qdq and os.path.exists(args.onnx_qdq):
        # Con Q/DQ NO se pasa tabla de calibracion externa (TensorRT lo prohibe)
        # Mismas opciones que el implicito; coherente con high_precision_dtype='fp32' de ModelOpt en Colab
        configs.append(("int8_explicito", args.onnx_qdq, ["--int8"]))
    else:
        log("AVISO: sin ONNX con Q/DQ -> no se construye el motor INT8 explicito.")

    resultados = {}
    for nombre, onnx, extra in configs:
        motor = os.path.join(W, "modelo_%s.engine" % nombre)
        capas = os.path.join(W, "capas_%s.json" % nombre)
        cmd = [args.trtexec, "--onnx=" + onnx, "--saveEngine=" + motor,
               "--exportLayerInfo=" + capas] + base + extra
        flog = os.path.join(W, "log_%s.txt" % nombre)
        if args.solo_auditar and os.path.exists(flog) and os.path.exists(capas):
            # [anadido en la Jetson] se reutiliza el log de trtexec de la compilacion ya hecha
            txt = open(flog).read()
            rc = 0 if ("PASSED" in txt and os.path.exists(motor)) else 1
            log("solo auditoria: reutilizo %s" % flog)
        else:
            txt, rc = run(cmd, flog)
        r = dict(ok=(rc == 0), motor=motor,
                 tam_MB=round(os.path.getsize(motor) / 1e6, 2) if os.path.exists(motor) else None,
                 latencia_ms=latencia_mediana(txt), qps=throughput(txt),
                 auditoria=auditar(capas))
        resultados[nombre] = r
        log("  -> %s | tam=%s MB | lat=%s ms | INT8=%s%%" % (
            nombre, r["tam_MB"], r["latencia_ms"],
            r["auditoria"]["pct_int8"] if r["auditoria"] else "?"))

    # ---------- informe ----------
    print("\n" + "=" * 72)
    print("RESUMEN DEL EXPERIMENTO  (Jetson Orin Nano, SM87)")
    print("=" * 72)
    print("%-16s %10s %12s %12s %10s" % ("motor", "tam (MB)", "latencia(ms)", "speedup", "capas INT8"))
    print("-" * 72)
    ref = resultados.get("fp32", {}).get("latencia_ms")
    for k, r in resultados.items():
        sp = ("%.2fx" % (ref / r["latencia_ms"])) if (ref and r["latencia_ms"]) else "-"
        pi = ("%.1f%%" % r["auditoria"]["pct_int8"]) if r["auditoria"] else "?"
        print("%-16s %10s %12s %12s %10s" % (k, r["tam_MB"], r["latencia_ms"], sp, pi))

    a_imp = resultados.get("int8_implicito", {}).get("auditoria")
    a_exp = resultados.get("int8_explicito", {}).get("auditoria")
    if a_imp and a_exp:
        print("\n" + "=" * 72)
        print("RESULTADO CLAVE — cobertura INT8 real por metodo")
        print("=" * 72)
        print("  INT8 implicito (calibrador, metodo obsoleto): %.1f %% de capas en INT8" % a_imp["pct_int8"])
        print("  INT8 explicito (nodos Q/DQ, metodo actual)  : %.1f %% de capas en INT8" % a_exp["pct_int8"])
        d = a_exp["pct_int8"] - a_imp["pct_int8"]
        print("  Diferencia: %+.1f puntos porcentuales" % d)
        if d > 10:
            print("\n  LECTURA: la hipotesis se CONFIRMA. El techo de cobertura INT8 era")
            print("  del metodo, no del hardware. El metodo explicito lo desbloquea.")
        elif d < -10:
            print("\n  LECTURA: inesperado, el explicito cubre MENOS. Revisa la insercion de Q/DQ.")
        else:
            print("\n  LECTURA: sin diferencia relevante. Mira abajo QUE capas quedan fuera de INT8:")
            print("  si son las InstanceNorm (ModelOpt no les pone Q/DQ), el limite es de la RED,")
            print("  no del metodo ni del chip. Resultado negativo, pero valido y concluyente.")
        if a_exp["no_int8_relevantes"]:
            print("\n  Capas que siguen SIN correr en INT8 (normalizacion/deconvolucion):")
            for n, p in a_exp["no_int8_relevantes"][:10]:
                print("    - %-70s %s" % (n, p))

    json.dump(resultados, open(os.path.join(W, "resultados_motores.json"), "w"), indent=2)
    print("\nGuardado: %s" % os.path.join(W, "resultados_motores.json"))
    print("Siguiente paso: 05_inferir_y_cronometrar.py sobre cada motor (ver RUNBOOK 1.3).")


if __name__ == "__main__":
    main()
