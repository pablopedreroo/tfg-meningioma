#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_cuantizar_explicito.py   [se ejecuta en COLAB / PC, no en la Jetson]
=====================================================================
LA PIEZA CENTRAL DEL TFG DE ELECTRONICA.

Inserta explicitamente nodos QuantizeLinear / DequantizeLinear (Q/DQ) en
el grafo ONNX usando NVIDIA TensorRT Model Optimizer (ModelOpt).

POR QUE ESTO Y NO EL CALIBRADOR CLASICO (analogia):
  - Cuantizacion IMPLICITA (calibrador de entropia, lo que hizo el trabajo
    previo del grupo): le das a TensorRT unos datos y EL decide, de forma
    oportunista, que capas cuantiza. Es como dejar que el taller decida
    que piezas cambia. NVIDIA la declaro OBSOLETA en TensorRT 10.1.
  - Cuantizacion EXPLICITA (esto): tu marcas en el plano exactamente donde
    va cada conversion, y TensorRT obedece. Es el metodo recomendado hoy y
    el que usa el estado del arte (MedPTQ, Qu et al. 2025).

HIPOTESIS QUE PRUEBA ESTE SCRIPT: el bajo porcentaje de capas en INT8
genuino reportado sobre nnU-Net en Jetson es una limitacion del METODO
implicito, no del hardware SM87. Con Q/DQ explicitos deberia subir.

REQUISITOS:
    pip install nvidia-modelopt[onnx] onnxruntime
  (La insercion de Q/DQ se hace sobre el ONNX, en PC/Colab. Solo la
   compilacion del motor se hace despues en la Jetson.)

USO:
  python 02_cuantizar_explicito.py \
      --onnx modelo_fold0.onnx \
      --calib calib/calib_data.npy \
      --out modelo_fold0_int8_explicito.onnx \
      --metodo entropy

SALIDA: un .onnx con nodos Q/DQ, listo para compilar en la placa.
=====================================================================
"""
import argparse, json, os, sys
import numpy as np


def log(m): print("[qdq] " + m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="ONNX FP32 exportado de nnU-Net")
    ap.add_argument("--calib", required=True, help="calib_data.npy")
    ap.add_argument("--out", required=True, help="ONNX de salida con Q/DQ")
    ap.add_argument("--metodo", default="entropy", choices=["entropy", "max"],
                    help="Algoritmo de calibracion (entropy suele ir mejor en vision)")
    ap.add_argument("--nombre_entrada", default="input",
                    help="Nombre del tensor de entrada del ONNX")
    ap.add_argument("--por_nodo", action="store_true",
                    help="Calibracion por nodo (mas precisa; requiere TensorRT 10+)")
    args = ap.parse_args()

    assert os.path.exists(args.onnx), "No existe el ONNX: " + args.onnx
    assert os.path.exists(args.calib), "No existe el .npy de calibracion: " + args.calib

    # --- comprobacion de opset (INT8 exige opset >= 13) ---
    try:
        import onnx
        m = onnx.load(args.onnx)
        opset = max(i.version for i in m.opset_import if i.domain in ("", "ai.onnx"))
        log("opset del modelo: %d" % opset)
        if opset < 13:
            log("AVISO: opset < 13. ModelOpt intentara actualizarlo automaticamente.")
        n_conv = sum(1 for n in m.graph.node if n.op_type == "Conv")
        n_inorm = sum(1 for n in m.graph.node if "Normalization" in n.op_type
                      or n.op_type in ("InstanceNormalization",))
        log("nodos Conv=%d  Normalization=%d" % (n_conv, n_inorm))
    except Exception as e:
        log("No pude inspeccionar el ONNX (no critico): %s" % e)

    datos = np.load(args.calib).astype(np.float32)
    log("Calibracion: %d muestras de forma %s" % (datos.shape[0], datos.shape[1:]))

    try:
        import modelopt.onnx.quantization as moq
    except ImportError:
        log("ERROR: falta ModelOpt. Instala con:  pip install nvidia-modelopt[onnx]")
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    # ModelOpt admite la calibracion como dict {nombre_entrada: array}
    calib = {args.nombre_entrada: datos}

    kwargs = dict(
        onnx_path=args.onnx,
        calibration_data=calib,
        output_path=args.out,
        quantize_mode="int8",
        calibration_method=args.metodo,
    )
    if args.por_nodo:
        kwargs["calibrate_per_node"] = True

    log("Insertando nodos Q/DQ (metodo=%s)... puede tardar varios minutos." % args.metodo)
    try:
        moq.quantize(**kwargs)
    except TypeError as e:
        # Compatibilidad: si la version instalada no acepta algun argumento,
        # se reintenta con el minimo imprescindible y se avisa.
        log("Aviso de compatibilidad de API (%s). Reintento con argumentos minimos." % e)
        moq.quantize(onnx_path=args.onnx, calibration_data=calib,
                     output_path=args.out, quantize_mode="int8")

    assert os.path.exists(args.out), "ModelOpt no genero el fichero de salida."

    # --- verificacion: cuantos Q/DQ se han insertado realmente ---
    resumen = {}
    try:
        import onnx
        q = onnx.load(args.out)
        nq = sum(1 for n in q.graph.node if n.op_type == "QuantizeLinear")
        nd = sum(1 for n in q.graph.node if n.op_type == "DequantizeLinear")
        nc = sum(1 for n in q.graph.node if n.op_type == "Conv")
        resumen = dict(QuantizeLinear=nq, DequantizeLinear=nd, Conv=nc,
                       ratio_qdq_por_conv=round(nq / nc, 2) if nc else None)
        log("Nodos insertados -> QuantizeLinear=%d  DequantizeLinear=%d  (Conv=%d)"
            % (nq, nd, nc))
        assert nq > 0, "No se inserto ningun nodo de cuantizacion; algo fallo."
    except AssertionError:
        raise
    except Exception as e:
        log("No pude verificar el ONNX de salida (no critico): %s" % e)

    info = dict(entrada=args.onnx, salida=args.out, metodo=args.metodo,
                por_nodo=bool(args.por_nodo),
                n_muestras_calibracion=int(datos.shape[0]),
                nodos=resumen)
    json.dump(info, open(args.out.replace(".onnx", ".qdq_info.json"), "w"), indent=2)

    log("OK -> %s  (%.1f MB)" % (args.out, os.path.getsize(args.out) / 1e6))
    log("Siguiente paso: copiar este .onnx a la Jetson y compilarlo con 03_construir_motores.sh")


if __name__ == "__main__":
    main()
