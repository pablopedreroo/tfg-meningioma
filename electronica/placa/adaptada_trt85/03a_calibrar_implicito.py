#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03a_calibrar_implicito.py   [SE EJECUTA EN LA JETSON ORIN NANO]
=====================================================================
Genera la tabla de calibracion (calib.cache) del INT8 IMPLICITO: el metodo
del trabajo previo del grupo, que es el GRUPO DE CONTROL del experimento.

POR QUE HACE FALTA: trtexec no sabe calibrar a partir de datos. Si se le pide
--int8 sin tabla de calibracion, usa escalas de relleno y el motor no sirve.
Este script calibra con el calibrador de entropia de TensorRT
(IInt8EntropyCalibrator2) y guarda la tabla; luego 03_construir_y_auditar.py
la reutiliza con trtexec --calib.

RIGOR: se usan EXACTAMENTE los mismos parches de calibracion que la
cuantizacion explicita (calib_data.npy, generado en Colab solo con casos de
entrenamiento). Asi la unica diferencia entre los dos INT8 es el metodo.

REQUISITOS: TensorRT (JetPack 6.2.1) y pycuda:  pip3 install pycuda

USO:
  python3 03a_calibrar_implicito.py \
      --onnx  electronica/modelo_fold0_fp32.onnx \
      --calib electronica/calib_data.npy \
      --cache motores/calib_implicito.cache
=====================================================================
"""
import argparse, os, sys, time
import numpy as np


def log(m): print("[calib] " + m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="ONNX FP32 (sin Q/DQ)")
    ap.add_argument("--calib", required=True, help="calib_data.npy de Colab")
    ap.add_argument("--cache", required=True, help="Fichero de salida con la tabla de calibracion")
    ap.add_argument("--entrada", default="input", help="Nombre del tensor de entrada")
    ap.add_argument("--workspace_gb", type=float, default=2.0)
    args = ap.parse_args()

    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401

    # [Jetson 8 GB] mmap: no cargar los 315 MB en RAM (la GPU comparte esa RAM). Mismos datos, mismo orden.
    datos = np.load(args.calib, mmap_mode="r")
    if datos.dtype != np.float32:
        datos = np.ascontiguousarray(datos.astype(np.float32))
    log("TensorRT %s | calibracion: %s" % (trt.__version__, datos.shape))
    forma = (1,) + tuple(datos.shape[1:])

    class Calibrador(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            trt.IInt8EntropyCalibrator2.__init__(self)
            self.i = 0
            self.d_in = cuda.mem_alloc(int(np.prod(forma)) * 4)

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.i >= len(datos):
                return None
            cuda.memcpy_htod(self.d_in, np.ascontiguousarray(datos[self.i:self.i + 1]))
            self.i += 1
            if self.i % 8 == 0 or self.i == len(datos):
                log("  parche %d/%d" % (self.i, len(datos)))
            return [int(self.d_in)]

        def read_calibration_cache(self):
            if os.path.exists(args.cache):
                log("reutilizo tabla existente: " + args.cache)
                return open(args.cache, "rb").read()
            return None

        def write_calibration_cache(self, cache):
            open(args.cache, "wb").write(cache)
            log("tabla guardada: %s (%d bytes)" % (args.cache, len(cache)))

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # [TRT 8.5] el parser ONNX exige red con batch explicito; en TRT 10 es el unico modo y basta con 0
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(args.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                log("error ONNX: %s" % parser.get_error(i))
            sys.exit(1)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * (1 << 30)))
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)     # mismas opciones que el motor explicito
    perfil = builder.create_optimization_profile()
    perfil.set_shape(args.entrada, forma, forma, forma)
    config.add_optimization_profile(perfil)
    config.set_calibration_profile(perfil)
    # [TRT 8.5 / Jetson 8 GB] sin tacticas cuDNN/cuBLAS/cuBLASLt (como el defecto de TRT 10): con CUDA 11.4
    # cargan todos sus kernels en memoria y la GPU se queda sin memoria. Igual en los 4 motores de 03.
    fuentes = config.get_tactic_sources()
    for t in (trt.TacticSource.CUBLAS, trt.TacticSource.CUBLAS_LT, trt.TacticSource.CUDNN):
        fuentes &= ~(1 << int(t))
    config.set_tactic_sources(fuentes)
    config.int8_calibrator = Calibrador()

    os.makedirs(os.path.dirname(os.path.abspath(args.cache)) or ".", exist_ok=True)
    log("calibrando y construyendo (puede tardar 10-30 min en la Orin Nano)...")
    t0 = time.time()
    motor = builder.build_serialized_network(network, config)
    if motor is None or not os.path.exists(args.cache):
        log("ERROR: la calibracion no se completo."); sys.exit(1)
    log("OK en %.0f s. Siguiente: 03_construir_y_auditar.py --calib_cache %s" % (time.time() - t0, args.cache))


if __name__ == "__main__":
    main()
