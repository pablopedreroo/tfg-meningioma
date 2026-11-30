"""Calibracion por entropia (mismo colector que usa ModelOpt via ONNX Runtime) de las
salidas de las 22 convoluciones que alimentan InstanceNorm, con los mismos 32 parches.
Se calibran tambien 4 tensores que ModelOpt ya cuantizo, para validar que el metodo
reproduce sus escalas."""
import sys, json, time, numpy as np, onnx, onnxruntime as ort
from onnxruntime.quantization.calibrate import HistogramCollector
FP32, QDQ, CAL, OUT, GRUPO, MODOS = sys.argv[1:7]
import gc
q = onnx.load(QDQ, load_external_data=False)
init = {i.name: i for i in q.graph.initializer}
cons = {}
for n in q.graph.node:
    for i in n.input: cons.setdefault(i, []).append(n)
convs = [n for n in q.graph.node if n.op_type == 'Conv' and any(c.op_type == 'InstanceNormalization' for c in cons.get(n.output[0], []))]
objetivo = [n.output[0] for n in convs]
# tensores ya cuantizados por ModelOpt (entrada de un QuantizeLinear de activacion)
from onnx import numpy_helper
val = {}
for n in q.graph.node:
    if n.op_type == 'QuantizeLinear' and 'LeakyRelu' in n.input[0] and n.input[1] in init:
        val[n.input[0]] = float(numpy_helper.to_array(init[n.input[1]]))
val = dict(list(val.items())[-4:])  # etapas profundas: tensores pequenos
m = onnx.load(FP32)
if GRUPO == 'val': nombres = list(val)
else:
    g, ng = map(int, GRUPO.split('/')); nombres = objetivo[g::ng]
del m.graph.output[:]
for t in nombres:
    m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions(); so.intra_op_num_threads = 2
s = ort.InferenceSession(m.SerializeToString(), so, providers=['CPUExecutionProvider'])
cal = np.load(CAL, mmap_mode='r')
res = {}
for sim in [m_ == 'sim' for m_ in MODOS.split(',')]:
    res[sim] = HistogramCollector(method='entropy', symmetric=sim, num_bins=128, num_quantized_bins=128, percentile=99.999, scenario='same')
t0 = time.time()
for k in range(cal.shape[0]):
    x = np.ascontiguousarray(cal[k:k+1].astype(np.float32))
    outs = s.run(nombres, {'input': x})
    d = {n: [o] for n, o in zip(nombres, outs)}
    del outs
    for c in res.values(): c.collect(d)
    del d; gc.collect()
    print('parche %d/%d  %.0f s' % (k + 1, cal.shape[0], time.time() - t0), flush=True)
salida = {'nombres': nombres, 'objetivo': objetivo, 'validacion_modelopt': val, 'umbrales': {}}
for sim, c in res.items():
    th = c.compute_collection_result()
    salida['umbrales']['simetrico' if sim else 'asimetrico'] = {n: [float(v) for v in th[n][:2]] for n in nombres}
json.dump(salida, open(OUT, 'w'), indent=1)
print('OK', OUT)
