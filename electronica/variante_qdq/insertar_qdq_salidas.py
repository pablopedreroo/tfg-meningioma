"""Variante del INT8 explicito: anade un par QuantizeLinear/DequantizeLinear a la salida de
cada convolucion que alimenta una InstanceNorm (22), con escalas calibradas por entropia con
el mismo colector y los mismos 32 parches que ModelOpt. El resto del grafo (los 56 pares de
ModelOpt) no cambia. Se guarda en opset 17 / IR 8 para TensorRT 8.5."""
import sys, glob, json, numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
QDQ, OUT = sys.argv[1:3]
umb = {}
for f in sorted(glob.glob('umbrales_g*.json')):
    d = json.load(open(f)); umb.update(d['umbrales']['asimetrico'])
m = onnx.load(QDQ)
cons = {}
for n in m.graph.node:
    for i in n.input: cons.setdefault(i, []).append(n)
convs = [n for n in m.graph.node if n.op_type == 'Conv' and any(c.op_type == 'InstanceNormalization' for c in cons.get(n.output[0], []))]
assert len(convs) == 22 and all(n.output[0] in umb for n in convs), (len(convs), len(umb))
nuevos, escalas = [], {}
for n in convs:
    t = n.output[0]; lo, hi = umb[t]; esc = max(abs(lo), abs(hi)) / 127.0
    escalas[t] = esc
    s_name, z_name = t + '_scale_salida', t + '_zero_point_salida'
    m.graph.initializer.extend([numpy_helper.from_array(np.array(esc, dtype=np.float32), s_name),
                                numpy_helper.from_array(np.array(0, dtype=np.int8), z_name)])
    qo, dqo = t + '_QuantizeLinear_Output_salida', t + '_DequantizeLinear_Output_salida'
    qn = helper.make_node('QuantizeLinear', [t, s_name, z_name], [qo], name=t + '_QuantizeLinear_salida')
    dn = helper.make_node('DequantizeLinear', [qo, s_name, z_name], [dqo], name=t + '_DequantizeLinear_salida')
    for c in cons[t]:
        for k, i in enumerate(c.input):
            if i == t: c.input[k] = dqo
    nuevos.append((n, qn, dn))
# insertar cada par justo despues de su convolucion (orden topologico)
lista = list(m.graph.node); del m.graph.node[:]
pos = {id(n): (qn, dn) for n, qn, dn in nuevos}
for n in lista:
    m.graph.node.append(n)
    if id(n) in pos: m.graph.node.extend(pos[id(n)])
m.opset_import[0].version = 17; m.ir_version = 8
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
json.dump({'pares_QDQ_anadidos': len(nuevos), 'escalas': escalas}, open(OUT.replace('.onnx', '.qdq_info.json'), 'w'), indent=1)
import collections; print(collections.Counter(n.op_type for n in m.graph.node)); print('OK', OUT)
