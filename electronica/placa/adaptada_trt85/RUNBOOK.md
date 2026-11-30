# RUNBOOK — Experimento de cuantización en la Jetson Orin Nano

*Versión 3 (21/10/2026). Orden exacto de ejecución, qué se corre, dónde y qué debe salir. Cambios v3: Fase 0 ejecutada en Colab real; el script 05 mide también HD95/ASSD y memoria/consumo (tegrastats).*

## El experimento en una frase

Comparar, **sobre el mismo modelo, la misma placa y los mismos datos de calibración**, la cuantización INT8 **implícita** (calibrador; método del trabajo previo del grupo, obsoleto según NVIDIA) con la **explícita** (nodos Q/DQ con ModelOpt), midiendo cobertura INT8 real, exactitud del contorno, **seguridad clínica** y dónde se va el tiempo.

---

## Fase 0 — En Colab (sin la placa): cuaderno `TFG_Electronica_Colab.ipynb`

Un solo cuaderno hace lo que antes eran los scripts 01 y 02 (que quedan como referencia):

| Paso | Qué produce (en `MyDrive/TFG_nnunet/electronica/`) |
|---|---|
| 8 | `modelo_fold0_fp32.onnx` + `.config.json` |
| 9 | `jetson_pack/`: los 20 casos de validación en `.npy` + la segmentación de PyTorch de referencia |
| 10 | `calib_data.npy` (32 parches, **solo casos de entrenamiento**) |
| 12 | `equivalencia_onnx.json`: ONNX = PyTorch (se aborta si no) |
| 13 | `modelo_fold0_int8_qdq.onnx` + `.qdq_info.json` |
| 14 | `prevision_int8.json`: INT8 simulado, antes de tocar la placa |

**Verificado el 29/09/2026** ejecutándolo entero contra una réplica de nnU-Net 2.8.1 + PyTorch 2.14 + ModelOpt 0.47, y la arquitectura real del modelo (30,8 M parámetros): exporta, reproduce PyTorch (acuerdo 1,0000), y ModelOpt pone Q/DQ en 23/23 convoluciones y 5/5 transpuestas, 0/22 InstanceNorm.

**Ejecutado en Colab real el 21/10/2026** (ver `ESTADO_DEL_TFG.md`, apartado Fase 0). Todos los controles pasaron. El ONNX con Q/DQ pesa lo mismo que el FP32 (123,2 MB) porque ModelOpt guarda los pesos en FP32 con su par Q/DQ; TensorRT los convierte a INT8 al compilar. **El tamaño que se compara es el del motor `.engine`, no el del ONNX.**

**Copiar a la Jetson:** la carpeta `electronica/` entera (1,37 GB; pendrive o `scp`).

---

## Fase 1 — En la Jetson Orin Nano

Requisitos (una vez): guía `GUIA_ENCENDER_JETSON.md` completa, incluidos el **PASO 7 (swap de 8 GB, imprescindible para compilar los INT8)** y el PASO 8 (pycuda). Antes de medir: `sudo jetson_clocks` (MAXN_SUPER), igual que Pablo.

> v3: los dos motores INT8 se compilan **solo con `--int8`** (sin `--fp16`), como el trabajo previo: lo que no corre en INT8 queda en FP32. Así el control reproduce su configuración y los dos INT8 difieren solo en el método.

### 1.1 Tabla de calibración del INT8 implícito (control)
```bash
python3 jetson/03a_calibrar_implicito.py \
  --onnx  electronica/modelo_fold0_fp32.onnx \
  --calib electronica/calib_data.npy \
  --cache motores/calib_implicito.cache
```
Mismos parches que el explícito: la única diferencia entre los dos INT8 es el método.

### 1.2 Construir los cuatro motores y auditar capa a capa
```bash
python3 jetson/03_construir_y_auditar.py \
  --onnx_fp32   electronica/modelo_fold0_fp32.onnx \
  --onnx_qdq    electronica/modelo_fold0_int8_qdq.onnx \
  --calib_cache motores/calib_implicito.cache \
  --config      electronica/modelo_fold0_fp32.config.json \
  --workdir     motores
```

| Diferencia de cobertura INT8 (explícito − implícito) | Lectura |
|---|---|
| > +10 puntos | Hipótesis confirmada: el techo era del método, no del chip |
| ≈ 0 | Mirar qué capas quedan fuera: si son las InstanceNorm (ModelOpt no les pone Q/DQ), el límite es de la red, no del chip. Resultado negativo pero concluyente |
| < −10 puntos | Revisar la inserción de Q/DQ |

Control de montaje: el implícito debería dar una cobertura del orden del **44 %** que midió Pablo con el mismo JetPack 6.2.1 / TensorRT 10.3.

### 1.3 Inferencia completa + exactitud + descomposición del tiempo (cada motor)
```bash
for m in fp32 fp16 int8_implicito int8_explicito; do
  python3 jetson/05_inferir_y_cronometrar.py \
    --engine motores/modelo_$m.engine \
    --pack   electronica/jetson_pack \
    --config electronica/modelo_fold0_fp32.config.json \
    --out    resultados/$m
done
```
Cada ejecución imprime Dice, acuerdo con PyTorch, **vuelcos** (casos buenos que el motor convierte en fallo total), **HD95 y ASSD** por caso, la descomposición GPU / transferencias / orquestación y los **recursos**: tamaño del motor, RAM pico, potencia media y energía por volumen (leídas de `tegrastats`, con 5 s de reposo previo como línea base).

> Durante las mediciones no tengas nada más abierto en la Jetson (ni navegador ni escritorio pesado): contaminaría la RAM y la potencia. Si la línea `RECURSOS` sale sin potencia, avísame.

> **Requisito innegociable:** el motor FP32 debe dar acuerdo con PyTorch ≈ 1,000. Verificado en la réplica: la ventana deslizante del script reproduce a nnU-Net con acuerdo **1,0000** (relleno simétrico idéntico). Si en la placa sale claramente menor, la diferencia sería del motor, no de la cuantización.

### 1.4 Métricas de distancia
Ya no es un paso aparte: el script 05 (v3) calcula HD95 y ASSD en cada motor (son objetivo de la propuesta, no opcionales). Se calculan en el espacio preprocesado de nnU-Net, igual para los cuatro motores: sirven para comparar motores. `04_evaluar_por_caso.py` queda solo para máscaras `.nii.gz`.

---

## Tablas finales (lo que hay que rellenar)

**Tabla A — exactitud y seguridad**

| Motor | Capas INT8 | Dice medio | Dice mediana | Acuerdo con PyTorch | HD95 med. (mm) | ASSD med. (mm) | Fallos | Vuelcos |
|---|---|---|---|---|---|---|---|---|
| FP32 | 0 % | | | ≈ 1,000 | | | | — |
| FP16 | 0 % | | | | | | | |
| INT8 implícito | | | | | | | | |
| **INT8 explícito** | | | | | | | | |

**Tabla B — dónde se va el tiempo**

| Motor | Total (s) | GPU (s) | % GPU | Transf. (s) | Orquest. (s) | Motor (MB) | RAM pico (MB) | Potencia (W) | Energía (J/vol.) |
|---|---|---|---|---|---|---|---|---|---|
| FP32 | | | | | | | | | |
| FP16 | | | | | | | | | |
| INT8 implícito | | | | | | | | | |
| **INT8 explícito** | | | | | | | | | |

*Referencia del trabajo previo en esta misma placa (nnU-Net, extremo a extremo): FP32 32,8 s · FP16 19,0 s · INT8 18,8 s.*

---

## Estado de verificación de cada script

| Script | Estado |
|---|---|
| Cuaderno Colab (pasos 1-15) | **Ejecutado en Colab real el 21/10/2026**: todos los controles pasados |
| `05_inferir_y_cronometrar.py` | v3 (21/10): añadidos HD95/ASSD y tegrastats, probados con motor simulado y tegrastats simulado (también sin tegrastats). La ventana deslizante ya se había verificado con ONNX Runtime: acuerdo 1,0000 con nnU-Net |
| `03a_calibrar_implicito.py` | Nuevo. API comprobada contra el binario de TensorRT 10.3. Sin probar en la placa |
| `03_construir_y_auditar.py` | Corregido: antes compilaba el INT8 implícito sin tabla de calibración. Sin probar en la placa |
| `04_evaluar_por_caso.py` | Probado con datos sintéticos (agosto) |
| `01_prep_calibracion.py`, `02_cuantizar_explicito.py` | Sustituidos por el cuaderno de Colab (01 leía `.npz`, formato que nnU-Net ya no usa) |
