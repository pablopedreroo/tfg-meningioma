# Carril B — Despliegue en Jetson Orin Nano (runbook)

*Guía paso a paso para llevar el modelo entrenado a la Jetson y medirlo. Comandos verificados en la doc de NVIDIA/nnU-Net. **No probados end-to-end en este entorno** (no hay Jetson aquí): valida cada salida con calma la primera vez.*

## Idea en una frase
El motor (la red) sí se lleva a la Jetson; el chasis (recorte, normalización, ventana deslizante) hay que reconstruirlo. Y el INT8 en 3D será **parcial** — eso no es un fallo, es tu resultado a medir.

---

## Secuencia

### B1 — Exportar la red a ONNX *(en Colab, donde está nnU-Net y el modelo)*
```bash
python export_nnunet_to_onnx.py \
  --results /content/drive/MyDrive/TFG_nnunet/nnUNet_results \
  --dataset Dataset011_MenRT --config 3d_fullres \
  --trainer nnUNetTrainer_250epochs --fold 0 \
  --checkpoint checkpoint_best.pth \
  --out /content/drive/MyDrive/TFG_nnunet/export
```
Produce `..._fold0.onnx` + `..._fold0.config.json` (geometría para reconstruir el pipeline). El script apaga la *deep supervision* (si no, salida múltiple y ONNX roto).

### B2 + B3 — Construir motores TensorRT y auditar precisión *(en la Jetson)*
Copia el `.onnx` a la Jetson y:
```bash
python3 build_and_audit_trt.py --onnx modelo_fold0.onnx --workdir ./trt_out
```
Esto construye el motor **FP16** (línea base) y el **INT8**, y te dice **cuántas capas corren de verdad en INT8 y cuáles caen a FP** — marcando las deconvoluciones. Es el sondeo que demuestra el "INT8 parcial".

> Nota: este primer INT8 es **sin calibración** (mide cobertura y velocidad). La INT8 rigurosa —con calibración sobre volúmenes reales— es el paso siguiente (calibrador Python de TensorRT alimentado con parches preprocesados). Lo montamos cuando tengas la Jetson delante y el sondeo confirme lo esperado.

### B4 — Ingeniería: quitar el cuello de botella *(opcional, sube nota)*
Sustituir `ConvTranspose3d` por `Upsample(trilineal/nearest) + Conv3d` (workaround recomendado por NVIDIA), reentrenar en Colab, re-exportar y volver a auditar. Mides: ¿sube la cobertura INT8? ¿a qué coste de Dice? Ese *trade-off* es un capítulo entero.

### B5 — Benchmark final *(en la Jetson)*
Con el motor elegido: latencia por volumen completo (no solo por parche), pico de memoria (`tegrastats`), throughput, y **Dice tras cuantizar vs 0,760 (FP32)**. Esa tabla FP32→FP16→INT8 (precisión, latencia, memoria) **es** el resultado de la vertiente electrónica.

---

## Qué mide cada cosa (para el tribunal)
| Métrica | Qué responde |
|---|---|
| Cobertura INT8 (% capas) | ¿Cuánto del modelo acelera de verdad el hardware? |
| Latencia FP16 vs INT8 | ¿Cuánto más rápido, en la práctica? |
| Pico de memoria | ¿Cabe en los 8 GB de la Orin Nano? |
| Dice INT8 vs 0,760 | ¿Cuánta precisión clínica sacrifico al comprimir? |

## Orden de dependencias
`modelo entrenado (Colab)` → `B1 ONNX` → `B2/B3 TensorRT + auditoría` → `(B4 rediseño)` → `B5 benchmark`.
No necesitas los 500 casos para empezar: con el modelo de 0,760 ya puedes recorrer B1→B5.
