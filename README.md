# TFG — Segmentación de meningioma con nnU-Net y su cuantización INT8 en una Jetson Orin Nano

Código de los dos Trabajos Fin de Grado de Pablo Pedrero García (Universidad Politécnica de Cartagena, 2027):

- **Biomédica (oferta 15802):** *Segmentación automática del volumen tumoral de meningioma mediante nnU-Net y análisis de sus modos de fallo.*
- **Electrónica (oferta 15793):** *Cuantización INT8 de una red nnU-Net 3D para segmentación de meningioma en un sistema embebido.*

Directores: Juan de la Cruz Martínez-Cabeza de Vaca Alajarín y Juan Francisco Zapata Pérez.

## Contenido

| Carpeta | Qué contiene |
|---|---|
| `biomedica/notebooks` | Cuadernos de Google Colab: particiones y entrenamiento (PlainConvUNet), ResEnc M y evaluación de los 400 casos de test |
| `biomedica/registro` | Registro de la hipótesis del test (`PREREGISTRO_test_400.json`, SHA-256 `effa2a66…ee21`) |
| `biomedica/analisis` | Métricas de distancia, descriptores de localización y figuras de la memoria |
| `electronica/notebooks` | Cuaderno de Colab: exportación a ONNX, equivalencia, calibración, Q/DQ con ModelOpt y previsión INT8 |
| `electronica/placa` | Programas de la Jetson: `original` (escritos para TensorRT 10.3) y `adaptada_trt85` (versión ejecutada con TensorRT 8.5, con las diferencias en `cambios_scripts.diff`) |
| `electronica/variante_qdq` | Calibración de las salidas de las convoluciones e inserción de los Q/DQ del motor v2 |
| `electronica/analisis` | Generación de tablas y figuras a partir de los resultados de la placa |

## Datos

Los datos de BraTS-MEN-RT 2024 no se incluyen. Se descargan de Synapse con las condiciones de uso del reto (LaBella et al., *Sci. Data* 2026, 13, 306).

## Entorno

- Entrenamiento: nnU-Net v2, PyTorch 2.11.0 (CUDA 12.8), GPU NVIDIA L4 (Google Colab).
- Despliegue: Jetson Orin Nano 8 GB, JetPack 5.1.3 (TensorRT 8.5.2.2, CUDA 11.4).
