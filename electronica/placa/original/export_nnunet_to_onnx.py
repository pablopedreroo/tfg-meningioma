#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_nnunet_to_onnx.py
=====================================================================
Exporta la RED de un modelo nnU-Net v2 ya entrenado a formato ONNX,
que es el primer paso para llevarlo a TensorRT y a la Jetson.

QUE HACE Y QUE NO HACE (importante, sin vender la moto):
  - SI exporta la red neuronal (los pesos + la arquitectura) a un .onnx.
  - NO exporta el preprocesado (recorte, remuestreo, normalizacion Z-score)
    ni el postprocesado (ventana deslizante, agregacion de logits, volver al
    tamano original). Eso hay que reimplementarlo aparte en la Jetson.
    Lo confirma el propio autor de nnU-Net (F. Isensee) en el PR #1826.

Por eso este script tambien vuelca un 'config.json' con TODO lo que la
Jetson necesita para reconstruir ese pipeline: tamano de parche, spacing,
esquema de normalizacion, etc.

DOS ARREGLOS CRITICOS (verificados) que este script aplica:
  1) Apaga la 'deep supervision'. Durante el entrenamiento la red de nnU-Net
     saca VARIAS salidas (una por resolucion) para aprender mejor. Si no la
     apagas, el ONNX sale con multiples salidas y el pipeline de inferencia
     se rompe. Aqui la forzamos a UNA sola salida (la de resolucion completa).
  2) eval() para congelar InstanceNorm/Dropout. Aun asi PyTorch imprime un
     warning "instance_norm ... train=True": es conocido y benigno.

USO (en Colab, con nnunetv2 instalado y el modelo en Drive):
    python export_nnunet_to_onnx.py \
        --results /content/drive/MyDrive/TFG_nnunet/nnUNet_results \
        --dataset Dataset011_MenRT \
        --config 3d_fullres \
        --trainer nnUNetTrainer_250epochs \
        --fold 0 \
        --checkpoint checkpoint_best.pth \
        --out /content/drive/MyDrive/TFG_nnunet/export

Salida:
    export/Dataset011_MenRT_3d_fullres_fold0.onnx
    export/Dataset011_MenRT_3d_fullres_fold0.config.json
=====================================================================
"""
import argparse, json, os, sys

def log(msg): print("[export] " + msg, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="Carpeta nnUNet_results")
    ap.add_argument("--dataset", required=True, help="p. ej. Dataset011_MenRT")
    ap.add_argument("--config", default="3d_fullres")
    ap.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--checkpoint", default="checkpoint_best.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    model_folder = os.path.join(
        args.results, args.dataset,
        f"{args.trainer}__{args.plans}__{args.config}")
    assert os.path.isdir(model_folder), f"No existe la carpeta del modelo: {model_folder}"
    os.makedirs(args.out, exist_ok=True)

    # 1) Cargar el modelo entrenado con la maquinaria propia de nnU-Net,
    #    asi la arquitectura se reconstruye EXACTAMENTE igual que en entrenamiento.
    log("Cargando el modelo entrenado...")
    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
        device=torch.device("cpu"), verbose=False,
        allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(
        model_folder, use_folds=(args.fold,), checkpoint_name=args.checkpoint)

    network = predictor.network
    network.eval()

    # 2) ARREGLO CRITICO: apagar deep supervision -> una sola salida.
    turned_off = False
    if hasattr(network, "decoder") and hasattr(network.decoder, "deep_supervision"):
        network.decoder.deep_supervision = False
        turned_off = True
    log(f"deep_supervision apagada: {turned_off}")

    # 3) Datos de geometria para el dummy y para el config.json
    cm = predictor.configuration_manager
    patch = list(cm.patch_size)                 # p. ej. [80, 192, 160]
    n_in = predictor.label_manager.num_segmentation_heads  # salida
    num_input_channels = len(predictor.dataset_json["channel_names"])  # T1c -> 1
    log(f"patch={patch}  canales_entrada={num_input_channels}")

    dummy = torch.randn(1, num_input_channels, *patch, dtype=torch.float32)

    onnx_path = os.path.join(
        args.out, f"{args.dataset}_{args.config}_fold{args.fold}.onnx")
    log(f"Exportando a ONNX (opset {args.opset})... puede tardar 1-2 min.")
    with torch.no_grad():
        torch.onnx.export(
            network, dummy, onnx_path,
            input_names=["input"], output_names=["output"],
            opset_version=args.opset,
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            do_constant_folding=True)
    log(f"OK -> {onnx_path}  ({os.path.getsize(onnx_path)/1e6:.1f} MB)")

    # 4) Verificacion basica del ONNX (estructura valida)
    try:
        import onnx
        m = onnx.load(onnx_path); onnx.checker.check_model(m)
        n_convtr = sum(1 for n in m.graph.node if n.op_type == "ConvTranspose")
        n_conv   = sum(1 for n in m.graph.node if n.op_type == "Conv")
        log(f"ONNX valido. Conv={n_conv}  ConvTranspose={n_convtr}")
        log("AVISO: esas ConvTranspose3d son las que en Jetson Orin (SM87) NO")
        log("       corren en INT8 -> se quedan en FP16/FP32 (verificado en foros NVIDIA).")
    except Exception as e:
        log(f"No pude validar con onnx (no critico): {e}")

    # 5) config.json con lo que la Jetson necesita para el pipeline
    cfg = {
        "dataset": args.dataset,
        "configuration": args.config,
        "fold": args.fold,
        "checkpoint": args.checkpoint,
        "num_input_channels": num_input_channels,
        "num_output_classes": int(n_in),
        "patch_size": patch,
        "spacing": list(map(float, cm.spacing)),
        "normalization": cm.normalization_schemes,
        "tile_step_size": 0.5,
        "use_gaussian": True,
        "use_mirroring_TTA": True,
        "notes": "Reconstruir en Jetson: recorte->Zscore->ventana deslizante(gaussiana)->argmax->volver a tamano original."
    }
    cfg_path = onnx_path.replace(".onnx", ".config.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    log(f"OK -> {cfg_path}")
    log("Hecho.")

if __name__ == "__main__":
    main()
