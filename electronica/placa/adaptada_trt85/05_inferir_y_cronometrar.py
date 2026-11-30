#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_inferir_y_cronometrar.py   [SE EJECUTA EN LA JETSON ORIN NANO]
=====================================================================
Ejecuta la inferencia completa por ventana deslizante con un motor
TensorRT, guarda las mascaras y —esto es lo importante— DESCOMPONE el
tiempo en sus tres partes.

POR QUE ESTA DESCOMPOSICION ES EL NUCLEO DEL TFG DE ELECTRONICA
---------------------------------------------------------------
El trabajo previo del grupo midio, sobre esta misma placa y este mismo
modelo, 19,0 s por volumen en FP16 y 18,8 s en INT8, y concluyo que "el
INT8 apenas mejora la latencia porque la inferencia esta limitada por la
orquestacion (accesos a memoria y transferencias GPU-CPU), no por el
calculo entero", con una utilizacion de GPU de solo el 20-51 %.

Esa conclusion mezcla dos cosas distintas:
  (a) el tiempo que la GPU pasa CALCULANDO   -> aqui SI actua el INT8
  (b) el tiempo que el sistema pasa MOVIENDO datos y orquestando parches
      desde Python -> aqui el INT8 no puede hacer nada

Analogia: si un cocinero tarda 19 minutos en servir un plato, y de esos
19 minutos solo 3 son de cocinar y 16 son de ir a buscar los ingredientes
al almacen, comprar un fogon el doble de rapido apenas cambiara nada. No
es que el fogon no sirva: es que el cuello de botella esta en el almacen.

Este script cronometra por separado el fogon y el almacen. Con eso se
puede afirmar, con numeros, si "el INT8 no sirve en la Orin" es una
propiedad del hardware o un artefacto del pipeline de inferencia. El
trabajo previo dejo explicitamente esa separacion como trabajo futuro.

SALIDA:
  - mascaras (_mask.npz) de cada caso
  - tiempos.json con: descomposicion del tiempo, Dice, HD95 y ASSD por caso
    (frente al contorno del medico), vuelcos, y RECURSOS (memoria RAM,
    potencia y energia por volumen leidas de tegrastats, tamano del motor)

v3 (21/10/2026): anade HD95/ASSD por caso y medida de memoria/consumo con
tegrastats, para cubrir los objetivos de la propuesta. HD95/ASSD se calculan
en el espacio preprocesado de nnU-Net (espaciado del config), igual para los
cuatro motores: sirven para COMPARAR motores, no para comparar con el reto.

USO:
  python3 05_inferir_y_cronometrar.py \
      --engine motores/modelo_int8_explicito.engine \
      --pack   electronica/jetson_pack \
      --config electronica/modelo_fold0_fp32.config.json \
      --out    resultados/int8_explicito
=====================================================================
"""
import argparse, json, os, time, sys
import numpy as np


def log(m): print("[infer] " + m, flush=True)


# --------------------------------------------------------------------
# Monitor de recursos: tegrastats en segundo plano
# --------------------------------------------------------------------
class MonitorTegra:
    """Lee tegrastats cada 100 ms: RAM usada (MB), potencia de entrada de la
    placa VDD_IN (mW) y uso de GPU (GR3D_FREQ, %). En la Jetson la CPU y la
    GPU comparten la misma RAM, asi que 'RAM usada' incluye la de la GPU."""

    def __init__(self, intervalo_ms=100):
        import shutil, subprocess, threading
        self.muestras = []          # (t, ram_mb, vdd_in_mw, gpu_pct)
        self.proc = None
        self.ok = shutil.which("tegrastats") is not None
        if not self.ok:
            log("AVISO: no encuentro tegrastats -> sin medidas de memoria ni consumo")
            return
        self.proc = subprocess.Popen(["tegrastats", "--interval", str(intervalo_ms)],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        threading.Thread(target=self._leer, daemon=True).start()

    def _leer(self):
        import re
        for linea in self.proc.stdout:
            ram = re.search(r"RAM (\d+)/(\d+)MB", linea)
            pin = re.search(r"VDD_IN (\d+)mW", linea)
            gpu = re.search(r"GR3D_FREQ (\d+)%", linea)
            self.muestras.append((time.perf_counter(),
                                  int(ram.group(1)) if ram else None,
                                  int(pin.group(1)) if pin else None,
                                  int(gpu.group(1)) if gpu else None))

    def ventanas(self, lista):
        """Estadisticas de las muestras dentro de una lista de intervalos (t0, t1)."""
        m = [s for s in self.muestras if any(a <= s[0] <= b for a, b in lista)]
        def col(i): return [s[i] for s in m if s[i] is not None]
        ram, p, g = col(1), col(2), col(3)
        return dict(n_muestras=len(m),
                    ram_media_mb=int(np.mean(ram)) if ram else None,
                    ram_pico_mb=max(ram) if ram else None,
                    potencia_media_mw=int(np.mean(p)) if p else None,
                    potencia_pico_mw=max(p) if p else None,
                    gpu_uso_medio_pct=round(float(np.mean(g)), 1) if g else None)

    def parar(self):
        if self.proc:
            self.proc.terminate()


# --------------------------------------------------------------------
# Distancias de superficie (mismo metodo que 04_evaluar_por_caso.py)
# --------------------------------------------------------------------
def hd95_assd(a, b, spacing):
    """HD95 y ASSD en mm entre las mascaras a y b. None si alguna esta vacia."""
    from scipy import ndimage as ndi
    if a.sum() == 0 or b.sum() == 0:
        return None, None
    sa = np.logical_xor(a, ndi.binary_erosion(a))
    sb = np.logical_xor(b, ndi.binary_erosion(b))
    if sa.sum() == 0 or sb.sum() == 0:
        return None, None
    d_ab = ndi.distance_transform_edt(~sb, sampling=spacing)[sa]
    d_ba = ndi.distance_transform_edt(~sa, sampling=spacing)[sb]
    todas = np.concatenate([d_ab, d_ba])
    return round(float(np.percentile(todas, 95)), 2), round(float(todas.mean()), 2)


# --------------------------------------------------------------------
# Envoltorio minimo de TensorRT
# --------------------------------------------------------------------
class MotorTRT:
    def __init__(self, ruta_engine):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401  (inicializa el contexto CUDA)
        self.trt, self.cuda = trt, cuda

        logger = trt.Logger(trt.Logger.WARNING)
        # [TRT 8.5] InstanceNorm va como plugin (InstanceNormalization_TRT): hay que registrar los
        # plugins antes de deserializar (trtexec lo hace solo; en TRT 10 es capa nativa)
        trt.init_libnvinfer_plugins(logger, "")
        with open(ruta_engine, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        assert self.engine is not None, "No pude deserializar el motor: " + ruta_engine
        self.ctx = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # nombres de entrada/salida (API de TensorRT 8.5+ y 10.x)
        self.nombres = []
        try:
            for i in range(self.engine.num_io_tensors):
                self.nombres.append(self.engine.get_tensor_name(i))
            self.entrada = [n for n in self.nombres
                            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
            self.salida = [n for n in self.nombres
                           if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
            self.api_nueva = True
        except AttributeError:
            self.entrada, self.salida, self.api_nueva = None, None, False
        # eventos para medir SOLO el tiempo de GPU
        self.ev_ini = cuda.Event()
        self.ev_fin = cuda.Event()
        self.buffers = None

    def _reservar(self, forma_in, forma_out):
        cuda = self.cuda
        n_in = int(np.prod(forma_in)); n_out = int(np.prod(forma_out))
        d_in = cuda.mem_alloc(n_in * 4)
        d_out = cuda.mem_alloc(n_out * 4)
        h_out = cuda.pagelocked_empty(n_out, dtype=np.float32)
        self.buffers = (d_in, d_out, h_out, forma_out)
        return self.buffers

    def inferir(self, parche):
        """Devuelve (salida, t_gpu_ms, t_transf_ms). parche: (1,C,Z,Y,X) float32."""
        cuda = self.cuda
        parche = np.ascontiguousarray(parche, dtype=np.float32)
        if self.api_nueva:
            self.ctx.set_input_shape(self.entrada, parche.shape)
            forma_out = tuple(self.ctx.get_tensor_shape(self.salida))
        else:
            forma_out = (parche.shape[0], 2) + parche.shape[2:]
        if self.buffers is None or self.buffers[3] != forma_out:
            self._reservar(parche.shape, forma_out)
        d_in, d_out, h_out, _ = self.buffers

        t0 = time.perf_counter()
        cuda.memcpy_htod_async(d_in, parche, self.stream)
        self.stream.synchronize()
        t1 = time.perf_counter()                       # transferencia de entrada

        self.ev_ini.record(self.stream)
        if self.api_nueva:
            self.ctx.set_tensor_address(self.entrada, int(d_in))
            self.ctx.set_tensor_address(self.salida, int(d_out))
            self.ctx.execute_async_v3(stream_handle=self.stream.handle)
        else:
            self.ctx.execute_async_v2(bindings=[int(d_in), int(d_out)],
                                      stream_handle=self.stream.handle)
        self.ev_fin.record(self.stream)
        self.stream.synchronize()
        t_gpu = self.ev_ini.time_till(self.ev_fin)     # ms, solo kernels

        t2 = time.perf_counter()
        cuda.memcpy_dtoh_async(h_out, d_out, self.stream)
        self.stream.synchronize()
        t3 = time.perf_counter()                       # transferencia de salida

        t_transf = (t1 - t0 + t3 - t2) * 1000.0
        return h_out.reshape(forma_out).copy(), t_gpu, t_transf


# --------------------------------------------------------------------
# Ventana deslizante con ponderacion gaussiana (como nnU-Net)
# --------------------------------------------------------------------
def mapa_gaussiano(patch, sigma_scale=1.0 / 8):
    from scipy.ndimage import gaussian_filter
    tmp = np.zeros(patch, dtype=np.float32)
    centro = tuple(s // 2 for s in patch)
    tmp[centro] = 1
    sig = [s * sigma_scale for s in patch]
    g = gaussian_filter(tmp, sig, 0, mode="constant", cval=0)
    g = g / g.max()
    g[g == 0] = g[g != 0].min()
    return g.astype(np.float32)


def posiciones(tam, patch, paso=0.5):
    """Posiciones de inicio de cada ventana en un eje."""
    out = []
    for s, p in zip(tam, patch):
        if s <= p:
            out.append([0]); continue
        salto = max(int(round(p * paso)), 1)
        n = int(np.ceil((s - p) / salto)) + 1
        ps = [int(round(i * (s - p) / (n - 1))) for i in range(n)]
        out.append(sorted(set(ps)))
    return out


def inferir_volumen(motor, vol, patch, gauss, paso=0.5, n_clases=2):
    """vol: (C,Z,Y,X). Devuelve (logits_acumulados, tiempos)."""
    C, Z, Y, X = vol.shape
    Z0, Y0, X0 = Z, Y, X                     # tamano original (para recortar al final)
    pz, py, px = patch
    # relleno SIMETRICO, igual que nnU-Net (pad_nd_image): mitad delante, mitad detras
    dif = [max(0, pz - Z), max(0, py - Y), max(0, px - X)]
    pad = [(0, 0)] + [(d // 2, d - d // 2) for d in dif]
    if any(d for d in dif):
        vol = np.pad(vol, pad, mode="constant")
        C, Z, Y, X = vol.shape
    acum = np.zeros((n_clases, Z, Y, X), dtype=np.float32)
    pesos = np.zeros((Z, Y, X), dtype=np.float32)

    zs, ys, xs = posiciones((Z, Y, X), patch, paso)
    t_gpu_tot, t_tr_tot, n = 0.0, 0.0, 0
    t_ini = time.perf_counter()
    for z0 in zs:
        for y0 in ys:
            for x0 in xs:
                parche = vol[None, :, z0:z0 + pz, y0:y0 + py, x0:x0 + px]
                sal, tg, tt = motor.inferir(parche)
                t_gpu_tot += tg; t_tr_tot += tt; n += 1
                sal = sal[0]
                acum[:, z0:z0 + pz, y0:y0 + py, x0:x0 + px] += sal * gauss
                pesos[z0:z0 + pz, y0:y0 + py, x0:x0 + px] += gauss
    t_total = (time.perf_counter() - t_ini) * 1000.0
    acum /= np.maximum(pesos, 1e-8)
    (a0, _), (b0, _), (c0, _) = pad[1], pad[2], pad[3]
    acum = acum[:, a0:a0 + Z0, b0:b0 + Y0, c0:c0 + X0]   # quitar el relleno: misma forma que la entrada
    tiempos = dict(n_parches=n, t_total_ms=round(t_total, 1),
                   t_gpu_ms=round(t_gpu_tot, 1), t_transfer_ms=round(t_tr_tot, 1),
                   t_orquestacion_ms=round(t_total - t_gpu_tot - t_tr_tot, 1))
    return acum, tiempos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--pack", default=None,
                    help="Carpeta jetson_pack generada en Colab (RECOMENDADO): *_data.npy + *_seg.npz")
    ap.add_argument("--preprocessed", default=None,
                    help="(antiguo) carpeta con .npz preprocesados de nnU-Net < 2.6")
    ap.add_argument("--casos_val", default=None, help="splits_final.json")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--config", default=None, help="*.config.json del export")
    ap.add_argument("--patch", type=int, nargs=3, default=[80, 192, 160])
    ap.add_argument("--paso", type=float, default=0.5)
    ap.add_argument("--limite", type=int, default=0, help="Solo N casos (0 = todos)")
    ap.add_argument("--sin_tegrastats", action="store_true", help="No medir memoria ni consumo")
    ap.add_argument("--sin_hd95", action="store_true", help="No calcular HD95/ASSD (mas rapido)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    patch = tuple(args.patch)
    spacing = None
    if args.config and os.path.exists(args.config):
        cfg = json.load(open(args.config))
        patch = tuple(cfg.get("patch_size", patch))
        spacing = tuple(cfg["spacing"]) if cfg.get("spacing") else None
        log("patch del config: %s | espaciado (mm): %s" % (patch, spacing))
    if spacing is None and not args.sin_hd95:
        log("AVISO: sin espaciado en el config -> no se calcula HD95/ASSD")

    os.makedirs(args.out, exist_ok=True)

    # casos de validacion
    import glob
    assert args.pack or args.preprocessed, "Indica --pack (recomendado) o --preprocessed"
    if args.pack:
        ref = json.load(open(os.path.join(args.pack, "referencia_pytorch.json")))
        todos = [os.path.join(args.pack, k + "_data.npy") for k in sorted(ref["casos"])]
    else:
        ref = None
        todos = sorted(glob.glob(os.path.join(args.preprocessed, "*.npz")))
    if args.pack:
        casos = todos
        log("Paquete: %d casos de validacion (particion %s)" % (len(casos), ref.get("fold")))
    elif args.casos_val and os.path.exists(args.casos_val):
        sp = json.load(open(args.casos_val))
        val = set(sp[args.fold]["val"])
        casos = [f for f in todos if os.path.basename(f).replace(".npz", "") in val]
        log("Casos de validacion del fold %d: %d" % (args.fold, len(casos)))
    else:
        casos = todos
        log("AVISO: sin splits -> uso los %d casos disponibles" % len(casos))
    if args.limite:
        casos = casos[:args.limite]

    # memoria y consumo en REPOSO (antes de cargar el motor), como linea base
    mon = None if args.sin_tegrastats else MonitorTegra()
    t_rep0 = time.perf_counter()
    if mon and mon.ok:
        log("Midiendo reposo 5 s (memoria y consumo base)...")
        time.sleep(5)
    t_rep1 = time.perf_counter()

    log("Cargando motor: %s" % args.engine)
    motor = MotorTRT(args.engine)
    gauss = mapa_gaussiano(patch)

    def dice(a, b):
        s_ = a.sum() + b.sum()
        return 1.0 if s_ == 0 else float(2.0 * np.logical_and(a, b).sum() / s_)

    registro = []
    ventanas_inf = []          # intervalos de inferencia pura (para tegrastats)
    for f in casos:
        if args.pack:
            nombre = os.path.basename(f).replace("_data.npy", "")
            vol = np.load(f).astype(np.float32)
        else:
            nombre = os.path.basename(f).replace(".npz", "")
            vol = np.load(f)["data"].astype(np.float32)
        t_a = time.perf_counter()
        logits, t = inferir_volumen(motor, vol, patch, gauss, args.paso)
        ventanas_inf.append((t_a, time.perf_counter()))
        mask = np.argmax(logits, axis=0).astype(np.uint8)
        np.savez_compressed(os.path.join(args.out, nombre + "_mask.npz"), mask=mask)
        if args.pack:
            z = np.load(os.path.join(args.pack, nombre + "_seg.npz"))
            gt, pt = z["seg"] > 0, z["pred_pytorch"] > 0
            t["dice_vs_gt"] = round(dice(mask > 0, gt), 4)
            t["dice_vs_pytorch"] = round(dice(mask > 0, pt), 4)
            t["dice_pytorch_ref"] = ref["casos"][nombre]["dice_pytorch"]
            t["fallo_total"] = bool(t["dice_vs_gt"] < 0.1)
            if spacing and not args.sin_hd95:
                t["hd95_mm"], t["assd_mm"] = hd95_assd(mask > 0, gt, spacing)
        t["caso"] = nombre
        registro.append(t)
        extra = ("  Dice %.4f (PyTorch %.4f, acuerdo %.4f)" % (t["dice_vs_gt"], t["dice_pytorch_ref"], t["dice_vs_pytorch"])
                 if args.pack else "")
        if t.get("hd95_mm") is not None:
            extra += "  HD95 %.1f mm" % t["hd95_mm"]
        log("  %-24s total=%.1fs gpu=%.1fs transf=%.1fs orquest=%.1fs (%d parches)%s" %
            (nombre, t["t_total_ms"] / 1000, t["t_gpu_ms"] / 1000,
             t["t_transfer_ms"] / 1000, t["t_orquestacion_ms"] / 1000, t["n_parches"], extra))

    # ---------------- agregado ----------------
    import statistics as st
    tot = st.mean([r["t_total_ms"] for r in registro]) / 1000
    gpu = st.mean([r["t_gpu_ms"] for r in registro]) / 1000
    trf = st.mean([r["t_transfer_ms"] for r in registro]) / 1000
    orq = st.mean([r["t_orquestacion_ms"] for r in registro]) / 1000
    resumen = dict(engine=os.path.basename(args.engine), n_casos=len(registro),
                   t_total_s=round(tot, 2), t_gpu_s=round(gpu, 2),
                   t_transfer_s=round(trf, 2), t_orquestacion_s=round(orq, 2),
                   pct_gpu=round(100 * gpu / tot, 1) if tot else None,
                   pct_transfer=round(100 * trf / tot, 1) if tot else None,
                   pct_orquestacion=round(100 * orq / tot, 1) if tot else None)
    if args.pack:
        dg = [r["dice_vs_gt"] for r in registro]; dp = [r["dice_vs_pytorch"] for r in registro]
        resumen.update(dice_medio=round(float(np.mean(dg)), 4), dice_mediana=round(float(np.median(dg)), 4),
                       fallos_totales=int(sum(r["fallo_total"] for r in registro)),
                       acuerdo_medio_con_pytorch=round(float(np.mean(dp)), 4),
                       vuelcos=[r["caso"] for r in registro if r["dice_pytorch_ref"] >= 0.1 and r["fallo_total"]])
        print("\nEXACTITUD: Dice medio %.4f | mediana %.4f | fallos %d/%d | acuerdo con PyTorch %.4f"
              % (resumen["dice_medio"], resumen["dice_mediana"], resumen["fallos_totales"], len(registro),
                 resumen["acuerdo_medio_con_pytorch"]))
        print("VUELCOS (casos buenos en PyTorch que este motor convierte en fallo total):",
              resumen["vuelcos"] if resumen["vuelcos"] else "NINGUNO")
        hd = [r["hd95_mm"] for r in registro if r.get("hd95_mm") is not None]
        asd = [r["assd_mm"] for r in registro if r.get("assd_mm") is not None]
        if hd:
            resumen.update(hd95_mediana_mm=round(float(np.median(hd)), 2), hd95_medio_mm=round(float(np.mean(hd)), 2),
                           assd_mediana_mm=round(float(np.median(asd)), 2), n_con_distancia=len(hd))
            print("DISTANCIAS: HD95 mediana %.2f mm | ASSD mediana %.2f mm (%d casos con contorno; "
                  "los fallos totales no tienen distancia definida)" % (resumen["hd95_mediana_mm"],
                                                                         resumen["assd_mediana_mm"], len(hd)))

    # ---------------- recursos: tamano, memoria, consumo ----------------
    rec = dict(tamano_motor_MB=round(os.path.getsize(args.engine) / 1e6, 1))
    if mon and mon.ok:
        time.sleep(0.3)
        rep_ = mon.ventanas([(t_rep0, t_rep1)])
        inf_ = mon.ventanas(ventanas_inf)
        mon.parar()
        rec.update(reposo=rep_, inferencia=inf_)
        if inf_["ram_pico_mb"] and rep_["ram_media_mb"]:
            rec["ram_incremento_mb"] = inf_["ram_pico_mb"] - rep_["ram_media_mb"]
        if inf_["potencia_media_mw"]:
            rec["energia_por_volumen_J"] = round(inf_["potencia_media_mw"] / 1000.0 * tot, 1)
            if rep_["potencia_media_mw"]:
                rec["potencia_dinamica_mw"] = inf_["potencia_media_mw"] - rep_["potencia_media_mw"]
        else:
            log("AVISO: tegrastats no da VDD_IN. Si pasa, repite con 'sudo tegrastats' abierto en otra terminal.")
    resumen["recursos"] = rec
    print("RECURSOS: motor %.1f MB" % rec["tamano_motor_MB"], end="")
    if "ram_incremento_mb" in rec:
        print(" | RAM pico %d MB (+%d MB sobre reposo)" % (rec["inferencia"]["ram_pico_mb"], rec["ram_incremento_mb"]), end="")
    if "energia_por_volumen_J" in rec:
        print(" | potencia media %.2f W | energia %.1f J/volumen | GPU %.0f %%" % (
            rec["inferencia"]["potencia_media_mw"] / 1000.0, rec["energia_por_volumen_J"],
            rec["inferencia"]["gpu_uso_medio_pct"] or 0), end="")
    print()

    json.dump(dict(resumen=resumen, casos=registro),
              open(os.path.join(args.out, "tiempos.json"), "w"), indent=2)

    print("\n" + "=" * 66)
    print("DESCOMPOSICION DEL TIEMPO  [%s]" % resumen["engine"])
    print("=" * 66)
    print("  Tiempo total por volumen : %6.2f s   (100 %%)" % tot)
    print("  - calculo en GPU (kernel): %6.2f s   (%4.1f %%)  <- aqui actua el INT8" % (gpu, resumen["pct_gpu"]))
    print("  - transferencias GPU/CPU : %6.2f s   (%4.1f %%)" % (trf, resumen["pct_transfer"]))
    print("  - orquestacion (host)    : %6.2f s   (%4.1f %%)  <- aqui el INT8 no puede hacer nada" % (orq, resumen["pct_orquestacion"]))
    if resumen["pct_gpu"] is not None and resumen["pct_gpu"] < 40:
        print("\n  LECTURA: el calculo es MINORITARIO en el tiempo total. Cualquier")
        print("  conclusion del tipo 'el INT8 no acelera' medida solo de extremo a")
        print("  extremo estaria describiendo el pipeline, no la cuantizacion.")
    print("\nGuardado: %s" % os.path.join(args.out, "tiempos.json"))


if __name__ == "__main__":
    main()
