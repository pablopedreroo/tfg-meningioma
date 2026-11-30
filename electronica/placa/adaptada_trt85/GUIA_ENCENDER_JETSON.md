# Guía: encender y preparar la Jetson Orin Nano (desde cero)

*Escrita el 29/09/2026 con la documentación oficial de NVIDIA de agosto de 2026. Pensada para hacerla sin saber Linux: cada paso es una sola acción.*

---

## Qué versión instalamos y por qué

**JetPack 6.2.1 (con TensorRT 10.3).** No la última (7.2.1). Es **exactamente** la misma versión que usó Pablo en su memoria de electrónica (JetPack 6.2.1, L4T R36.4, CUDA 12.6, cuDNN 9.3, TensorRT 10.3, Python 3.10).

La razón es metodológica, no de comodidad. El experimento central del TFG compara la cuantización INT8 **implícita** con la **explícita** sobre la misma placa. Pablo midió la implícita con **TensorRT 10.3** (JetPack 6.2). Si usamos esa misma versión:

- Podemos **reproducir su 44 %** de capas en INT8 como control. Si nos sale parecido, sabemos que nuestro montaje es correcto.
- Cualquier mejora con el método explícito se atribuirá **al método**, no a que NVIDIA haya mejorado el compilador entre versiones.

Con JetPack 7.2.1 (TensorRT 10.16) esa comparación quedaría contaminada. La implícita sigue existiendo en ambas versiones (NVIDIA no la elimina hasta TensorRT 11), así que no perdemos nada.

---

## Lo que necesitas tener a mano

| Material | ¿Imprescindible? |
|---|---|
| La Jetson Orin Nano con su fuente de 19 V (viene en la caja) | Sí |
| **Tarjeta microSD de 64 GB o más**, tipo UHS-1 | Sí (no viene en la caja) |
| Lector de tarjetas SD para tu PC | Sí |
| **Monitor con entrada DisplayPort** (o adaptador DisplayPort → HDMI *activo*) | Sí, para la primera vez |
| Teclado y ratón USB | Sí, para la primera vez |
| Cable de red (Ethernet) o wifi | Sí |
| Programa **Balena Etcher** en tu PC (gratis) | Sí |

> Si no tienes monitor DisplayPort: un adaptador DisplayPort → HDMI cuesta unos 10-15 €. Tiene que ser **activo**; los pasivos a veces no dan imagen.

Tiempo total estimado: **1,5 a 3 horas**, casi todo esperando descargas y reinicios.

---

## PASO 1 — Mirar qué firmware trae la placa (5 minutos)

La placa trae un "firmware" de fábrica (el programa que arranca antes que el sistema). Si es muy antiguo, JetPack 6 no arranca. Hay que mirarlo primero.

1. Conecta el monitor (DisplayPort) a la Jetson.
2. Conecta el teclado USB.
3. **No** metas todavía ninguna tarjeta.
4. Enchufa la fuente de 19 V. Se enciende sola (se ilumina un LED verde).
5. En cuanto aparezca el logo de NVIDIA, **pulsa la tecla Esc varias veces seguidas**.
6. Se abre un menú azul/gris. Arriba del todo hay una línea con un número de versión. **Apúntalo o hazle una foto.**
7. Desenchufa la fuente.

**Cómo leer el número:**

- Empieza por **36** (por ejemplo 36.3.0, 36.4.3) → **salta al PASO 3.**
- Empieza por **35 o menos** (por ejemplo 35.5.0, 34.1) → **haz el PASO 2.**

---

## PASO 2 — Solo si el firmware es 35 o menor: actualizarlo (45-60 min)

Es un "puente": se instala primero una versión vieja (5.1.3) que se encarga de actualizar el firmware.

1. En tu PC, descarga la imagen **JetPack 5.1.3** para Orin Nano. El fichero se llama exactamente `JP513-orin-nano-sd-card-image_b29.zip`. Página: https://developer.nvidia.com/embedded/jetpack-sdk-513
2. Abre **Balena Etcher** → *Flash from file* → elige ese .zip → *Select target* → tu microSD → *Flash*. Espera a que termine (10-20 min).
3. Mete la microSD en la ranura **de debajo del módulo** (la placa pequeña que va encima del disipador).
4. Conecta monitor, teclado, ratón y cable de red. Enchufa la fuente.
5. Sigue el asistente de Ubuntu: acepta la licencia, idioma, zona horaria, usuario y contraseña. **Apunta el usuario y la contraseña.**
6. Espera 5 minutos en el escritorio. Puede salir un aviso de actualización del *bootloader*: déjalo hacer.
7. Reinicia (menú arriba a la derecha → *Restart*). Verás una barra de progreso de actualización. **No desenchufes.**
8. Cuando vuelva al escritorio, abre la *Terminal* (botón de aplicaciones → Terminal) y escribe, una línea cada vez, pulsando Enter:
   ```
   sudo apt update
   sudo apt install nvidia-l4t-jetson-orin-nano-qspi-updater
   ```
   Te pedirá la contraseña (no se ve al escribirla, es normal).
9. Reinicia otra vez. Vuelve a salir una barra de progreso. **No desenchufes.**
10. Cuando termine, apaga y desenchufa. La placa ya está lista para JetPack 6.

---

## PASO 3 — Instalar JetPack 6.2.1 (40-60 min)

1. En tu PC, descarga la imagen de **JetPack 6.2.1 para Orin Nano** (unos 10 GB comprimida):
   https://developer.nvidia.com/downloads/embedded/L4T/r36_Release_v4.4/jp62-r1-orin-nano-sd-card-image.zip
2. Abre **Balena Etcher** → *Flash from file* → ese .zip → tu microSD → *Flash*. (Si usaste la microSD en el paso 2, se sobrescribe; es lo que queremos.)
3. Mete la microSD en la Jetson. Conecta monitor, teclado, ratón y red. Enchufa.
4. Asistente de Ubuntu otra vez: licencia, idioma, zona horaria, **usuario y contraseña (apúntalos)**.
5. Cuando estés en el escritorio, abre la Terminal y escribe:
   ```
   sudo systemctl status nv-l4t-bootloader-config
   ```
   Pulsa `q` para salir. Si ves que ha programado una actualización, **reinicia una vez más** y deja que termine la barra de progreso.

---

## PASO 4 — Instalar las herramientas de IA (TensorRT, CUDA) (20-40 min)

En la Terminal de la Jetson, una línea cada vez:

```
sudo apt update
sudo apt install -y nvidia-jetpack
```

Tarda. Cuando acabe, reinicia.

---

## PASO 5 — Poner la placa a máxima potencia (1 minuto)

1. Arriba a la derecha del escritorio, pulsa el icono del modo de energía.
2. Elige **MAXN SUPER**.

Pablo midió en este mismo modo (**MAXN_SUPER, 25 W**) y además bloqueó las frecuencias al máximo antes de cada medición. Lo replicamos exactamente. Antes de cada sesión de medidas, en la Terminal:

```
sudo jetson_clocks
```

Así las diferencias de tiempo entre motores se deberán a la precisión y no a que la placa haya subido o bajado de velocidad por su cuenta.

---

## PASO 6 — Comprobar que todo está bien y apuntar versiones (5 minutos)

En la Terminal:

```
cat /etc/nv_tegra_release
python3 -c "import tensorrt; print('TensorRT', tensorrt.__version__)"
nvcc --version | tail -2
free -h
```

**Lo que debe salir:**

- Primera línea: algo como `R36 (release), REVISION: 4.4`.
- TensorRT: **10.3.0.algo**.
- CUDA: 12.6.
- Memoria: unos 7,4 GB en total.

**Hazle una foto a la pantalla y mándamela.** Esas versiones van tal cual al capítulo de Materiales y Métodos de la memoria de electrónica.

---

## PASO 7 — Memoria de intercambio (swap) de 8 GB (5 minutos) — OBLIGATORIO

Construir los motores INT8 de nnU-Net necesita más memoria de la que tiene la placa. Pablo tuvo que activar entre 8 y 11 GB de swap para compilar el INT8 (su memoria, Tabla 3). Sin esto, la compilación se cuelga o se corta sola.

Analogía: el swap es una mesa auxiliar. Cuando la mesa principal (la RAM de 8 GB) se llena, se apoyan cosas en la auxiliar. Es más lenta, pero evita que todo se caiga al suelo.

En la Terminal, una línea cada vez:

```
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

En la última línea, la fila `Swap` debe mostrar unos 8 GB o más. Con la última línea de `echo`, se activa sola en cada arranque.

---

## PASO 8 — pycuda (5-10 minutos)

```
pip3 install pycuda
python3 -c "import pycuda.autoinit; print('pycuda OK')"
```

Si sale `pycuda OK`, la placa está lista para el `RUNBOOK.md`.

---

## Si algo sale mal

| Qué ves | Qué significa | Qué hacer |
|---|---|---|
| Pantalla negra al arrancar con la microSD de JetPack 6 | Firmware demasiado viejo | Apaga y haz el PASO 2 |
| Aparece "UEFI Interactive Shell" | Firmware demasiado viejo | Apaga y haz el PASO 2 |
| El monitor no da imagen nunca, ni el logo | Adaptador pasivo o monitor | Prueba otro cable o monitor DisplayPort directo |
| `import tensorrt` da error | Falta el PASO 4 | Repite `sudo apt install -y nvidia-jetpack` |
| Se queda en una barra de progreso mucho rato | Actualizando firmware | Espera hasta 20 min. **Nunca** desenchufes durante una actualización |

---

## Qué NO hacer

- No escribas la imagen ISO de JetPack 7 en la microSD: esa versión ya no usa tarjeta y además no es la que queremos.
- No desenchufes nunca mientras veas una barra de progreso.
- No instales nada más por tu cuenta en la placa. Cuando esté lista, el resto lo hacemos con los scripts de la carpeta `jetson/`.

---

*Fuentes: NVIDIA Jetson Orin Nano Developer Kit User Guide — Quick Start y JetPack 6.x Update Path (actualizadas el 13/08/2026); página de JetPack 6.2.3 (TensorRT 10.3, CUDA 12.6, cuDNN 9.3); JetPack 7.2.1 (TensorRT 10.16, sin imagen SD); notas de TensorRT sobre la retirada de la cuantización implícita en TensorRT 11.*
