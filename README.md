# bisontontos-ml

Servicio de embeddings para [Bisontontos](../bisontontos) usando **ONNX Runtime**
sin PyTorch. Con el modelo por defecto (`intfloat/multilingual-e5-base`
cuantizado a int8, 768 dims) corre en **<1 GB de RAM** en CPU (RSS típico
~700 MB). También soporta aceleración por **OpenVINO** (GPU/CPU/NPU de
Intel) y CUDA con el mismo esquema de proveedores que
[xoconoch/absmouth](https://github.com/xoconoch/absmouth).

## Contrato

- `GET /health` → `{"status":"ok","model":"intfloat/multilingual-e5-base","dim":768,"provider":"CPUExecutionProvider"}`
- `POST /embed` con `{"texts":["..."],"input_type":"query"|"passage"}`
  → `{"embeddings":[[...]],"model":"...","dim":N}`
  - `input_type` es opcional (default `passage`). Para modelos E5 se antepone
    `query: ` o `passage: `. Bisontontos manda `query` al buscar y `passage`
    al embeber ejercicios.
- Si `ML_API_KEY` está definido, `/embed` requiere
  `Authorization: Bearer <ML_API_KEY>` (`/health` queda abierto).

## Proveedores / aceleración

Variables (mismas que absmouth):

| Variable | Default | Descripción |
| --- | --- | --- |
| `PRIMARY_PROVIDER` | `CPUExecutionProvider` | `CPUExecutionProvider`, `OpenVINOExecutionProvider` o `CUDAExecutionProvider` |
| `PRIMARY_PROVIDER_OPTIONS` | según proveedor | JSON con opciones del proveedor |
| `CPU_PROVIDER` | `CPUExecutionProvider` | Proveedor del respaldo CPU |
| `CPU_PROVIDER_OPTIONS` | `{}` | Opciones del respaldo |
| `CPU_FALLBACK_TTL` | `300` | Segundos de inactividad antes de descargar la sesión CPU de respaldo |
| `OPENVINO_CACHE_DIR` | `/root/.cache/onnx-openvino` | Caché de compilación de OpenVINO |

Si el proveedor primario falla al iniciar o produce NaN/error en inferencia, se
usa automáticamente el respaldo CPU (y se descarga tras `CPU_FALLBACK_TTL`).

### OpenVINO (Intel GPU)

La imagen `openvino` incluye `onnxruntime-openvino==1.24.1` y las librerías
OpenCL de Intel:

```bash
docker build -t bisontontos-ml:openvino --build-arg DEVICE=openvino .
docker run --rm -p 8000:8000 --env-file .env \
  --device /dev/dri \
  -v bisontontos-ml-hf:/root/.cache/huggingface \
  -v bisontontos-ml-ov:/root/.cache/onnx-openvino \
  bisontontos-ml:openvino
```

Con en `.env`:

```env
PRIMARY_PROVIDER=OpenVINOExecutionProvider
PRIMARY_PROVIDER_OPTIONS={"device_type":"GPU","precision":"FP32","cache_dir":"/root/.cache/onnx-openvino"}
```

Para CPU o NPU de Intel cambia `device_type` a `CPU` o `NPU`. Si usas un modelo
cuantizado int8 y OpenVINO GPU no lo acelera bien, puedes bajar un modelo fp16
(`onnx/model_fp16.onnx`) o fp32 con `ONNX_MODEL_FILE`.

### CUDA

Con una imagen que tenga `onnxruntime-gpu` y las librerías CUDA:

```env
PRIMARY_PROVIDER=CUDAExecutionProvider
PRIMARY_PROVIDER_OPTIONS={"device_id":0}
```

## Modelo y memoria

| Variable | Default | Descripción |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Nombre lógico del modelo |
| `ONNX_MODEL_REPO` | `Xenova/multilingual-e5-base` | Repo HF con el ONNX pre-cuantizado |
| `ONNX_MODEL_FILE` | `onnx/model_quantized.onnx` | Archivo ONNX dentro del repo |
| `ONNX_MODEL_DIR` | vacío | Directorio local con modelo, `tokenizer.json` y `config.json` |
| `ONNX_MODEL_PATH` | vacío | Ruta directa a un `.onnx` local |
| `MAX_LENGTH` | `512` | Longitud máxima de tokens |
| `ONNX_INTRA_OP_THREADS` | `min(4, CPUs)` | Hilos de inferencia |
| `ML_API_KEY` | vacío | Token compartido opcional con Bisontontos |
| `MAX_TEXTS` | `256` | Máximo de textos por lote |
| `PORT` | `8000` | Puerto HTTP |

`EMBEDDING_MODEL` y `EMBEDDING_DIM` en Bisontontos deben coincidir con el modelo
y dimensión de este servicio (por defecto `intfloat/multilingual-e5-base` y
`768`). Si cambias de modelo, Bisontontos invalida los vectores y los recalcula
automáticamente.

La primera vez descarga el ONNX cuantizado (~278 MB) y el tokenizer desde
Hugging Face; monta `/root/.cache/huggingface` como volumen para conservarlos.

## Uso local

```bash
pip install -r requirements.txt onnxruntime==1.20.1
# o para OpenVINO: pip install -r requirements.txt onnxruntime-openvino==1.24.1
uvicorn app:app --host 0.0.0.0 --port 8000
```

Docker CPU:

```bash
docker build -t bisontontos-ml .
docker run --rm -p 8000:8000 --env-file .env -v bisontontos-ml-hf:/root/.cache/huggingface bisontontos-ml
```

En Bisontontos configura `ML_URL=http://<host>:8000` (y `ML_API_KEY` si lo usas).
