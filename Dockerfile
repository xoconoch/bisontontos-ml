ARG DEVICE=cpu

# Dependencias Python (ONNX Runtime CPU u OpenVINO según DEVICE)
FROM python:3.12-slim AS pydeps
ARG DEVICE=cpu
ENV PIP_NO_CACHE_DIR=1
COPY requirements.txt ./
RUN case "$DEVICE" in \
        openvino) ORT=onnxruntime-openvino==1.24.1 ;; \
        *) ORT=onnxruntime==1.20.1 ;; \
    esac && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt "$ORT"

# Librerías OpenCL de Intel para GPU (se copian a la imagen openvino)
FROM ubuntu:24.04 AS ovdeps
RUN apt-get update \
    && apt-get install -y --no-install-recommends --download-only intel-opencl-icd \
    && mkdir -p /ov \
    && for deb in /var/cache/apt/archives/*.deb; do dpkg-deb -x "$deb" /ov; done \
    && sed -i 's#/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so#/opt/ov/lib/intel-opencl/libigdrcl.so#' \
        /ov/etc/OpenCL/vendors/intel.icd

FROM python:3.12-slim AS final-cpu
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY --from=pydeps /install/lib/python3.12/site-packages /opt/py
ENV PYTHONPATH=/app:/opt/py
ENV EMBEDDING_MODEL=intfloat/multilingual-e5-base
ENV ONNX_MODEL_REPO=Xenova/multilingual-e5-base
ENV PORT=8000
COPY app.py ./
EXPOSE 8000
VOLUME ["/root/.cache/huggingface"]
CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM ubuntu:24.04 AS final-openvino
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY --from=ovdeps /ov/usr/lib/x86_64-linux-gnu /opt/ov/lib
COPY --from=ovdeps /ov/usr/lib/llvm-14 /opt/ov/llvm-14
COPY --from=ovdeps /ov/etc/OpenCL /etc/OpenCL
COPY --from=pydeps /install/lib/python3.12/site-packages /opt/py
ENV PYTHONPATH=/app:/opt/py
ENV LD_LIBRARY_PATH=/opt/ov/lib:/opt/ov/lib/intel-opencl
ENV EMBEDDING_MODEL=intfloat/multilingual-e5-base
ENV ONNX_MODEL_REPO=Xenova/multilingual-e5-base
ENV PRIMARY_PROVIDER=OpenVINOExecutionProvider
ENV PRIMARY_PROVIDER_OPTIONS={"device_type":"GPU","precision":"FP32","cache_dir":"/root/.cache/onnx-openvino"}
ENV CPU_PROVIDER=CPUExecutionProvider
ENV CPU_FALLBACK_TTL=300
ENV PORT=8000
COPY app.py ./
EXPOSE 8000
VOLUME ["/root/.cache/huggingface", "/root/.cache/onnx-openvino"]
CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM final-${DEVICE} AS final
