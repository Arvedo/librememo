#---
# name: librememo
# group: llm
# config: config.py
# depends: [vllm]
# test: test.py
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG LIBREMEMO_REPO="https://github.com/Arvedo/librememo.git"
ARG LIBREMEMO_REF="main"
ARG LIBREMEMO_BACKEND="vllm"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    BACKEND=${LIBREMEMO_BACKEND} \
    PROFILE=jetson \
    MAX_PACKAGES=999

RUN git clone --depth 1 --branch "${LIBREMEMO_REF}" "${LIBREMEMO_REPO}" /app \
 && pip3 install --no-cache-dir -r /app/requirements.txt \
 && pip3 install --no-cache-dir --no-deps --no-build-isolation -e /app \
 && sed -i 's/\r$//' /app/docker/entrypoint.sh \
 && chmod +x /app/docker/entrypoint.sh

WORKDIR /app
VOLUME ["/cache"]
ENTRYPOINT ["/app/docker/entrypoint.sh"]
