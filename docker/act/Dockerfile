# Build from /root/noah after creating docker/act/runtime/act-runtime.tar.gz:
# docker build -f dobot-nexus/docker/act/Dockerfile -t dobot-nexus-act:dev /root/noah
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ARG ACT_SERVICE_REF
ARG ACT_SERVICE_COMMIT
ARG ACT_TRAIN_REF
ARG ACT_TRAIN_COMMIT
LABEL org.opencontainers.image.source="dobot-nexus" \
      io.dobot.act.service.ref="$ACT_SERVICE_REF" \
      io.dobot.act.service.commit="$ACT_SERVICE_COMMIT" \
      io.dobot.act.train.ref="$ACT_TRAIN_REF" \
      io.dobot.act.train.commit="$ACT_TRAIN_COMMIT"

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 \
    ACT_TRAIN_ROOT=/opt/dodotnexus ACT_SERVICE_ROOT=/opt/dobot-nexus \
    PYTHONPATH=/opt/dobot-nexus \
    PATH=/opt/act-runtime/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgl1 libglib2.0-0 libgomp1 tini \
    && rm -rf /var/lib/apt/lists/*
COPY dobot-nexus/docker/act/runtime/act-runtime.tar.gz /tmp/act-runtime.tar.gz
COPY dobot-nexus/docker/act/runtime/act-runtime.tar.gz.sha256 /tmp/act-runtime.tar.gz.sha256
RUN cd /tmp && sha256sum --check act-runtime.tar.gz.sha256 \
    && mkdir /opt/act-runtime \
    && tar -xzf act-runtime.tar.gz -C /opt/act-runtime \
    && /opt/act-runtime/bin/conda-unpack \
    && rm -f act-runtime.tar.gz act-runtime.tar.gz.sha256

# Keep the image source-only. The root build-context .dockerignore excludes
# datasets, checkpoints, Git metadata, tests and unrelated model families.
COPY dodotnexus/core /opt/dodotnexus/core
COPY dodotnexus/data /opt/dodotnexus/data
COPY dodotnexus/optim /opt/dodotnexus/optim
COPY dodotnexus/policies /opt/dodotnexus/policies
COPY dodotnexus/scripts/train.py /opt/dodotnexus/scripts/train.py
COPY dobot-nexus/act_train_service /opt/dobot-nexus/act_train_service
COPY dobot-nexus/examples/configs/train/act.yaml /opt/dobot-nexus/examples/configs/train/act.yaml
WORKDIR /opt/dodotnexus
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/act-runtime/bin/python", "-m", "act_train_service"]
CMD ["run-preset"]
