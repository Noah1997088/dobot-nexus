# Build with docker/act/build.sh. The Conda runtime is mounted at job startup.
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git openssh-client libgl1 libglib2.0-0 libgomp1 tini util-linux \
    && rm -rf /var/lib/apt/lists/*
COPY entrypoint.sh /usr/local/bin/act-train-job
RUN chmod 0755 /usr/local/bin/act-train-job
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/act-train-job"]
CMD ["run-preset"]
