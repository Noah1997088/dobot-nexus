# ACT BC 训练镜像使用

镜像把一次训练调用转换为 ACT BC 单卡任务。训练状态以 JSONL 写到 stdout，训练诊断写到 stderr。构建和环境打包说明见 [build.md](build.md)。

## 架构与依赖

- 镜像提供 Linux/CUDA 运行库、Git 和任务入口；宿主机需要 Docker、NVIDIA 驱动及 NVIDIA Container Toolkit 才能用 `--gpus`。
- Python、PyTorch、ACT 及服务依赖在独立的 Conda 运行时包中，启动时挂载到容器 `/runtime`；首次启动解压到 `/runtime-cache`，后续任务复用缓存。
- 训练代码默认在每次任务启动时从 GitHub `service` 分支克隆。可用 `ACT_GIT_URL` 和 `ACT_GIT_REF` 指定其他 Git 地址和分支。代码提交由事件 `resolved_runtime.train_code_commit` 标识。
- 数据集需符合 LeRobot v3 格式，至少包含 `meta/info.json`。训练输出包含配置、日志和 checkpoint；可选择配置 OSS 上传。

## 启动前准备

以下命令示例在训练宿主机执行，假定数据、运行时包和输出目录分别位于 `/data/noah/lerobot_root`、`/data/noah/act-runtime` 和 `/data/noah/act-outputs`。确保运行时缓存目录可写，且已准备：

```bash
mkdir -p /data/noah/act-outputs /data/noah/act-runtime-cache-v03
test -f /data/noah/lerobot_root/red-box-fixed-rate-v3/meta/info.json
test -f /data/noah/act-runtime/act-runtime.tar.gz
test -f /data/noah/act-runtime/act-runtime.tar.gz.sha256
```

## 验证任务配置

`dry_run` 检查数据集和解析后的训练命令，不占用 GPU：

```bash
docker run --rm \
  -e NEXUS_JOB_ID=act-dry-run-001 \
  -e NEXUS_OUTPUT_ROOT=/outputs \
  -v /data/noah/lerobot_root:/datasets:ro \
  -v /data/noah/act-outputs:/outputs \
  -v /data/noah/act-runtime:/runtime:ro \
  -v /data/noah/act-runtime-cache-v03:/runtime-cache \
  dobot-nexus-act:0.3.0 run-preset --preset act-bc \
  --params-json '{"dataset_path":"/datasets/red-box-fixed-rate-v3","dry_run":true}'
```

## 启动训练

下面运行 200 步单卡冒烟训练，并禁用 OSS 上传：

```bash
docker run --rm --gpus '"device=0"' \
  -e NEXUS_JOB_ID=act-smoke-001 \
  -e NEXUS_OUTPUT_ROOT=/outputs \
  -e NEXUS_OSS_DISABLE_UPLOAD=1 \
  -v /data/noah/lerobot_root:/datasets:ro \
  -v /data/noah/act-outputs:/outputs \
  -v /data/noah/act-runtime:/runtime:ro \
  -v /data/noah/act-runtime-cache-v03:/runtime-cache \
  dobot-nexus-act:0.3.0 run-preset --preset act-bc \
  --params-json '{"dataset_path":"/datasets/red-box-fixed-rate-v3","max_steps":200,"batch_size":32,"num_workers":0,"save_every":10000}'
```

若目标容器无法访问 GitHub，可在宿主机准备包含 `service` 分支的 bare 仓库（例如 `/data/noah/act-source.git`），并通过 `file:///source` 从本地克隆运行：

```bash
docker run --rm --gpus '"device=0"' \
  --entrypoint /bin/bash \
  -e HOME=/tmp \
  -e NEXUS_JOB_ID=act-smoke-local-001 \
  -e NEXUS_OUTPUT_ROOT=/outputs \
  -e NEXUS_OSS_DISABLE_UPLOAD=1 \
  -e ACT_GIT_URL=file:///source \
  -e ACT_PARAMS='{"dataset_path":"/datasets/red-box-fixed-rate-v3","max_steps":200,"batch_size":32,"num_workers":0,"save_every":10000}' \
  -v /data/noah/act-source.git:/source:ro \
  -v /data/noah/lerobot_root:/datasets:ro \
  -v /data/noah/act-outputs:/outputs \
  -v /data/noah/act-runtime:/runtime:ro \
  -v /data/noah/act-runtime-cache-v03:/runtime-cache \
  dobot-nexus-act:0.3.0 \
  -c 'git config --global --add safe.directory /source && exec /usr/local/bin/act-train-job run-preset --preset act-bc --params-json "$ACT_PARAMS"'
```

## 参数与结果

`--params-json` 支持 `dataset_path`、`batch_size`、`num_workers`、`max_steps`、`save_every`、`grad_accum_steps`、`lr`、`resume_from` 和 `dry_run`。`dataset_path` 必须是容器内可访问的数据集路径；`resume_from` 也必须指向容器内可访问的 checkpoint。首版仅支持单卡。

每次正式任务使用唯一的 `NEXUS_JOB_ID`；如果对应输出目录已存在，任务会报 `DUPLICATE_JOB_ID` 并停止，不会覆盖已有结果。任务输出写入 `<NEXUS_OUTPUT_ROOT>/job-<url-encoded-job-id>/`，包含实际配置 `config/act_bc.yaml`、训练日志 `train.log` 和 checkpoint `artifacts/run/checkpoints/step_*/model.pt`。成功时 stdout JSONL 中会出现 `job_done` 且 `status` 为 `success`。

若需上传到 OSS，去掉 `NEXUS_OSS_DISABLE_UPLOAD=1`，并注入 `NEXUS_OSS_ENDPOINT`、`NEXUS_OSS_BUCKET` 和对应的 AWS/MinIO 凭据。当前训练从零开始，不需要基础模型权重。
