# ACT BC 训练镜像：构建、交付与使用

镜像将平台 CLI 转为当前 ACT 训练代码的单卡训练任务。训练日志和状态通过 stdout JSONL 输出；非结构化诊断写 stderr。仅支持 `act-bc`，不包含 HTTP 服务或任务队列。

## 交付物和外部文件

容器每次启动会从 `https://github.com/Noah1997088/dobot-nexus.git` 的 `service` 分支克隆代码，并运行仓库内 `dodotnexus/scripts/train.py`。可通过 `ACT_GIT_URL`、`ACT_GIT_REF` 覆盖；目标容器须能访问仓库，代码改动须先推送到远端。任务事件的 `resolved_runtime.train_code_commit` 记录实际运行的提交。

交付镜像、`act-runtime.tar.gz` 和校验和；目标侧另需数据、运行时缓存和输出目录。

Python、PyTorch、ACT 依赖和服务依赖通过 `conda-pack` 打成 `act-runtime.tar.gz`，作为独立制品交付。容器启动时校验压缩包，并在挂载的外部缓存中解压和执行 `conda-unpack`。环境包及解压结果都不打入镜像。

这里打包的是 Conda **环境**，不是整个宿主系统；镜像继续提供匹配的 Linux 用户态库、CUDA runtime 和容器入口。不要挂载或复制本机 Conda 的绝对路径到运行容器。

当前 ACT 从零训练，不需要基础模型权重。若使用 `resume_from`，checkpoint 必须作为远端挂载路径提供。

## Python 运行时

可复用此前传到目标机 `/data/noah/act-runtime/` 的环境包，无需修改目标机的 Conda 环境。此前开发机打包的环境包 SHA-256 为 `d71d43e33ebb1b27e507aabee475d60251e654786a9be52712df26c1d30132a4`，目标机核对：

```bash
cd /data/noah/act-runtime
sha256sum --check act-runtime.tar.gz.sha256
sha256sum act-runtime.tar.gz
```

如果校验通过且哈希与上述值一致，可直接使用。这个环境包配合本镜像使用 `dodotnexus` 自带的 LeRobot v3 数据读取器，不要求安装 `lerobot` 包。启用 OSS 上传时，环境还需包含 `boto3`。

如确实需要重新打包，在已有 `conda-pack` 的机器上指定经过验证的旧 ACT Conda 环境，输出到新的空目录：

```bash
ACT_CONDA_PREFIX=/path/to/verified-conda-env \
  docker/act/pack-runtime.sh /path/to/new-runtime-directory
```

若 `conda-pack` 不在 PATH 中，可额外设置 `CONDA_PACK_BIN`。脚本检查必要依赖且拒绝覆盖已有包，不修改原环境。

## 构建镜像

镜像只包含系统依赖和入口脚本，训练代码在每次启动时克隆。

```bash
cd /root/noah
dobot-nexus/docker/act/build.sh
```

通过 `ACT_IMAGE=dobot-nexus-act:0.1.0` 可设置镜像标签。镜像构建需要访问 CUDA 基础镜像和系统软件源。

## 导出并传递到 `10.40.1.152`

在构建镜像的机器执行。这里固定版本标签，便于追溯和避免远端误用 `latest`：

首次传输前在远端创建接收目录：

```bash
ssh dobot@10.40.1.152 'mkdir -p /data/noah/images /data/noah/act-outputs /data/noah/act-runtime-cache'
```

```bash
cd /root/noah

docker tag dobot-nexus-act:dev dobot-nexus-act:0.1.0
docker save dobot-nexus-act:0.1.0 | gzip -1 > dobot-nexus-act_0.1.0.tar.gz
sha256sum dobot-nexus-act_0.1.0.tar.gz > dobot-nexus-act_0.1.0.tar.gz.sha256

scp dobot-nexus-act_0.1.0.tar.gz \
    dobot-nexus-act_0.1.0.tar.gz.sha256 \
    dobot@10.40.1.152:/data/noah/images/

```

远端验证压缩包并导入 Docker：

```bash
ssh dobot@10.40.1.152 '
  cd /data/noah/images &&
  sha256sum --check dobot-nexus-act_0.1.0.tar.gz.sha256 &&
  gzip -dc dobot-nexus-act_0.1.0.tar.gz | docker load &&
  docker image inspect dobot-nexus-act:0.1.0 --format "{{.Id}} {{.Size}}"
'

ssh dobot@10.40.1.152 '
  cd /data/noah/act-runtime && sha256sum --check act-runtime.tar.gz.sha256
'
```

如果远端 Docker 需要 sudo，请将上述 `docker` 替换为 `sudo docker`；不要为了导入镜像而在 SSH 命令中暴露 OSS 密钥。

## 远端前置检查

在 `10.40.1.152` 上需要 Docker daemon、NVIDIA 驱动和 NVIDIA Container Toolkit。执行：

```bash
ssh dobot@10.40.1.152 '
  docker --version &&
  nvidia-smi
'
```

只安装 NVIDIA 驱动不够，Docker 还需要 `nvidia-container-toolkit` 注册 `nvidia` runtime；缺失时 `--gpus` 会报 `could not select device driver "" with capabilities: [[gpu]]`。继续确认：

```bash
ssh dobot@10.40.1.152 '
  nvidia-ctk --version &&
  docker info --format "{{json .Runtimes}}"
'
```

如果 `nvidia-ctk` 不存在，或 `Runtimes` 中没有 `nvidia`，在远端用 root 安装并注册：

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

`systemctl restart docker` 会停止当前正在运行的容器。安装后重新执行 `docker run --rm --gpus all --entrypoint nvidia-smi dobot-nexus-act:0.1.0` 验证；若远端无法直连 `nvidia.github.io`，先为 apt 配置代理或改用内网镜像。

确认数据集已具备所需结构；以下命令不会读取全部数据：

```bash
ssh dobot@10.40.1.152 '
  test -f /data/noah/lerobot_root/red-box-fixed-rate-v3/meta/info.json &&
  sed -n "1,20p" /data/noah/lerobot_root/red-box-fixed-rate-v3/meta/info.json
'
```

## 使用镜像

以下命令均在 `10.40.1.152` 执行。数据已在 `/data/noah/lerobot_root`，以只读卷挂载到容器 `/datasets`；输出写到 `/data/noah/act-outputs`。Docker 的 `--gpus` 选择宿主机 GPU；K8s 使用 `nvidia.com/gpu` 分配。容器使用分配到的 GPU，任务参数无需指定 GPU 编号。

运行时包以只读方式挂载到 `/runtime`，解压缓存挂载到 `/runtime-cache`；首次启动会校验、解压和修正 Conda 环境，之后相同校验和的包复用缓存。缓存路径在所有任务中必须保持为容器内的 `/runtime-cache`，因为 `conda-unpack` 会固定解压路径。容器用户须能读运行时包并写缓存和输出目录。

若相同校验和的缓存因早前启动失败而不完整，使用一个新的空缓存目录；确认没有任务使用旧缓存后再处理它。

先验证平台协议而不占用 GPU：

```bash
docker run --rm \
  -e NEXUS_JOB_ID=act-dry-run-001 \
  -e NEXUS_OUTPUT_ROOT=/outputs \
  -v /data/noah/lerobot_root:/datasets:ro \
  -v /data/noah/act-outputs:/outputs \
  -v /data/noah/act-runtime:/runtime:ro \
  -v /data/noah/act-runtime-cache:/runtime-cache \
  dobot-nexus-act:0.1.0 run-preset --preset act-bc \
  --params-json '{"dataset_path":"/datasets/red-box-fixed-rate-v3","dry_run":true}'
```

单卡 2-step 冒烟训练：

```bash
docker run --rm --gpus '"device=0"' \
  -e NEXUS_JOB_ID=act-smoke-001 \
  -e NEXUS_OUTPUT_ROOT=/outputs \
  -e NEXUS_OSS_DISABLE_UPLOAD=1 \
  -v /data/noah/lerobot_root:/datasets:ro \
  -v /data/noah/act-outputs:/outputs \
  -v /data/noah/act-runtime:/runtime:ro \
  -v /data/noah/act-runtime-cache:/runtime-cache \
  dobot-nexus-act:0.1.0 run-preset --preset act-bc \
  --params-json '{"dataset_path":"/datasets/red-box-fixed-rate-v3","max_steps":2,"batch_size":2,"num_workers":0,"save_every":2}'
```

成功后检查 JSONL 中的 `job_done.status=success`，并确认产物：

```bash
find /data/noah/act-outputs -path '*/artifacts/run/checkpoints/*/model.pt' -type f -ls
```

允许的 JSON 字段为 `dataset_path`、`batch_size`、`num_workers`、`max_steps`、`save_every`、`grad_accum_steps`、`lr`、`resume_from` 与 `dry_run`。`dataset_path` 是容器内可访问的数据集绝对路径，目录中须含 `meta/info.json`；宿主机路径须通过卷挂载到容器对应路径。首版训练使用单张 GPU；请只分配一张。

任务目录为 `<NEXUS_OUTPUT_ROOT>/job-<url-encoded-job-id>/`。其中 `config/act_bc.yaml` 是完整的实际训练配置，`train.log` 是训练输出，checkpoint 位于 `artifacts/run/checkpoints/step_*/model.pt`。该训练入口不生成 Schema v2 Artifact。

未设置 `NEXUS_OSS_DISABLE_UPLOAD=1` 时，需通过环境变量或 K8s Secret 注入 `NEXUS_OSS_ENDPOINT`、`NEXUS_OSS_BUCKET` 及相应 AWS/MinIO 凭据。上传对象路径为 `act/checkpoints/<job_id>/...` 和 `act/train_logs/<job_id>/train.log`。本地冒烟训练始终建议设置 `NEXUS_OSS_DISABLE_UPLOAD=1`。
