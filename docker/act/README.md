# ACT BC 训练镜像：构建、交付与使用

镜像将平台 CLI 转为当前 ACT 训练代码的单卡训练任务。训练日志和状态通过 stdout JSONL 输出；非结构化诊断写 stderr。仅支持 `act-bc`，不包含 HTTP 服务或任务队列。

## 交付物和外部文件

镜像构建时需要以下两个源码目录；它们都被复制进镜像，远端训练机器无需保留源码：

| 本机路径                              | 用途                                    | 是否需要传到远端   |
| ------------------------------------- | --------------------------------------- | ------------------ |
| `/root/noah/dodotnexus/`              | 当前可运行的 ACT 训练实现               | 否，已包含在镜像中 |
| `/root/noah/dobot-nexus/`             | JSONL 服务适配层、ACT 模板和 Dockerfile | 否，已包含在镜像中 |
| `dobot-nexus-act_0.1.0.tar.gz`        | 导出的 Docker 镜像压缩包                | 是                 |
| `dobot-nexus-act_0.1.0.tar.gz.sha256` | 镜像压缩包校验和                        | 是                 |
| `/data/noah/lerobot_root/`（远端）    | 已存在的训练数据根目录                  | 否，不重复传输     |
| `/data/noah/act-outputs/`（远端）     | 任务输出目录                            | 在远端创建         |

Python、PyTorch CUDA 12.1、ACT 依赖和服务依赖通过 `conda-pack` 打成 `act-runtime.tar.gz`，Dockerfile 只负责校验、解包和执行 `conda-unpack`。这避免每次镜像构建重新从 PyPI/PyTorch 下载大 wheel，也把“本机已验证能训练”的运行时原样交付。

这里打包的是 Conda **环境**，不是整个宿主系统；镜像继续提供匹配的 Linux 用户态库、CUDA runtime 和容器入口。不要挂载或复制本机 Conda 的绝对路径到运行容器。

ACT 当前从零训练，镜像运行也不依赖基础模型权重。若之后使用 `resume_from` 续训 checkpoint，checkpoint 必须作为远端挂载路径提供。

## 打包 Python 运行时

在构建机器的已验证环境中执行一次。当前 `dobot-nexus` 环境已成功完成 ACT 的真实数据 2-step 训练，正是应被固化的运行时。打包前补齐生产服务所需的 `scipy` 与 `boto3`；`boto3` 用于启用 OSS 上传时的 S3/MinIO 客户端。

```bash
conda activate dobot-nexus
python -m pip install -r /root/noah/dobot-nexus/docker/act/runtime-requirements.txt

cd /root/noah
chmod +x dobot-nexus/docker/act/pack-runtime.sh
dobot-nexus/docker/act/pack-runtime.sh
```

脚本使用现有 `/root/noah/files/pert-runtime/pack-tools/bin/conda-pack`；如在另一台构建机打包，可先安装 `conda-pack`，然后传入其路径：

```bash
CONDA_PACK_BIN="$(command -v conda-pack)" \
ACT_CONDA_PREFIX="$CONDA_PREFIX" \
dobot-nexus/docker/act/pack-runtime.sh
```

产物固定在 `dobot-nexus/docker/act/runtime/`：

```text
act-runtime.tar.gz
act-runtime.tar.gz.sha256
```

它是构建镜像前的必要外部制品；不要提交到 Git。打包完成后可用以下命令做最小检查：

```bash
tar -tzf dobot-nexus/docker/act/runtime/act-runtime.tar.gz >/dev/null
sha256sum --check dobot-nexus/docker/act/runtime/act-runtime.tar.gz.sha256
```

## 构建镜像

当前 ACT 实现在相邻的 `dodotnexus/`，服务和模板在 `dobot-nexus/`。使用构建脚本创建仅含必要文件的临时 Docker context，不会向 Docker daemon 发送工作区内其他项目、数据或权重：

```bash
cd /root/noah
chmod +x dobot-nexus/docker/act/build.sh
dobot-nexus/docker/act/build.sh
```

需要自定义路径或标签时：

```bash
ACT_SOURCE_ROOT=/path/to/dodotnexus \
ACT_IMAGE=dobot-nexus-act:0.1.0 \
dobot-nexus/docker/act/build.sh
```

构建脚本默认要求 `dobot-nexus` 当前分支恰好为 `service`，否则拒绝构建；它不会自动切分支、拉取代码或修改工作区。需要显式切换后再执行：

```bash
git -C /root/noah/dobot-nexus switch service
```

容器运行时不含 Git，也不会从任何代码仓库拉取代码。构建时记录 `service` 与 ACT 训练仓库的分支/commit 到镜像 label，可在远端导入镜像后核对：

```bash
docker image inspect dobot-nexus-act:0.1.0 \
  --format '{{ index .Config.Labels "io.dobot.act.service.ref" }} {{ index .Config.Labels "io.dobot.act.service.commit" }}'
```

构建上下文只包含 ACT 源码、服务层和 `act-runtime.tar.gz`。运行时压缩包本身通常数 GB，这是构建所必需的唯一大文件；`lerobot_root/`、`weights/`、`Per_train/`、旧 checkpoint 与 Git 历史均不会进入镜像。

构建完成后，先在本机确认镜像与镜像内运行时：

```bash
docker image inspect dobot-nexus-act:dev --format '{{.Id}} {{.Size}}'
docker run --rm --entrypoint /opt/act-runtime/bin/python dobot-nexus-act:dev -c \
  'import torch, accelerate; print(torch.__version__, torch.version.cuda, accelerate.__version__)'
```

`docker build` 只下载基础 CUDA 镜像，不再下载 Python wheel。构建脚本创建的临时 context 会在 Docker build 结束后自动删除。

## 导出并传递到 `10.40.1.152`

在构建镜像的机器执行。这里固定版本标签，便于追溯和避免远端误用 `latest`：

```bash
cd /root/noah

docker tag dobot-nexus-act:dev dobot-nexus-act:0.1.0
docker save dobot-nexus-act:0.1.0 | gzip -1 > dobot-nexus-act_0.1.0.tar.gz
sha256sum dobot-nexus-act_0.1.0.tar.gz > dobot-nexus-act_0.1.0.tar.gz.sha256

scp dobot-nexus-act_0.1.0.tar.gz \
    dobot-nexus-act_0.1.0.tar.gz.sha256 \
    dobot@10.40.1.152:/data/noah/images/
```

首次传输前在远端创建接收目录：

```bash
ssh dobot@10.40.1.152 'mkdir -p /data/noah/images /data/noah/act-outputs'
```

远端验证压缩包并导入 Docker：

```bash
ssh dobot@10.40.1.152 '
  cd /data/noah/images &&
  sha256sum --check dobot-nexus-act_0.1.0.tar.gz.sha256 &&
  gzip -dc dobot-nexus-act_0.1.0.tar.gz | docker load &&
  docker image inspect dobot-nexus-act:0.1.0 --format "{{.Id}} {{.Size}}"
'
```

如果远端 Docker 需要 sudo，请将上述 `docker` 替换为 `sudo docker`；不要为了导入镜像而在 SSH 命令中暴露 OSS 密钥。

## 远端前置检查

在 `10.40.1.152` 上需要 Docker daemon、NVIDIA 驱动和 NVIDIA Container Toolkit。执行：

```bash
ssh dobot@10.40.1.152 '
  docker --version &&
  nvidia-smi &&
  docker run --rm --gpus all nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 nvidia-smi
'
```

确认数据集已具备所需结构；以下命令不会读取全部数据：

```bash
ssh dobot@10.40.1.152 '
  test -f /data/noah/lerobot_root/red-box-fixed-rate-v3/meta/info.json &&
  sed -n "1,20p" /data/noah/lerobot_root/red-box-fixed-rate-v3/meta/info.json
'
```

## 使用镜像

以下命令均在 `10.40.1.152` 执行。数据已在 `/data/noah/lerobot_root`，以只读卷挂载到容器 `/datasets`；输出写到 `/data/noah/act-outputs`。镜像中的 `gpu_ids:[0]` 表示容器可见 GPU 的第 0 张卡。

先验证平台协议而不占用 GPU：

```bash
docker run --rm \
  -e NEXUS_JOB_ID=act-dry-run-001 \
  -e NEXUS_DATASET_ROOT=/datasets \
  -e NEXUS_OUTPUT_ROOT=/outputs \
  -v /data/noah/lerobot_root:/datasets:ro \
  -v /data/noah/act-outputs:/outputs \
  dobot-nexus-act:0.1.0 run-preset --preset act-bc \
  --params-json '{"dataset_name":"red-box-fixed-rate-v3","dry_run":true}'
```

单卡 2-step 冒烟训练：

```bash
docker run --rm --gpus '"device=0"' \
  -e NEXUS_JOB_ID=act-smoke-001 \
  -e NEXUS_DATASET_ROOT=/datasets \
  -e NEXUS_OUTPUT_ROOT=/outputs \
  -e NEXUS_OSS_DISABLE_UPLOAD=1 \
  -v /data/noah/lerobot_root:/datasets:ro \
  -v /data/noah/act-outputs:/outputs \
  dobot-nexus-act:0.1.0 run-preset --preset act-bc \
  --params-json '{"dataset_name":"red-box-fixed-rate-v3","max_steps":2,"batch_size":2,"num_workers":0,"save_every":2,"gpu_ids":[0]}'
```

成功后检查 JSONL 中的 `job_done.status=success`，并确认产物：

```bash
find /data/noah/act-outputs -path '*/artifacts/run/checkpoints/*/model.pt' -type f -ls
```

允许的 JSON 字段为 `dataset_name`、`batch_size`、`num_workers`、`max_steps`、`save_every`、`grad_accum_steps`、`lr`、`gpu_ids`、`resume_from` 与 `dry_run`。数据集必须位于 `<NEXUS_DATASET_ROOT>/<dataset_name>/`，且含 `meta/info.json`。首版强制单张逻辑 GPU。

任务目录为 `<NEXUS_OUTPUT_ROOT>/job-<url-encoded-job-id>/`。其中 `config/act_bc.yaml` 是完整的实际训练配置，`train.log` 是训练输出，checkpoint 位于 `artifacts/run/checkpoints/step_*/model.pt`。

未设置 `NEXUS_OSS_DISABLE_UPLOAD=1` 时，需通过环境变量或 K8s Secret 注入 `NEXUS_OSS_ENDPOINT`、`NEXUS_OSS_BUCKET` 及相应 AWS/MinIO 凭据。上传对象路径为 `act/checkpoints/<job_id>/...` 和 `act/train_logs/<job_id>/train.log`。本地冒烟训练始终建议设置 `NEXUS_OSS_DISABLE_UPLOAD=1`。
