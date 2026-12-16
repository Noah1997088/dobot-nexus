# ACT BC 镜像构建与交付

本文说明如何准备 ACT Python 运行时、构建镜像并交付到目标设备。镜像的训练运行指令见 [README.md](README.md)。

## 交付物

交付镜像、`act-runtime.tar.gz` 和校验和；目标侧另需数据、运行时缓存和输出目录。

Python、PyTorch、ACT 依赖和服务依赖通过 `conda-pack` 打成 `act-runtime.tar.gz`，作为独立制品交付。容器启动时校验压缩包，并在挂载的外部缓存中解压和执行 `conda-unpack`。环境包及解压结果都不打入镜像。

这里打包的是 Conda 环境，不是整个宿主系统；镜像继续提供匹配的 Linux 用户态库、CUDA runtime 和容器入口。不要挂载或复制本机 Conda 的绝对路径到运行容器。

当前 ACT 从零训练，不需要基础模型权重。若使用 `resume_from`，checkpoint 必须作为目标机可访问的路径提供。

## Python 运行时

可复用此前传到目标机 `/data/noah/act-runtime/` 的环境包，无需修改目标机的 Conda 环境。已验证环境包的 SHA-256 为 `d71d43e33ebb1b27e507aabee475d60251e654786a9be52712df26c1d30132a4`，目标机核对：

```bash
cd /data/noah/act-runtime
sha256sum --check act-runtime.tar.gz.sha256
sha256sum act-runtime.tar.gz
```

如果校验通过且哈希与上述值一致，可直接使用。这个环境包配合本镜像使用 `dodotnexus` 自带的 LeRobot v3 数据读取器，不要求安装 `lerobot` 包。启用 OSS 上传时，环境还需包含 `boto3`。

如需重新打包，在已有 `conda-pack` 的机器上指定经过验证的旧 ACT Conda 环境，输出到新的空目录：

```bash
ACT_CONDA_PREFIX=/path/to/verified-conda-env \
  docker/act/pack-runtime.sh /path/to/new-runtime-directory
```

若 `conda-pack` 不在 PATH 中，可额外设置 `CONDA_PACK_BIN`。脚本检查必要依赖且拒绝覆盖已有包，不修改原环境。

## 构建镜像

镜像只包含系统依赖和入口脚本，训练代码在容器启动时从 `service` 分支克隆。容器可通过 `ACT_GIT_URL`、`ACT_GIT_REF` 指定源码地址和分支；源码获取失败的排查及本地仓库启动方式见 [README.md](README.md)。

```bash
cd /root/noah
ACT_IMAGE=dobot-nexus-act:0.3.0 dobot-nexus/docker/act/build.sh
```

镜像构建需要访问 CUDA 基础镜像和系统软件源。构建完成后核对镜像 ID 和入口脚本：

```bash
docker image inspect dobot-nexus-act:0.3.0 --format '{{.Id}}'
docker run --rm --entrypoint cat dobot-nexus-act:0.3.0 /usr/local/bin/act-train-job
```

## 导出并传递到 `10.40.1.152`

在构建镜像的机器执行。首次传输前在远端创建接收目录：

```bash
ssh dobot@10.40.1.152 'mkdir -p /data/noah/images /data/noah/act-outputs /data/noah/act-runtime-cache-v03'
```

```bash
cd /root/noah

set -o pipefail
docker save dobot-nexus-act:0.3.0 | gzip -1 > dobot-nexus-act_0.3.0.tar.gz
sha256sum dobot-nexus-act_0.3.0.tar.gz > dobot-nexus-act_0.3.0.tar.gz.sha256

scp dobot-nexus-act_0.3.0.tar.gz \
    dobot-nexus-act_0.3.0.tar.gz.sha256 \
    dobot@10.40.1.152:/data/noah/images/
```

远端验证压缩包并导入 Docker：

```bash
ssh dobot@10.40.1.152 '
  cd /data/noah/images &&
  sha256sum --check dobot-nexus-act_0.3.0.tar.gz.sha256 &&
  gzip -dc dobot-nexus-act_0.3.0.tar.gz | docker load &&
  docker image inspect dobot-nexus-act:0.3.0 --format "{{.Id}} {{.Size}}"
'

ssh dobot@10.40.1.152 '
  cd /data/noah/act-runtime && sha256sum --check act-runtime.tar.gz.sha256
'
```

导入后确认目标端输出的镜像 ID 与构建端 `docker image inspect dobot-nexus-act:0.3.0 --format '{{.Id}}'` 一致。如果远端 Docker 需要 sudo，请将上述 `docker` 替换为 `sudo docker`。
