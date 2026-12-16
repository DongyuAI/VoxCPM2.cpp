# VoxCPM1.5 常驻服务 —— 外部调用完整方案

本目录提供一套**开箱即用**的方案：把 VoxCPM1.5（Q8_0）作为**常驻 HTTP 服务**加载一次，然后让本机或**别的电脑**通过 HTTP 调用它做语音合成。

- 常驻 = 服务进程启动时把模型一次性加载进显存，之后所有请求复用同一个模型实例，**不再每次重新加载**（省掉 CLI 每次约 3.5 秒的模型上传 + graph 构建开销）。
- 外部调用 = 纯 HTTP（OpenAI 兼容风格），客户端只用 Python 标准库，无需装任何 pip 包。
- 模型代号：`voxcpm-1.5`（Q8_0 + AudioVAE-F16，983.7 MiB）。

---

## 0. 目录内容

| 文件 | 作用 |
|---|---|
| `README.md` | 本文档 |
| `download_model.ps1` | 一键下载模型（断点续传 + 完整性校验） |
| `start_server.ps1` | 一键启动常驻服务（自动定位 exe/模型，参数已调好） |
| `voxcpm_client.py` | 外部调用客户端（健康检查/注册音色/合成/增删音色） |
| `demo.ps1` | 端到端演示：等服务→注册音色→合成 |

模型、音色库、编译产物都**不在本目录**，由脚本按相对路径在仓库内定位/创建。

---

## 1. 在别的电脑上从零开始（clone 即用）

### 前置条件
- Windows 10/11 x64；Python 3.8+（只用标准库）；`curl.exe`（Win10 1803+ 自带）。
- 有 NVIDIA 显卡装 CUDA 12.6（走 CUDA 后端）；没显卡可用 `-Backend cpu`。
- 磁盘留出约 1 GB（模型）+ 编译空间。

### 步骤 1：clone 仓库
```bash
git clone https://github.com/DongyuAI/VoxCPM2.cpp.git
cd VoxCPM2.cpp
```

### 步骤 2：编译出 voxcpm-server.exe（或用已编好的）
服务本体是 C++ 程序，需要先编译。仓库根目录有编译脚本 `_build_cuda.ps1`（CUDA）等：

```powershell
# 在仓库根目录（VoxCPM.cpp 仓根）执行，CUDA sm_61 示例；按你的显卡改架构
.\build_windows.ps1   # 若上游提供；否则用 CMake，见 §5
```

编译产物应出现在 `build-cuda3\examples\voxcpm-server.exe`（`start_server.ps1` 会自动探测多个 build 目录）。

> 如果你拿到的仓库里已经有编好的 `voxcpm-server.exe`，跳过编译。

### 步骤 3：下载模型
```powershell
cd voice_service
.\download_model.ps1
```
默认从 hf-mirror 下载到 `..\models\quantized\voxcpm1.5-q8_0-audiovae-f16.gguf`，断点续传，校验大小（1,031,444,192 字节）和 GGUF 魔数。换源：
```powershell
.\download_model.ps1 -Url "https://huggingface.co/bluryar/VoxCPM-GGUF/resolve/main/voxcpm1.5-q8_0-audiovae-f16.gguf"
```

### 步骤 4：启动常驻服务（终端 A，保持运行）
```powershell
.\start_server.ps1 -Backend cuda
```
看到 `Listening on http://127.0.0.1:8080` 即开始服务。**注意**：模型加载在 `Listening` 之前完成，所以看到这行就代表模型已常驻。Ctrl+C 停止。

无显卡：
```powershell
.\start_server.ps1 -Backend cpu -Threads 4
```

### 步骤 5：外部调用（终端 B）
```powershell
# 端到端一键演示
.\demo.ps1

# 或手动调用客户端
python voxcpm_client.py wait                             # 等服务就绪
python voxcpm_client.py register --voice taiyi --text "对，这就是我，万人敬仰的太乙真人。" --audio ..\examples\tai_yi_xian_ren.wav
python voxcpm_client.py synthesize --text "你好，欢迎使用语音合成" --voice taiyi --out out.wav
```

到这里，别的电脑 clone → 编译 → 下模型 → 起服务 → 调用，全链路打通。

---

## 2. 为什么这样设计（关键参数说明）

`start_server.ps1` 已经把这些参数固定好，理解它们有助于排错：

| 参数 | 值 | 原因 |
|---|---|---|
| `--model-path` | `models\quantized\voxcpm1.5-q8_0-audiovae-f16.gguf` | 1.5 的 Q8_0 + AudioVAE-F16，质量推荐档 |
| `--model-name` | `voxcpm-1.5` | 客户端请求体 `model` 字段必须与之相同，否则 400 |
| `--inference-timesteps` | `6` | **6 步是质量底线**，禁止下调（5 步实测不可用） |
| `--max-decode-steps` | `688` | 覆盖服务端默认 `service_cap=128`。不设这个，100 字会在 128 帧被截断成乱码 |
| `--voice-dir` | `voice_service\voices` | 音色库目录，注册的音色落在这里，进程内缓存复用 |
| `--backend` | `auto/cuda/cpu` | `auto` 自动选；无显卡用 `cpu` |
| `--api-key` / `--disable-auth` | 默认 disable | 内网可不开鉴权；公网务必设 `--api-key` |

**常驻的本质**：源码 `voxcpm_server.cpp` 中，`core.load()` 在 `server.listen()` 之前只调用一次；所有 `/v1/audio/speech` 请求共用同一个 `core`。所以模型、CUDA graph、音色 latent 都常驻，请求间零重载。

---

## 3. HTTP API 契约（自己写客户端时参考）

Base URL 默认 `http://127.0.0.1:8080`。除 `/healthz` 外都需要鉴权（若服务开了 api-key，加 `Authorization: Bearer <key>`）。

### 3.1 `GET /healthz`
无需鉴权。返回 `{"status":"ok"}`。**返回 ok 即代表模型已加载完成**（因为 listen 在 load 之后）。可用于就绪探针。

### 3.2 `POST /v1/voices`（注册音色，multipart/form-data）
| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | form 文本 | 音色 id，只允许字母/数字/`-`/`_`/`.`，如 `taiyi` |
| `text` | form 文本 | 参考音频的**逐字**文本 |
| `audio` | form 文件 | 参考音频（wav 等，服务端解码） |

成功 201，返回音色元数据 JSON。同名已存在返回 409 `voice_exists`。

### 3.3 `GET /v1/voices/{id}` / `DELETE /v1/voices/{id}`
查询 / 删除音色。404 `voice_not_found`。

### 3.4 `POST /v1/audio/speech`（合成，JSON）
请求体：
```json
{
  "model": "voxcpm-1.5",
  "input": "要合成的文本，1~4096 字符",
  "voice": "taiyi",
  "response_format": "wav",
  "stream_format": "audio",
  "speed": 1.0,
  "max-attempts": 1
}
```
| 字段 | 必填 | 说明 |
|---|---|---|
| `model` | 是 | 必须等于服务端 `--model-name` |
| `input` | 是 | 文本 1~4096 字符 |
| `voice` | 是 | 字符串（音色 id）或 `{"id":"..."}` 对象 |
| `response_format` | 否 | `wav`/`flac`/`pcm` 内建；`mp3`/`opus` 需服务端启用且系统有 ffmpeg。默认 `mp3` |
| `stream_format` | 否 | `audio`（一次性返回音频，默认）或 `sse`（流式） |
| `speed` | 否 | 0.25~4.0，事后重采样，**不改模型计算量/生成帧数** |
| `max-attempts` | 否 | 默认 1；`sse` 模式只能为 1 |

响应：
- `stream_format=audio`：二进制音频，Content-Type 对应格式（如 `audio/wav`）。**本方案默认用 wav，避免 ffmpeg 依赖**。
- `stream_format=sse`：`text/event-stream`，`event: audio.delta`（data 为 base64 音频块）+ `event: audio.completed`。

错误：JSON `{"error":{"message":...,"type":...,"code":...}}`，常见 400（参数错/音色不存在）、401（鉴权失败）、503（合成队列满）。

### 3.5 curl 示例（不依赖 Python）
```bash
# 健康检查
curl http://127.0.0.1:8080/healthz

# 注册音色
curl -X POST http://127.0.0.1:8080/v1/voices \
  -F id=taiyi -F text="对，这就是我，万人敬仰的太乙真人。" \
  -F audio=@examples/tai_yi_xian_ren.wav

# 合成（wav）
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"voxcpm-1.5","input":"你好，欢迎使用语音合成","voice":"taiyi","response_format":"wav"}' \
  -o out.wav
```

---

## 4. 客户端命令参考（voxcpm_client.py）

```
python voxcpm_client.py [--url URL] [--model NAME] [--api-key KEY] <cmd> ...

cmd:
  health                          健康检查
  wait                            等服务就绪（模型加载完成）
  register   --voice ID --text T --audio WAV     注册音色
  get-voice  --voice ID                          查询音色
  delete-voice --voice ID                        删除音色
  synthesize --text T --voice ID --out F
             [--format wav|flac|pcm|mp3|opus]
             [--speed 1.0] [--stream audio|sse] [--max-attempts 1]
```
`--api-key` 也可用环境变量 `VOXCPM_API_KEY` 提供。

---

## 5. 编译服务本体（CMake，通用）

若仓库没有现成编译脚本，用 CMake（VS2022 BuildTools + CUDA 12.6）：

```powershell
cmake -S . -B build-cuda3 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES=61-real   # 按显卡改：Pascal=61, Turing=75, Ampere=86, Ada=89
cmake --build build-cuda3 --target voxcpm-server -j 6
```
> 编译规则：默认 `-j6`，死锁降 `-j3`，严禁 `-j1`。缓存请放非系统盘。

产物：`build-cuda3\examples\voxcpm-server.exe`。`61-real` 是 GTX 1070 的原生 sm_61；别的电脑按实际显卡改架构号，或去掉该项让 CMake 自动探测。

格式支持开关（默认 ON）：`VOXCPM_ENABLE_MP3`、`VOXCPM_ENABLE_OPUS`。若系统无 ffmpeg，Opus 会自动关闭；MP3/OPUS 走 ffmpeg 回退，wav/flac/pcm 纯内建。

---

## 6. 质量与性能注记

- 全程锁 **6 步 / Q8_0 / 不改数值**，与实测报告一致。
- 1.5 固有语速、RTF、显存等实测数据见 `..\docs\VoxCPM双版本最新测试报告.md`（三代对比更新中）。
- `speed` 参数是事后线性重采样，只改播放时长，不反映真实算力，公平对比请用默认 1.0。

## 7. 故障排查

| 现象 | 原因 / 解决 |
|---|---|
| 连不上 8080 | 服务没起，或 `--host` 只绑了 127.0.0.1；远程访问要 `-HostAddr 0.0.0.0` |
| 400 model 不匹配 | 客户端 `--model` 与服务端 `--model-name` 不一致 |
| 合成结果是乱码/被截断 | 没设 `--max-decode-steps 688`，触发 `service_cap=128` |
| 400 voice_not_found | 音色没注册，先 `register` |
| mp3/opus 返回 501 | 服务端没编对应编码器或系统无 ffmpeg，改用 `--format wav` |
| 401 | 服务开了 api-key，客户端要传 `--api-key` 或设 `VOXCPM_API_KEY` |
| 服务启动就退出 | 看报错：模型路径不对 / backend 不支持 / 显存不足（改 `-Backend cpu`） |
