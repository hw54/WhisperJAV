# WhisperJAV 解耦批处理管线指南（跨平台 Dual-ASR + 独立翻译守护进程）

本文档说明如何在一台或多台机器（Linux + AMD ROCm / Windows + NVIDIA CUDA / CPU）上并行运行 **Dual-ASR 批处理** 与 **独立翻译批处理**，并通过本地缓存池 + 夜间静音窗 + 飞书心跳实现全自动无人值守运行。

---

## 1. 架构总览

整条管线已彻底解耦为两个独立进程，通过原目录的日文双 Schema 产物衔接：

```
NAS 影片目录 (.mp4 + .nfo)
   │
   ▼  [进程 1：whisperjav-asr-batch（GPU，可多机按目录并行）]
   │  1. 白天批量抽音至本地缓存池（23:00–09:00 夜间静音期零访问 NAS）
   │  2. Pass 1: anime-whisper（全片初稿）
   │  3. Stage 1B: kotoba-whisper-v2.0（仅补扫非喘息对话窗，跳过 ~60% 静音/喘息）
   │  4. 批量写回 NAS 原目录：`<stem>.ja.pass1.srt` + `<stem>.dual_asr.json`
   │  5. 飞书推送 `[WhisperJAV ASR]` 心跳（不报 token/费用）
   │
   ▼  [进程 2：whisperjav-translate-batch（纯云端/CPU，单机常驻守护）]
      1. 白天（及睡前 15 分钟）一次性拉取 NAS 轻量产物（.dual_asr.json / .ja.pass1.srt / .nfo）
      2. 夜间静音期零读写 NAS，本地逐部调用 `agy`（无工具自定义 agent，无 `--json-schema` 2× 税）
      3. 触及官方 `agy usage` 5 小时/周限额时自动退避休眠至重置时间后自动断点续翻
      4. 白天每满 30 部（或某目录翻完 / 09:00 出静音期）批量写回 `.ja.pass1.chinese.srt` + `.agy_meta.json`
      5. 若发现 `.dual_asr.json` 且无 `.agy_meta.json`，自动升级覆盖旧 DeepSeek 字幕并保留 `.deepseek.bak`
      6. 飞书推送 `[WhisperJAV 翻译]` 心跳（拉取/写回/每30部/目录完成/静音/限额暂停与恢复）
```

---

## 2. 环境安装（任意平台）

在已安装 PyTorch（CUDA 或 ROCm）的 Python 环境中拉取仓库并可编辑安装（会自动注册 `whisperjav-asr-batch` 和 `whisperjav-translate-batch` 命令）：

```bash
git pull origin main
pip install -e . --no-deps --no-build-isolation

# 验证入口
whisperjav-asr-batch --help
whisperjav-translate-batch --help
```

### 跨平台硬件适配层（`whisperjav/batch/hardware.py`）

公共调度与 Dual-ASR 代码不包含任何平台/显卡厂商硬编码，全部通过 `--device-profile` 隔离在适配层：

| `--device-profile` | 适用平台 | 行为说明 |
|---|---|---|
| `auto`（默认） | 全部 | 自动探测：Linux `/dev/kfd` → `amd-rocm`；`nvidia-smi`/`CUDA_VISIBLE_DEVICES` → `cuda`；否则 `cpu` |
| `cuda` | Windows / Linux + NVIDIA | **零 AMD/ROCm 环境变量**；Stage 1B `kotoba` 使用原生 `sdpa` 注意力 |
| `amd-rocm` | Linux + AMD ROCm (780M 等) | 自动设置 `HSA_OVERRIDE_GFX_VERSION=11.0.0`、MIGraphX 缓存、`render` 组与 `AMD_SERIALIZE_KERNEL=3` 重试；Stage 1B 使用 `eager` 注意力 |
| `cpu` | 无独显环境 | 纯 CPU 回退 |

---

## 3. 启动 Dual-ASR 批处理（支持多机并行）

### 3.1 Linux + AMD ROCm（本机示例）

```bash
PYTHONUNBUFFERED=1 whisperjav-asr-batch \
  --device-profile auto \
  --dual-asr \
  --stream \
  --quiet-window 23:00-09:00 \
  --stage-hi-hours 300 \
  --stage-lo-hours 150 \
  --heartbeat-every-videos 10 \
  --duration-catalog ~/.cache/whisperjav_staging/duration_catalog.json \
  --on-event-hook "python scripts/notify_feishu_actress.py" \
  "/mnt/AdultArchive/AV/演员A" "/mnt/AdultArchive/AV/演员B"
```

### 3.2 Windows + NVIDIA CUDA（另一台机器并行示例）

```powershell
whisperjav-asr-batch `
  --device-profile cuda `
  --dual-asr `
  --stream `
  --quiet-window 23:00-09:00 `
  --stage-hi-hours 300 `
  --stage-lo-hours 150 `
  --heartbeat-every-videos 10 `
  --on-event-hook "python -m whisperjav.batch.feishu_hook" `
  "Z:\AV\葵つかさ" "Z:\AV\初川みなみ" "Z:\AV\つぼみ"
```

> **多机并行注意事项**：
> 1. **按女优目录分片、严禁多机分配同一目录**（避免重复抽音与并发写回同一路径）。当前全库待处理统计与本机已占用的 33 位目录清单已同步保存在 NAS 根目录 `AV/av_subtitle_targets.md`。
> 2. 每台机器本地缓存目录（默认 `~/.cache/whisperjav_staging`，Windows 为 `%USERPROFILE%\.cache\whisperjav_staging`）各自独立，互不干扰。
> 3. 进程支持随时中断重启，已完成影片通过本地 `manifest.json` 与 NAS 已写回文件自动跳过。

### 3.3 Dual-ASR 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--device-profile` | `auto` | 硬件适配层：`auto` / `amd-rocm` / `cuda` / `cpu` |
| `--dual-asr` / `--no-dual-asr` | 开启 | Stage 1B `kotoba-whisper-v2.0` 对话窗交叉校验 |
| `--quiet-window` | 无 | 夜间静音窗（如 `23:00-09:00`），期间完全不读写 NAS |
| `--stage-hi-hours` / `--stage-lo-hours` | `300` / `150` | 本地音频缓存高/低水位（小时），触及低水位才唤醒 NAS 批量补拉 |
| `--heartbeat-every-videos` | `10` | 每新完成 N 部发一次飞书阶段心跳（`0` 关闭） |
| `--on-event-hook` | 无 | 接收 JSON 心跳的命令（`python -m whisperjav.batch.feishu_hook` 或 `python scripts/notify_feishu_actress.py`） |

---

## 4. 启动独立翻译批处理守护进程

翻译守护进程为纯云端调用本地 `agy` CLI（零 GPU 占用，可与 Dual-ASR 同机并发运行）。

### 4.1 常驻守护模式（推荐，自动接力 ASR 产出）

```bash
PYTHONUNBUFFERED=1 whisperjav-translate-batch \
  --model gemini-4-neon-low \
  --effort low \
  --batch-size 60 \
  --quiet-window 23:00-09:00 \
  --writeback-batch-size 30 \
  --heartbeat-every-videos 30 \
  --min-five-hour-pct 5 \
  --min-weekly-pct 5 \
  --on-event-hook "python -m whisperjav.batch.feishu_hook" \
  "/mnt/AdultArchive/AV/椎名心春" "/mnt/AdultArchive/AV/宮下玲奈" ...
```

### 4.2 一次性单轮清库或单片测试

```bash
# 单轮拉取、翻译、写回后自动退出
whisperjav-translate-batch --once --model gemini-4-neon-low --batch-size 60 "/mnt/AdultArchive/AV/椎名心春"

# 单片/目录直翻（输出到临时目录，不覆盖 NAS 原字幕）
python -m whisperjav.batch.agy_translate \
  "/mnt/AdultArchive/AV/天神羽衣/2026/START-618/4K/4K688.com@1start00618_4Ks.ja.pass1.srt" \
  --model gemini-4-neon-low --effort low --batch-size 60 \
  --out-dir /tmp/tx_preview --overwrite
```

### 4.3 翻译守护进程关键参数与机制

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` / `--effort` | `gemini-4-neon-low` / `low` | 自动对齐模型后缀与 effort；内部使用临时零工具自定义 agent（`tools: []`），裁掉 ~7,100 token/轮工具底座 |
| `--batch-size` | `60` | 每轮翻译句数（推荐 `60` 平衡质量与缓存命中；极速省额可用 `110`） |
| `--workers` | `12` | 并行 `agy` 翻译并发数（瓶颈在远端推理耗时而非本机算力，默认 `12`，可按需设 `10–20`；内置共享限额缓存与瞬时 429 退避，主线程统一管理断点与 NAS 批量写回） |
| `--dual-asr-only` / `--no-dual-asr-only` | 关闭 | 仅拉取并翻译存在 `.dual_asr.json` 的影片（全库跑 `AV/` 根目录时必开，避免误翻旧版单 ASR） |
| `--upgrade-deepseek` / `--no-upgrade-deepseek` | 开启 | 存在 `.dual_asr.json` 且无 `.agy_meta.json` 时，自动重翻覆盖旧 DeepSeek 字幕并保留 `.deepseek.bak` |
| `--write-summary` / `--no-write-summary` | 开启 | 尾轮顺手生成面向 RAG 的极简纯文本 `<片名>.summary.txt`（剧情总览 + 检索要素 + 精准分场时间轴，零额外轮次） |
| `--update-nfo` / `--no-update-nfo` | 开启 | 白天写回 NAS 时同步幂等追加到 `<片名>.nfo` 的 `<plot>` 末尾（保留原简介，夜间静音窗内零触碰 NAS） |
| `--quiet-window` | `23:00-09:00` | 睡前 15 分钟一次性拉完待翻轻量文件，夜间 0 读写 NAS 本地续翻，09:00 自动批量写回（传 `""` 关闭） |
| `--writeback-batch-size` | `30` | 白天每攒满 N 部（或某女优整目录翻完）批量写回 NAS 一次 |
| `--heartbeat-every-videos` | `30` | 每翻完 N 部推送一次 `[WhisperJAV 翻译]` 飞书阶段进度 |
| `--min-five-hour-pct` / `--min-weekly-pct` | `5` / `5` | 触及 `agy usage` 限额阈值或 429 时先写回白天已完成批次，推送暂停通知，休眠至官方重置时间 +2 分钟后自动复查并断点续翻 |
| `--nas-poll-interval` | `1800` | 白天空闲时每隔 N 秒扫描一次 NAS 新写回的 ASR 产物 |

### 4.4 实测档位参考（324 句完整影片 `START-618`，零工具自定义 Agent）

| 档位 | 命令参数 | 耗时 | 思考 token | 名义刊例价参考 | 官方 5h 额度 | 适用场景 |
|---|---|---:|---:|---:|---:|---|
| **旗舰默认（推荐）** | `--model gemini-4-neon-low --batch-size 60 --effort low` | `~148s` | `~4.2k` | `~¥0.95/部` | `~0.4–0.6%/部` | 综合画质最高（盲评 `8.50` 压过旧 V1 的 `8.10` 且降费 71%） |
| **高速省额档** | `--model gemini-4-neon-low --batch-size 110 --effort low` | `~95s` | `~2.0k` | `~¥0.63/部` | `~0.3%/部` | 大批量快速清库（降费 81%，质量接近旗舰档） |
| **零思考省流档** | `--model gemini-4-carbon-low --batch-size 60 --effort low` | `~132s` | `0` | `~¥0.83/部` | `~0.3–0.4%/部` | 已有 Dual-ASR 兜底、追求零思考稳定耗时 |

---

## 5. 飞书通知配置

飞书通知复用 `whisperjav/batch/feishu_hook.py`，跨平台直接传 `--on-event-hook "python -m whisperjav.batch.feishu_hook"` 即可。

凭据通过环境变量或 `~/.config/slopemax/s3-daily.env`（可用 `FEISHU_ENV_FILE` 指定路径）提供：

```bash
FEISHU_APP_ID=...
FEISHU_APP_SECRET=...
FEISHU_RECEIVE_ID=...        # oc_... (群聊) / ou_... (个人 open_id)
FEISHU_RECEIVE_ID_TYPE=...   # 可省略，自动按前缀推断
```

推送事件一览：
- **ASR 进程（`[WhisperJAV ASR]`，无 token/费用）**：拉取开始/完成、进入夜间静音、每 N 部阶段进度、女优双 ASR 日文回写完成。
- **翻译进程（`[WhisperJAV 翻译]`，含官方 5h/周额度与名义刊例价参考）**：NAS 批次读取完成、每 30 部阶段进度、批次写回 NAS 完成、女优中文字幕写回完成、夜间静音暂停/恢复、5h/周限额暂停与自动恢复。
