# SSH 多轮语音对话

SSH 不会自动转发本地麦克风和扬声器。默认由 Windows 客户端负责录音、本地 TTS 和播放；SSH 远端进程只负责 ASR 与 Agent，并返回识别文本和最终回答。本地 CosyVoice worker 在一个会话内只加载一次。

## 1. 服务器配置

确认 `agent/configs/model.yaml`、`memory.yaml` 和 `tts.yaml` 的路径正确。也可以用环境变量覆盖 TTS 路径：

```bash
export COSYVOICE_PYTHON=/opt/conda/envs/cosyvoice/bin/python
export COSYVOICE_REPO=/absolute/path/assignment_B/CosyVoice
export COSYVOICE_MODEL=/absolute/path/assignment_B/CosyVoice2-0.5B
export COSYVOICE_PROMPT_WAV=/absolute/path/assignment_B/CosyVoice/asset/zero_shot_prompt.wav
```

`agent/configs/tts.yaml` 中应启用：

```yaml
runtime:
  persistent_worker: false  # voice_chat_server overrides this to true for its session
  load_jit: false
  fp16: false
  disable_text_frontend: true  # offline server: do not download WeText from ModelScope
```

先在服务器做文本链路验证：

```bash
cd /absolute/path/assignment_B
python agent/code/b1_agent_runtime.py \
  --input agent/data/runtime_input_tts.json \
  --outdir agent/outputs/tts_smoke \
  --tools_config agent/configs/tools.yaml \
  --memory_config agent/configs/memory.yaml \
  --model_config agent/configs/model.yaml \
  --llm_mode prompt_json
```

## 2. Windows 客户端配置

PowerShell 中安装本地录音依赖（不需要安装服务器模型）：

```powershell
py -m pip install numpy sounddevice soundfile
ssh user@server "echo SSH_OK"
```

启动多轮语音对话：

```powershell
py .\agent\code\voice_chat_windows_client.py `
  --host user@server `
  --port 22 `
  --remote-root /absolute/path/assignment_B `
  --python /opt/conda/envs/agent/bin/python `
  --tts-mode local `
  --language zh
```

注意：`--python` 是远端 Agent 环境。默认会从本地 Conda `cosyvoice` 环境及项目根目录的 `CosyVoice2-0.5B` 加载 TTS；路径不同时使用 `--local-tts-python`、`--local-cosyvoice-repo` 和 `--local-tts-model` 指定。可用 `--tts-mode remote` 恢复远端 TTS，或用 `--tts-mode none` 仅显示文本。

## 3. 不使用本地麦克风的远端调试

协议服务也可以单独启动，每行接收一个 JSON 请求：

```bash
python agent/code/voice_chat_server.py \
  --template agent/data/runtime_input_audio.json \
  --language zh
```

请求可以传服务器上的音频文件：

```json
{"audio_path":"/absolute/path/assignment_B/agent/data/audio/test.wav","language":"zh"}
```

正式客户端使用 `audio_b64` 传输本地 WAV，因此无需为每轮音频单独执行 scp。
