# Protobuf数据协议详细编码解码与ONNX应用文档（TCN电吉他效果器）

## 1. 文档目标

本文档面向 `Dry -> Wet` 电吉他效果器推理链路，给出一份可直接用于工程实现的协议规范，重点覆盖：

- Protobuf 协议设计（请求/响应/流式分帧）
- Protobuf 二进制编码与解码机制（含逐字节示例）
- TAG（字段号）与 Key（字段号+Wire Type）详细对照表
- ONNX 在该项目中的导出、部署和推理应用

---

## 2. 协议使用场景

建议在以下链路中使用 Protobuf：

1. 客户端采集 `Dry` 音频分帧后打包为 Protobuf 消息。
2. 服务端解码消息，送入 ONNX Runtime 执行推理。
3. 服务端将 `Wet` 音频和状态信息编码为 Protobuf 返回。

典型收益：

- 二进制体积小，传输开销低
- 字段可演进，兼容性好
- 跨语言实现成本低（Python/C++/Go/Rust/Java）

---

## 3. `.proto` 协议定义（建议版本）

```proto
syntax = "proto3";

package guitarfx.v1;

enum AudioDType {
  AUDIO_DTYPE_UNSPECIFIED = 0;
  AUDIO_DTYPE_PCM_S16LE = 1;
  AUDIO_DTYPE_PCM_F32LE = 2;
}

enum InferenceStatus {
  INFERENCE_STATUS_UNSPECIFIED = 0;
  INFERENCE_STATUS_OK = 1;
  INFERENCE_STATUS_BAD_REQUEST = 2;
  INFERENCE_STATUS_MODEL_ERROR = 3;
  INFERENCE_STATUS_INTERNAL_ERROR = 4;
}

message AudioChunk {
  uint32 sample_rate = 1;       // 48000
  uint32 channels = 2;          // 1
  uint32 chunk_index = 3;       // 当前块序号
  bool is_last = 4;             // 是否最后一块
  bytes pcm_payload = 5;        // PCM 原始字节
  uint32 frame_size = 6;        // 如 512
  uint32 hop_size = 7;          // 如 256
  float input_gain = 8;         // 输入增益
  string trace_id = 9;          // 链路追踪ID
  AudioDType dtype = 10;        // 音频类型
}

message InferenceRequest {
  string session_id = 1;
  string model_name = 2;        // 例如 tcn_fx_v1.onnx
  AudioChunk dry_chunk = 3;
  bool bypass_fx = 4;           // true 时直通
  uint64 client_send_unix_us = 5;
}

message InferenceResult {
  uint32 chunk_index = 1;
  bytes wet_pcm_payload = 2;
  float peak_db = 3;
  float rms_db = 4;
  uint32 latency_us = 5;
  InferenceStatus status = 6;
  string message = 7;
}

message InferenceResponse {
  string session_id = 1;
  InferenceResult result = 2;
  uint64 server_recv_unix_us = 3;
  uint64 server_send_unix_us = 4;
}
```

---

## 4. Protobuf 编码核心机制（先理解这个）

### 4.1 TAG、Field Number、Key 的关系

- **Field Number（字段号）**：`.proto` 里 `= 1/2/3` 的数字，常被称为 TAG。
- **Wire Type**：字段在二进制中的编码类型（Varint/Len/32-bit/64-bit）。
- **Key（字段键）**：真正写入字节流的标签头，计算公式：

`key = (field_number << 3) | wire_type`

例如 `field_number=5, wire_type=2`：

- `key = (5 << 3) | 2 = 40 | 2 = 42 (0x2A)`

### 4.2 Wire Type 对照表

| Wire Type | 名称 | 典型类型 | 说明 |
| --- | --- | --- | --- |
| 0 | Varint | `int32/int64/uint32/uint64/bool/enum` | 变长整数 |
| 1 | 64-bit | `fixed64/sfixed64/double` | 固定 8 字节 |
| 2 | Length-delimited | `string/bytes/嵌套message/packed repeated` | 先长度再内容 |
| 5 | 32-bit | `fixed32/sfixed32/float` | 固定 4 字节 |

---

## 5. TAG（字段号）与 Key（十进制/十六进制）详细对照表

> 说明：此处的“TAG”按工程习惯指字段号；“Key”是实际编码入流的字段键字节。

### 5.1 `AudioChunk` 对照表

| 字段名 | TAG(字段号) | 类型 | Wire Type | Key(十进制) | Key(十六进制) |
| --- | ---: | --- | ---: | ---: | --- |
| sample_rate | 1 | `uint32` | 0 | 8 | `0x08` |
| channels | 2 | `uint32` | 0 | 16 | `0x10` |
| chunk_index | 3 | `uint32` | 0 | 24 | `0x18` |
| is_last | 4 | `bool` | 0 | 32 | `0x20` |
| pcm_payload | 5 | `bytes` | 2 | 42 | `0x2A` |
| frame_size | 6 | `uint32` | 0 | 48 | `0x30` |
| hop_size | 7 | `uint32` | 0 | 56 | `0x38` |
| input_gain | 8 | `float` | 5 | 69 | `0x45` |
| trace_id | 9 | `string` | 2 | 74 | `0x4A` |
| dtype | 10 | `enum` | 0 | 80 | `0x50` |

### 5.2 `InferenceRequest` 对照表

| 字段名 | TAG(字段号) | 类型 | Wire Type | Key(十进制) | Key(十六进制) |
| --- | ---: | --- | ---: | ---: | --- |
| session_id | 1 | `string` | 2 | 10 | `0x0A` |
| model_name | 2 | `string` | 2 | 18 | `0x12` |
| dry_chunk | 3 | `AudioChunk` | 2 | 26 | `0x1A` |
| bypass_fx | 4 | `bool` | 0 | 32 | `0x20` |
| client_send_unix_us | 5 | `uint64` | 0 | 40 | `0x28` |

### 5.3 `InferenceResult` 对照表

| 字段名 | TAG(字段号) | 类型 | Wire Type | Key(十进制) | Key(十六进制) |
| --- | ---: | --- | ---: | ---: | --- |
| chunk_index | 1 | `uint32` | 0 | 8 | `0x08` |
| wet_pcm_payload | 2 | `bytes` | 2 | 18 | `0x12` |
| peak_db | 3 | `float` | 5 | 29 | `0x1D` |
| rms_db | 4 | `float` | 5 | 37 | `0x25` |
| latency_us | 5 | `uint32` | 0 | 40 | `0x28` |
| status | 6 | `enum` | 0 | 48 | `0x30` |
| message | 7 | `string` | 2 | 58 | `0x3A` |

### 5.4 `InferenceResponse` 对照表

| 字段名 | TAG(字段号) | 类型 | Wire Type | Key(十进制) | Key(十六进制) |
| --- | ---: | --- | ---: | ---: | --- |
| session_id | 1 | `string` | 2 | 10 | `0x0A` |
| result | 2 | `InferenceResult` | 2 | 18 | `0x12` |
| server_recv_unix_us | 3 | `uint64` | 0 | 24 | `0x18` |
| server_send_unix_us | 4 | `uint64` | 0 | 32 | `0x20` |

---

## 6. 字节级编码示例（`AudioChunk`）

设定一个示例对象：

- `sample_rate=48000`
- `channels=1`
- `chunk_index=15`
- `is_last=false`
- `pcm_payload` 长度 8 字节：`01 02 03 04 05 06 07 08`
- `frame_size=512`
- `hop_size=256`
- `input_gain=0.75`
- `trace_id="abc123xy"`（长度 8）
- `dtype=AUDIO_DTYPE_PCM_S16LE`（枚举值 1）

编码后（按字段顺序展示）：

```text
08 80 F7 02
10 01
18 0F
20 00
2A 08 01 02 03 04 05 06 07 08
30 80 04
38 80 02
45 00 00 40 3F
4A 08 61 62 63 31 32 33 78 79
50 01
```

逐段解释：

1. `08 80 F7 02`
   - `08`：Key（TAG=1, WireType=0）
   - `80 F7 02`：`48000` 的 Varint 编码
2. `10 01`
   - `10`：TAG=2, Varint
   - `01`：`channels=1`
3. `2A 08 ...`
   - `2A`：TAG=5, Length-delimited
   - `08`：后续 payload 长度 8
4. `45 00 00 40 3F`
   - `45`：TAG=8, 32-bit
   - `00 00 40 3F`：`float32(0.75)` 小端字节序
5. `4A 08 ...`
   - `4A`：TAG=9, Length-delimited
   - `08`：字符串长度
   - 后续 8 字节为 `abc123xy` 的 ASCII

---

## 7. 解码流程（服务端通用步骤）

服务端收到二进制后建议按以下流程处理：

1. 调用 `ParseFromString` 解码 `InferenceRequest`。
2. 读取 `dry_chunk.pcm_payload` 并转换为 `numpy`：
   - `PCM_S16LE -> np.int16 -> np.float32 / 32768.0`
3. 形状整理为 ONNX 输入格式（示例：`[1, 1, frame_size]`）。
4. ONNX 推理得到 `wet` 波形后，转回目标 PCM 字节。
5. 填充 `InferenceResponse` 并 `SerializeToString` 返回。

---

## 8. Python 编码/解码示例

> 先通过 `protoc` 生成 `guitarfx_pb2.py`。

### 8.1 客户端编码请求

```python
import time
import numpy as np
import guitarfx_pb2 as pb


def build_request(dry_pcm_int16: np.ndarray, chunk_index: int) -> bytes:
    req = pb.InferenceRequest()
    req.session_id = "sess_001"
    req.model_name = "tcn_fx_v1.onnx"
    req.bypass_fx = False
    req.client_send_unix_us = int(time.time() * 1_000_000)

    chunk = req.dry_chunk
    chunk.sample_rate = 48000
    chunk.channels = 1
    chunk.chunk_index = chunk_index
    chunk.is_last = False
    chunk.pcm_payload = dry_pcm_int16.astype(np.int16).tobytes()
    chunk.frame_size = 512
    chunk.hop_size = 256
    chunk.input_gain = 1.0
    chunk.trace_id = "trace_abc_001"
    chunk.dtype = pb.AUDIO_DTYPE_PCM_S16LE

    return req.SerializeToString()
```

### 8.2 服务端解码并回包

```python
import time
import numpy as np
import guitarfx_pb2 as pb


def handle_request(payload: bytes) -> bytes:
    req = pb.InferenceRequest()
    req.ParseFromString(payload)

    dry_i16 = np.frombuffer(req.dry_chunk.pcm_payload, dtype=np.int16)
    dry_f32 = dry_i16.astype(np.float32) / 32768.0

    # 这里替换成真实 ONNX 推理结果
    wet_f32 = dry_f32.copy()
    wet_i16 = np.clip(wet_f32 * 32768.0, -32768, 32767).astype(np.int16)

    rsp = pb.InferenceResponse()
    rsp.session_id = req.session_id
    rsp.server_recv_unix_us = int(time.time() * 1_000_000)
    rsp.server_send_unix_us = int(time.time() * 1_000_000)

    rsp.result.chunk_index = req.dry_chunk.chunk_index
    rsp.result.wet_pcm_payload = wet_i16.tobytes()
    rsp.result.peak_db = -3.2
    rsp.result.rms_db = -16.8
    rsp.result.latency_us = 2100
    rsp.result.status = pb.INFERENCE_STATUS_OK
    rsp.result.message = "ok"

    return rsp.SerializeToString()
```

---

## 9. ONNX 在本项目中的应用

### 9.1 为什么要接 ONNX

- **部署统一**：训练用 PyTorch，推理可在多语言服务统一走 ONNX Runtime。
- **跨平台**：Windows/Linux/macOS 均可部署，CPU/GPU 可切换。
- **低延迟**：适合音频分帧推理，易做实时化优化。

### 9.2 从 PyTorch 导出 ONNX

```python
import torch

# model 为已训练好的 TCN 模型，处于 eval 模式
model.eval()
dummy = torch.randn(1, 1, 512, dtype=torch.float32)

torch.onnx.export(
    model,
    dummy,
    "tcn_fx_v1.onnx",
    input_names=["dry_audio"],
    output_names=["wet_audio"],
    dynamic_axes={
        "dry_audio": {0: "batch", 2: "samples"},
        "wet_audio": {0: "batch", 2: "samples"},
    },
    opset_version=17,
)
```

### 9.3 ONNX Runtime 推理示例

```python
import numpy as np
import onnxruntime as ort


sess = ort.InferenceSession("tcn_fx_v1.onnx", providers=["CPUExecutionProvider"])

def run_onnx(dry_f32: np.ndarray) -> np.ndarray:
    # dry_f32: [T] -> [1, 1, T]
    x = dry_f32.reshape(1, 1, -1).astype(np.float32)
    y = sess.run(["wet_audio"], {"dry_audio": x})[0]
    return y.reshape(-1)
```

### 9.4 Protobuf + ONNX 串联建议

1. 网络层：只传 Protobuf 二进制，不传 JSON 音频数组。
2. 算法层：统一收敛到 `float32` 张量输入 ONNX。
3. 输出层：将推理结果转回 `PCM_S16LE`，放入 `wet_pcm_payload`。
4. 监控层：通过 `trace_id`、`latency_us`、`status` 做链路诊断。

---

## 10. 协议演进与兼容建议

- 新增字段时，使用新的 TAG，旧字段 TAG 不复用。
- 废弃字段时保留 TAG，不删除历史号位（可标记 `reserved`）。
- 高频热路径字段尽量保持低 TAG（编码更短）。
- `bytes pcm_payload` 建议固定音频格式，避免同一接口混用多编码。
- 枚举值新增只追加，不重排既有枚举值。

---

## 11. 常见问题排查（编解码/ONNX）

1. **解码失败**
   - 检查客户端和服务端 `.proto` 是否同版本。
   - 检查 `bytes` 字段是否被错误当作字符串处理。
2. **音频噪声或爆音**
   - 检查 `dtype` 与真实 PCM 是否一致（`int16`/`float32`）。
   - 检查缩放系数是否正确（`int16 <-> float32`）。
3. **ONNX 维度报错**
   - 检查输入 shape 是否为模型约定（如 `[B, C, T]`）。
   - 核对导出时 `dynamic_axes` 配置。
4. **延迟偏高**
   - 减少 `frame_size`，优化 `hop_size`。
   - 复用 ONNX Session，避免每请求重复加载模型。

---

## 12. 最小落地清单

- [ ] 完成 `guitarfx.proto` 定义并生成多语言代码
- [ ] 客户端按 `AudioChunk` 发送 Dry 音频分帧
- [ ] 服务端接入 ONNX Runtime 完成推理
- [ ] 服务端按 `InferenceResponse` 返回 Wet 音频和状态
- [ ] 对照 TAG/Key 表进行一次抓包校验（确认字段与字节一致）

完成以上步骤后，就具备了一个可演进、可跨语言、可部署的电吉他效果器推理协议层。
