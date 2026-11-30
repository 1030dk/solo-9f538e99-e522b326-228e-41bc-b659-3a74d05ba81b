# 双进程传感器标定 · 混合精度步进演练

用 FastAPI + NumPy 实现的单步训练演练：两个独立的 OS 进程分别持有自己那一组
传感器标定样本，按 FP32 计算线性回归均方误差梯度，再乘 loss scale 转成 FP16
回报。父进程收齐两边回报后决定：正常更新、整轮丢弃并减半倍数重试、或回滚到
原始训练状态。

## 启动

```bash
docker compose up --build          # http://127.0.0.1:8000/docs
```

或本地：

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

打开 <http://127.0.0.1:8000/docs>，用 `POST /train` 的 "Try it out"，请求体已带
示例；也可以直接：

```bash
python examples/rehearsal.py --base-url http://127.0.0.1:8000
```

## 请求（`POST /train`）

```json
{
  "processes": [
    {"process_id": "sensor-a",
     "segments": [{"readings": [1.0, 2.0, 3.0], "calibrations": [2.1, 4.2, 5.9]}]},
    {"process_id": "sensor-b",
     "segments": [{"readings": [1.5, 2.5], "calibrations": [3.0, 5.1]}]}
  ],
  "parameters": {"slope": 1.0, "intercept": 0.0},
  "momentum":   {"slope": 0.0, "intercept": 0.0},
  "step": 12,
  "scale": 8.0
}
```

- `processes` 必须恰好两组，`process_id` 互不相同。
- 每段 `readings` 与 `calibrations` 等长且非空。
- `parameters` / `momentum` / `step` 是当前训练状态；`scale` 是本轮 loss scale。
- 可选：`learning_rate`（默认 0.01）、`momentum_coefficient`（默认 0.9）、
  `retry_limits`（不填则用服务端配置，见下）。

## 协议（一次请求 = 一次同步步进）

1. **首轮**：两个 worker 进程各自对本组每段做 FP32 线性回归 MSE 梯度
   `g = [2/N·Σ(resid·x), 2/N·Σresid]`，乘 `scale` 后转 FP16；父进程**收齐两边**
   回报后才判断。
2. **段内运算溢出**：正负样本项相抵时，单个乘积或部分和可能先超出 FP32，而真实
   梯度仍在范围内。此时 worker 以**已转成 FP32 的样本与参数**为准，用 FP64 重算
   该段梯度，再舍入回 FP32；若这个未缩放梯度仍在 FP32 范围内，就用恢复出的 FP32
   值继续本轮缩放与 FP16 转换（报告中 `recovered_segments` 标出该段）。原本计算
   有限的段沿用原结果。
3. **未缩放梯度超出 FP32**：若恢复后的任一未缩放梯度分量仍非有限或超出 FP32，
   父进程收齐两个进程的回报后立即返回原参数、原动量、原步号，
   `status=rolled_back_fp32_overflow`，并在 `fp32_overflow` 中列出所有超界项的
   进程、段号和分量。此步直接结束，不再做减半重试（缩放比例改变不了未缩放值）。
4. **任一边 FP16 溢出**：两边本轮 FP16 梯度都作废（即使另一侧有限）。scale
   减半，用**原样本**重试一次。第 2 步恢复出的 FP32 梯度同样按原额度留用或重算，
   重试时重新做缩放与 FP16 转换。
5. **重试额度**：
   - `reuse_segment_limit`：跨轮最多留用多少个样本段的未缩放 FP32 梯度；
   - `recompute_point_limit`：重试实际**重新计算**的读数点数上限。
   在额度内按点数优先留用（节省最多重算），其余重算；只要方案在额度内，
   **必须**完成这次重试。
6. **更新**：某轮两边都有限时，本轮 FP16 梯度按**本轮** scale 还原为 FP32，按
   样本（点数加权）平均，做**一次**动量更新，`step + 1`。
7. **回滚**：FP32 范围问题按第 3 步直接回滚；重试额度不够（方案放不进额度）或
   重试后仍 FP16 溢出，返回原参数、原动量、原步号、`state_restored=true`，不产生
   更新。

服务端默认额度可用环境变量覆盖：
`CALIBRATION_REUSE_SEGMENT_LIMIT`（默认 4）、`CALIBRATION_RECOMPUTE_POINT_LIMIT`
（默认 64）、`CALIBRATION_ROUND_TIMEOUT`（默认 30 秒）、
`CALIBRATION_MP_START`（默认 `spawn`）。

## 响应要点

| 字段 | 含义 |
| --- | --- |
| `status` | `updated` / `updated_after_retry` / `rolled_back_retry_budget` / `rolled_back_overflow` / `rolled_back_fp32_overflow` |
| `parameters` / `momentum` / `step` | 返回后的训练状态 |
| `fp32_overflow` | 未缩放梯度超出 FP32 的回滚清单：`[{process_id, segment_index, components}]`，正常更新时为空 |
| `rounds[].overflow_processes` | 该轮 FP16 溢出的进程 id（首轮整轮丢弃时非空） |
| `rounds[].fp32_overflow` | 该轮未缩放梯度超出 FP32 的全部项，结构与顶层相同 |
| `rounds[].processes[]` | 每个进程的 PID、是否 FP16 溢出、溢出分量、留用/重算的段号与点数、`recovered_segments`（段内运算溢出后恢复的段）、`fp32_overflow`（本进程超界项） |
| `rounds[].planned` | 该轮的重试方案：留用与重算的样本、重算点数、是否在额度内 |
| `retention` | **实际留用**的样本清单（`reused` / `recomputed`）与重算点数；回滚时为空 |
| `state_restored` | 是否原样返回了输入状态 |

## 实现结构

```
app/mathcore.py   纯 NumPy 数值核：FP32 梯度（含段内溢出 FP64 恢复）、scale→FP16、还原、样本加权平均、动量
app/worker.py     两个常驻子进程（spawn）+ 父进程句柄；重试复用同一对进程
app/training.py   协议编排：收齐回报、FP32 超界判定、整轮丢弃、额度规划、重试、回滚
app/schemas.py    Pydantic 请求/响应模型与校验
app/main.py       FastAPI 路由（/train、/health、/docs）
tests/            数值核单测 + 走真实子进程的 API 端到端测试
examples/rehearsal.py  正常步、单边溢出重试、额度不足三种演练
```

## 测试

```bash
pip install -r requirements-dev.txt
pytest -q
```
