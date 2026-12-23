# P2 安全门回归夹具

在容器 `isaac-sim-601` 里跑的两组闭环回归：同一两行巡检路线、同一 VLA 权重、A/B 配对起步条件，
云端换成一个**永远返回 `obstacle=可见`** 的 mock DeepSeek，用来证明云端误报已经不能再产生保护停车。

## 文件

- `probe_full.py`：闭环探针。始终订阅 `/scan` 更新 `SafetyGate`，所有 `cmd_vel` 发布前经过
  `safety_gate.filter()`，并记录 `local_safety_hold/release`、`cloud_response.decision=advice_only`。
- `mock_deepseek.py`：本地假云端，固定返回 `target=一致, obstacle=可见`。
- `batch_mock_cloud.sh`：起 Isaac 场景、起 mock、按 `matrix*.json` 顺序跑各回合。
- `run.sh`：单回合包装（VLA policy 进程 + probe）。
- `matrix_mock_cloud.json`：只开 DeepSeek 两组。
- `matrix_mock_cloud_both.json`：记忆 + DeepSeek 两组。

## 跑法

```bash
out=/workspace/nav-platform/data/qa/<新目录>
cp ./* "$out"/           # 或直接把本目录当 out
bash "$out/batch_mock_cloud.sh"
```

结果在 `$out/<case>/metrics.json` 与 `$out/<case>/run.log`（逐事件 JSONL），
`/isaac-sim/python.sh "$out/pack_replay.py" <case...>` 生成回放载荷。

## 验收不变量

- `run.log` 里不得出现 `cloud_requested_hold`；
- 每条 `cloud_response` 必须 `decision=advice_only, adopted=false, safety_owner=local_scan`；
- 零速只能来自 `local_safety_hold`（`reason` 属于 `no_scan / stale_scan / sensor_dead / blind_front_sector / clearance_*`）；
- 两队 `metrics.json` 都要 `status=succeeded`、`stop_hold_s>=1`、`obstacle_contact=false`。
