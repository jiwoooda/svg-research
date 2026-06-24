# vector-prism

**실험**: Vector-Prism — LLM 기반 SVG 레이어 분해·재구성 실험 실행 기록  
**원본 레포**: https://github.com/jiwoooda/vector-prism-runs

---

This repository stores only experiment artifacts and rerun settings.

## Included
- `results/`: experiment outputs (HTML, logs, PNG layers)
- `configs/requirements.txt`: Python dependencies used during runs
- `configs/test.sh`, `configs/export_frames.sh`: helper scripts
- `configs/test_custom.jsonl`: custom test set used for runs

## Quick rerun setup
1. Clone the original code repository separately.
2. Install dependencies:
   `pip install -r configs/requirements.txt`
3. Run pipeline example:
   `python main.py --exp_name rerun --test_json configs/test_custom.jsonl --test_plan_json logs/plans.jsonl`

## Notes
- Snapshot created on 2026-02-13.
- This repo intentionally excludes most source code.
