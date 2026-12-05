# Quickstart

1. **Initialize DistillKit**:
   ```bash
   distillkit init
   distillkit doctor
   ```

2. **Check available models**:
   ```bash
   distillkit models --provider ollama
   ```

3. **Preview a job**:
   ```bash
   distillkit preview --domain "Cybersecurity" --batches 2 --questions-per-set 3 --model qwen3:8b
   ```

4. **Run generation**:
   ```bash
   distillkit generate --config examples/cybersecurity_acceptance.yaml
   ```

5. **Inspect outputs**:
   Generated files are written under `generated_datasets/<domain>/job_<job_id>/final_dataset/`:
   - `dataset.json`
   - `dataset.jsonl`
   - `instruction_format.jsonl`
   - `statistics.json`
