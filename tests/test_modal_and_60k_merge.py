"""Unit tests for corpora verification, Modal 40k runner (mocked), and 60k purify/merge/audit."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import modal
import pytest

from distillkit.cli.main import _load_config_file
from distillkit.core.models import DatasetRecord, RecordStatus
from scripts import modal_40k_runner
from scripts.fetch_cyber_corpora import (
    _build_date_windows,
    _is_usable_nvd_item,
    verify_corpora,
)
from scripts.merge_60k import (
    audit_records,
    build_merged_60k,
    purify_kev_20k,
)
from scripts.modal_40k_runner import (
    DEFAULT_DETACHED_MODEL,
    MAX_PROJECTED_40K_COST_USD,
    SHARD_CONFIG_NAMES,
    _build_vllm_command,
    _prepare_runtime_config,
    check_hf_model_compatible,
    compute_calibration_projection,
    download_volume_outputs,
    enforce_budget_guard,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_record(
    *,
    rec_id: str,
    domain: str = "cisa_known_exploited_vulnerabilities_incident_triage",
    question: str,
    answer: str,
    difficulty: str = "intermediate",
    teacher_model: str = "Qwen/Qwen3-8B-AWQ",
    source_reference: str | None = "CVE-2024-0001",
) -> dict[str, object]:
    return {
        "id": rec_id,
        "domain": domain,
        "batch": 1,
        "set": 1,
        "question": question,
        "answer": answer,
        "difficulty": difficulty,
        "question_type": "technical",
        "teacher_model": teacher_model,
        "status": "completed",
        "retry_count": 0,
        "error_message": None,
        "source_reference": source_reference,
        "created_at": "2026-12-15T10:00:00Z",
    }


def test_modal_40k_yaml_configs_valid_and_disjoint() -> None:
    configs_dir = REPO_ROOT / "examples" / "modal_40k"
    total_sets = 0
    total_questions = 0
    offsets: dict[str, int] = {}

    for name in SHARD_CONFIG_NAMES:
        cfg_path = configs_dir / f"{name}.yaml"
        assert cfg_path.exists(), f"Missing config {cfg_path}"
        cfg = _load_config_file(cfg_path)
        assert cfg.questions_per_set == 4
        assert cfg.source_records_per_set == 2
        assert cfg.execution.enable_similarity_dedup is False
        assert cfg.execution.max_concurrent_requests == 16
        assert cfg.execution.request_timeout_seconds == 180.0
        assert cfg.execution.max_retries == 6
        assert cfg.execution.allow_private_network_endpoints is True
        assert "concise" in cfg.expected_answer_length
        total_sets += cfg.total_sets
        total_questions += cfg.total_questions
        offsets[name] = cfg.source_offset

    assert total_sets == 10_000
    assert total_questions == 40_000
    assert offsets["nvd_1"] == 0 and offsets["nvd_2"] == 3750
    assert offsets["attack_1"] == 0 and offsets["attack_2"] == 3250
    assert offsets["owasp_1"] == 0 and offsets["owasp_2"] == 3000


def test_fetch_cyber_corpora_filters_and_verifies_chunks(tmp_path: Path) -> None:
    windows = _build_date_windows(start_year=2025)
    assert len(windows) >= 1
    assert _is_usable_nvd_item(
        {
            "cve": {
                "id": "CVE-2025-9999",
                "vulnStatus": "Analyzed",
                "descriptions": [{"lang": "en", "value": "Buffer overflow in widget."}],
            }
        }
    ) == (True, "CVE-2025-9999")
    assert _is_usable_nvd_item(
        {
            "cve": {
                "id": "CVE-2025-0001",
                "vulnStatus": "Rejected",
                "descriptions": [{"lang": "en", "value": "Rejected reason: duplicate."}],
            }
        }
    ) == (False, "")

    (tmp_path / "nvd_2025_2026.json").write_text(
        json.dumps(
            {
                "vulnerabilities": [
                    {
                        "cve": {
                            "id": f"CVE-2025-100{i}",
                            "descriptions": [{"lang": "en", "value": f"Test vuln {i}"}],
                            "weaknesses": [{"description": [{"value": "CWE-79"}]}],
                        }
                    }
                    for i in range(4)
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "enterprise-attack.json").write_text(
        json.dumps(
            {
                "objects": [
                    {
                        "type": "attack-pattern",
                        "name": "Phishing",
                        "description": "Adversaries send phishing messages.",
                        "external_references": [{"external_id": "T1566"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    owasp_dir = tmp_path / "owasp_cheatsheets"
    owasp_dir.mkdir()
    (owasp_dir / "Auth_Cheat_Sheet.md").write_text(
        "# Authentication\n\nUse strong password hashing such as Argon2id.\n",
        encoding="utf-8",
    )

    summary = verify_corpora(tmp_path, min_total_chunks=5)
    assert summary["nvd_chunks"] == 4
    assert summary["attack_chunks"] == 1
    assert summary["owasp_files"] == 1
    assert summary["owasp_chunks"] >= 1
    assert summary["total_chunks"] >= 6


def test_modal_runner_calibration_budget_and_hf_probe(tmp_path: Path) -> None:
    proj = compute_calibration_projection(
        generated_pairs=200,
        gen_elapsed_seconds=100.0,
        total_elapsed_seconds=160.0,
        startup_seconds=60.0,
    )
    assert proj["gen_pairs_per_sec"] == 2.0
    assert proj["projected_40k_cost_usd"] < MAX_PROJECTED_40K_COST_USD
    enforce_budget_guard(proj["projected_40k_cost_usd"], MAX_PROJECTED_40K_COST_USD)

    with pytest.raises(RuntimeError, match="BUDGET GUARD ABORT"):
        enforce_budget_guard(13.10, MAX_PROJECTED_40K_COST_USD)

    cmd = _build_vllm_command("Qwen/Qwen3-14B-AWQ")
    assert "--max-model-len" in cmd and "4096" in cmd
    assert "--gpu-memory-utilization" in cmd and "0.90" in cmd
    assert "--enforce-eager" in cmd
    assert "--enable-chunked-prefill" in cmd
    assert "--default-chat-template-kwargs" in cmd

    cfg_out = _prepare_runtime_config(
        REPO_ROOT / "examples" / "modal_40k" / "nvd_1.yaml",
        tmp_path / "runtime.yaml",
        model_id="Qwen/Qwen3-8B-AWQ",
        output_dir=Path("/outputs/nvd_1/dataset"),
        calibrate_sets=50,
    )
    loaded = _load_config_file(cfg_out)
    assert loaded.model == "Qwen/Qwen3-8B-AWQ"
    assert loaded.number_of_batches == 1
    assert loaded.sets_per_batch == 50

    # Mock HF check
    cfg_json = tmp_path / "config.json"
    cfg_json.write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "quantization_config": {"quant_method": "awq"},
            }
        ),
        encoding="utf-8",
    )
    api = MagicMock()
    api.model_info.return_value = SimpleNamespace(gated=False, private=False)
    ok, _ = check_hf_model_compatible(
        "Qwen/Qwen3-14B-AWQ",
        api=api,
        hf_hub_download_fn=lambda **_: str(cfg_json),
    )
    assert ok is True

    api.model_info.return_value = SimpleNamespace(gated=True, private=False)
    ok_gated, _ = check_hf_model_compatible(
        "Qwen/Gated",
        api=api,
        hf_hub_download_fn=lambda **_: str(cfg_json),
    )
    assert ok_gated is False


def test_modal_download_volume_outputs_skips_calibration(tmp_path: Path) -> None:
    fake_files = {
        "/_calibration/nvd_1_cal/dataset.jsonl": b"{}\n",
        "/nvd_1/dataset/job/final_dataset/part_00001.jsonl": b'{"id":"1"}\n',
        "/nvd_1/data/distillkit.db": b"sqlite-bytes",
    }
    mock_vol = MagicMock()
    mock_vol.listdir.return_value = [
        SimpleNamespace(path="_calibration/nvd_1_cal/dataset.jsonl", type="FILE"),
        SimpleNamespace(path="nvd_1/dataset/job/final_dataset/part_00001.jsonl", type="FILE"),
        SimpleNamespace(path="nvd_1/data/distillkit.db", type="FILE"),
    ]

    def _read_into(remote_path: str, fh: object) -> int:
        payload = fake_files[remote_path]
        fh.write(payload)  # type: ignore[attr-defined]
        return len(payload)

    mock_vol.read_file_into_fileobj.side_effect = _read_into
    dest = tmp_path / "dl"
    res = download_volume_outputs(dest, volume=mock_vol)
    assert res["files"] == 2
    assert not (dest / "_calibration").exists()
    assert (dest / "nvd_1" / "dataset" / "job" / "final_dataset" / "part_00001.jsonl").exists()
    assert (dest / "nvd_1" / "data" / "distillkit.db").read_bytes() == b"sqlite-bytes"


def test_merge_60k_purifies_20k_loads_40k_db_fallback_and_audits(tmp_path: Path) -> None:
    # 1. Create KEV CSV with 1 valid CVE
    kev_csv = tmp_path / "kev.csv"
    kev_csv.write_text(
        "cveID,vendorProject,product,vulnerabilityName,shortDescription\n"
        "CVE-2024-0001,Acme,Gateway,RCE,Remote code execution\n",
        encoding="utf-8",
    )

    long_ans = "A" * 120 + " grounded in CVE-2024-0001 without inventing extra metadata."
    kev_rows = [
        _make_record(
            rec_id="1",
            question="Clean KEV question one about CVE-2024-0001?",
            answer=long_ans,
        ),
        _make_record(
            rec_id="2",
            question="Clean KEV question two about CVE-2024-0001?",
            answer=long_ans,
        ),
        _make_record(
            rec_id="3",
            question="Allam row?",
            answer=long_ans,
            teacher_model="allam-2-7b",
        ),
        _make_record(rec_id="4", question="Bad diff?", answer=long_ans, difficulty="easy"),
        _make_record(rec_id="5", question="Short ans?", answer="Too short"),
        _make_record(rec_id="6", question="Off KEV CVE-2024-9999?", answer=long_ans),
        _make_record(
            rec_id="7",
            question="Think leak?",
            answer="<think>secret</think> " + long_ans,
        ),
    ]
    merged_20k_jsonl = tmp_path / "merged_20k.jsonl"
    merged_20k_jsonl.write_text(
        "\n".join(json.dumps(r) for r in kev_rows) + "\n",
        encoding="utf-8",
    )

    selected_kev, kstats = purify_kev_20k(merged_20k_jsonl, kev_csv, target_count=2)
    assert len(selected_kev) == 2
    assert kstats["dropped_allam_2_7b"] == 1
    assert kstats["dropped_invalid_difficulty"] == 1
    assert kstats["dropped_short_answer"] == 1
    assert kstats["dropped_off_kev_cve"] == 1
    assert kstats["dropped_think_leak"] == 1

    # 2. Modal dir with 1 JSONL shard (final_dataset > batch_001) and 1 SQLite DB fallback shard
    modal_dir = tmp_path / "generated_datasets_40k_modal"
    nvd_final = modal_dir / "nvd_1" / "dataset" / "modal_nvd_1" / "final_dataset"
    nvd_batch = modal_dir / "nvd_1" / "dataset" / "modal_nvd_1" / "batch_001"
    nvd_final.mkdir(parents=True)
    nvd_batch.mkdir(parents=True)
    (nvd_batch / "part_00001.jsonl").write_text(
        json.dumps(
            _make_record(
                rec_id="b1",
                domain="modern_nvd_cve",
                question="Stale batch question should be ignored?",
                answer=long_ans,
                teacher_model="Qwen/Qwen3-14B-AWQ",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (nvd_final / "part_00001.jsonl").write_text(
        json.dumps(
            _make_record(
                rec_id="f1",
                domain="modern_nvd_cve",
                question="What weakness affects CVE-2025-1111 in NVD?",
                answer=(
                    "CVE-2025-1111 is categorized under CWE-79 and affects input sanitization "
                    "in the web UI. " + "B" * 40
                ),
                teacher_model="Qwen/Qwen3-14B-AWQ",
                source_reference="CVE-2025-1111",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    # DB-only fallback shard
    db_dir = modal_dir / "attack_1" / "data"
    db_dir.mkdir(parents=True)
    db_path = db_dir / "distillkit.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, domain TEXT)")
        conn.execute(
            "CREATE TABLE records (record_id TEXT PRIMARY KEY, job_id TEXT, batch_number INT, "
            "set_number INT, question TEXT, answer TEXT, difficulty TEXT, question_type TEXT, "
            "teacher_model TEXT, status TEXT, retry_count INT, error_message TEXT, "
            "source_reference TEXT, created_at TEXT)"
        )
        conn.execute("INSERT INTO jobs VALUES ('modal_attack_1', 'MITRE ATT&CK Enterprise')")
        conn.execute(
            "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "r1",
                "modal_attack_1",
                1,
                1,
                "How does ATT&CK technique T1566 operate?",
                (
                    "Technique T1566 describes adversaries sending phishing messages to gain "
                    "initial access. " + "C" * 40
                ),
                "advanced",
                "analytical",
                "Qwen/Qwen3-14B-AWQ",
                "completed",
                0,
                None,
                "T1566",
                "2026-12-16T00:00:00Z",
            ),
        )

    out_dir = tmp_path / "merged_60k"
    stats = build_merged_60k(
        merged_20k_jsonl=merged_20k_jsonl,
        kev_csv_path=kev_csv,
        modal_dir=modal_dir,
        output_dir=out_dir,
        target_kev_count=2,
    )
    assert stats["total_records"] == 4
    assert stats["golden_kev_records"] == 2
    assert stats["modal_40k_records"] == 2
    assert stats["validation"]["passed"] is True

    audit = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert audit["audit_flags"]["think_leak"] == 0
    assert audit["audit_flags"]["short_answers_under_100_chars"] == 0
    assert audit["audit_flags"]["invented_numeric_cvss_total"] == 0
    assert audit["audit_flags"]["off_kev_cve_rows_in_kev_slice"] == 0
    assert (out_dir / "instruction_format.jsonl").exists()

    # Verify invented CVSS detector catches numeric CVSS claims
    flagged = audit_records(
        [
            DatasetRecord(
                id="x1",
                domain="d",
                batch=1,
                set=1,
                question="Score?",
                answer="This flaw has a CVSS v3.1 base score of 9.8 / 10. " + "D" * 80,
                difficulty="intermediate",
                question_type="technical",
                teacher_model="Qwen/Qwen3-14B-AWQ",
                status=RecordStatus.COMPLETED,
            )
        ]
    )
    assert flagged["audit_flags"]["invented_numeric_cvss_total"] == 1


def test_modal_launch_detached_spawns_all_six_shards(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_app = MagicMock()
    mock_app.run.return_value.__enter__ = MagicMock(return_value=mock_app)
    mock_app.run.return_value.__exit__ = MagicMock(return_value=False)
    mock_app.get_dashboard_url.return_value = "https://modal.com/id/ap-detached-test"

    mock_prepare = MagicMock()
    mock_prepare.remote.return_value = {"model_id": DEFAULT_DETACHED_MODEL, "cached": True}

    mock_worker = MagicMock()
    mock_worker.spawn.side_effect = [
        SimpleNamespace(object_id=f"fc-{shard}") for shard in SHARD_CONFIG_NAMES
    ]

    with (
        patch.object(modal, "enable_output") as mock_enable_out,
        patch.object(modal_40k_runner, "app", mock_app),
        patch.object(modal_40k_runner, "prepare_model_cache", mock_prepare),
        patch.object(modal_40k_runner, "run_shard_worker", mock_worker),
    ):
        mock_enable_out.return_value.__enter__ = MagicMock(return_value=None)
        mock_enable_out.return_value.__exit__ = MagicMock(return_value=False)
        rc = modal_40k_runner.main(["--launch-detached"])

    assert rc == 0
    mock_app.run.assert_called_once_with(detach=True)
    mock_prepare.remote.assert_called_once_with(model_override="Qwen/Qwen3-8B-AWQ")
    assert mock_worker.spawn.call_count == 6
    for shard in SHARD_CONFIG_NAMES:
        mock_worker.spawn.assert_any_call(shard, model_override="Qwen/Qwen3-8B-AWQ")

    out = capsys.readouterr().out
    assert "https://modal.com/id/ap-detached-test" in out
    for shard in SHARD_CONFIG_NAMES:
        assert f"fc-{shard}" in out


def test_modal_download_only_auto_merge(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_files = {
        "/nvd_1/dataset/modern/job_modal_nvd_1/final_dataset/part_00001.jsonl": (
            json.dumps(
                _make_record(
                    rec_id="n1",
                    domain="modern_nvd",
                    question="What is CVE-2025-2001?",
                    answer="CVE-2025-2001 is an input validation issue categorized under CWE-20. "
                    + "E" * 60,
                    teacher_model="Qwen/Qwen3-8B-AWQ",
                )
            )
            + "\n"
        ).encode("utf-8"),
    }
    mock_vol = MagicMock()
    mock_vol.listdir.return_value = [
        SimpleNamespace(
            path="nvd_1/dataset/modern/job_modal_nvd_1/final_dataset",
            type=modal.volume.FileEntryType.DIRECTORY,
        ),
        SimpleNamespace(
            path="nvd_1/dataset/modern/job_modal_nvd_1/final_dataset/part_00001.jsonl",
            type=modal.volume.FileEntryType.FILE,
        ),
    ]

    def _read_into(remote_path: str, fh: object) -> int:
        payload = fake_files[remote_path]
        fh.write(payload)  # type: ignore[attr-defined]
        return len(payload)

    mock_vol.read_file_into_fileobj.side_effect = _read_into
    dl_dir = tmp_path / "generated_datasets_40k_modal"

    with (
        patch.object(modal_40k_runner, "outputs_vol", mock_vol),
        patch("scripts.merge_60k.build_merged_60k") as mock_merge,
    ):
        mock_merge.return_value = {"total_records": 60_000}
        rc = modal_40k_runner.main(
            ["--download-only", "--auto-merge", "--output-dir", str(dl_dir)]
        )

    assert rc == 0
    mock_merge.assert_called_once_with(modal_dir=dl_dir)
    assert (
        dl_dir / "nvd_1" / "dataset" / "modern" / "job_modal_nvd_1" / "final_dataset" / "part_00001.jsonl"
    ).exists()
    out = capsys.readouterr().out
    assert '"merged_60k_total": 60000' in out
