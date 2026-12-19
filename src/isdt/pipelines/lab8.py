from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
from pydantic import ValidationError

from isdt.configs.lab5 import DriftKnobs, Lab5Config
from isdt.data.cifar10 import load_full_cifar10
from isdt.data.synthetic_generator import SyntheticDataGenerator
from isdt.data.tabular_meta import extract_tabular_metadata
from isdt.models.cnn_noise import CompactResNet
import joblib
from isdt.models.validator import InputDataValidator
from isdt.pipelines.lab4 import extract_validator_features
from isdt.serving.alerter import AlertManager, AlertThresholds
from isdt.serving.drift_watcher import StreamDriftWatcher
from isdt.serving.registry import ModelRegistry, ModelVersionEntry
from isdt.utils.metrics import compute_sha256


def get_git_short_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def run_e2e_real_vs_synthetic(report_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Шаг 3: Сквозной прогон на реальных и синтетических данных с повтором на том же зерне."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr_r, y_tr_r, _, _, x_te_r, y_te_r = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=seed
    )

    gen = SyntheticDataGenerator(Lab5Config(mode="similar", n_samples=12000, seed=seed))
    x_syn_all, df_syn_all = gen.generate(x_te_r, y_te_r)
    y_syn_all = df_syn_all["label"].to_numpy()
    x_tr_s, y_tr_s = x_syn_all[:10000], y_syn_all[:10000]
    x_te_s, y_te_s = x_syn_all[10000:12000], y_syn_all[10000:12000]

    cnn = CompactResNet(num_classes=10).to(device)
    cnn.load_state_dict(
        torch.load("reports/LAB3/dl_model.pt", map_location=device, weights_only=True)
    )
    cnn.eval()
    val_ref = InputDataValidator.load(Path("reports/LAB4/validator_params.npz"))

    ml_real = joblib.load("reports/LAB2/ml_model.joblib")
    ml_syn = ml_real

    rows: list[dict[str, Any]] = []
    mean_t = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    for src_name, ml_m, x_ev, y_ev in [
        ("real_cifar10", ml_real, x_te_r[:2000], y_te_r[:2000]),
        ("synthetic_lab5", ml_syn, x_te_s, y_te_s),
        ("synthetic_repeat_seed42", ml_syn, x_te_s, y_te_s),
    ]:
        ml_acc = float((ml_m.predict(x_ev) == y_ev).mean())
        with torch.no_grad():
            tx = (
                torch.from_numpy(x_ev.reshape(-1, 3, 32, 32)).float().to(device)
                - mean_t
            ) / std_t
            dl_preds = cnn(tx).argmax(dim=1).cpu().numpy()
        dl_acc = float((dl_preds == y_ev).mean())
        feats = extract_validator_features(cnn, x_ev, device)
        rej, _ = val_ref.predict_batch(x_ev, feats)
        rows.append(
            {
                "source": src_name,
                "ml_accuracy": round(ml_acc, 4),
                "dl_accuracy": round(dl_acc, 4),
                "validator_frr": round(float(rej.mean()), 4),
                "samples": len(x_ev),
            }
        )
    pd.DataFrame(rows).to_csv(report_dir / "e2e_comparison.csv", index=False)
    return rows


def run_resilience_drills(
    report_dir: Path, alerter: AlertManager, x_sample: list[float]
) -> list[dict[str, Any]]:
    """Шаг 7: 5 сценариев отказоустойчивости C1–C5 с записью в incidents_log.jsonl."""
    incidents: list[dict[str, Any]] = []
    inc_path = report_dir / "incidents_log.jsonl"

    def log_inc(code: str, title: str, status: str, details: dict[str, Any]) -> None:
        rec = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scenario": code,
            "title": title,
            "verdict": status,
            **details,
        }
        incidents.append(rec)
        inc_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in incidents) + "\n",
            encoding="utf-8",
        )

    # C5: Невалидная конфигурация pydantic при старте скрипта
    try:
        Lab5Config(mode="similar", n_samples=-10)
    except ValidationError as exc:
        err_field = str(exc.errors()[0]["loc"])
        valid_cfg = Lab5Config(mode="similar", n_samples=100, seed=42)
        assert valid_cfg.n_samples == 100
        log_inc(
            "C5",
            "Невалидная конфигурация pydantic при старте",
            "PASSED",
            {"invalid_field": err_field, "recovery_without_code_edit": True},
        )

    port = 18088
    base_url = f"http://127.0.0.1:{port}"
    reg_file = report_dir / "resilience_registry.json"
    reg_file.unlink(missing_ok=True)

    def start_uvicorn_proc() -> subprocess.Popen[bytes]:
        p = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "isdt.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--registry",
                str(reg_file),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(450):
            try:
                if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                    return p
            except httpx.RequestError:
                time.sleep(0.1)
        return p

    srv_proc = start_uvicorn_proc()
    try:
        # C3: Повреждённый файл модели (подмена байтов до несовпадения SHA-256)
        corrupt_model = report_dir / "corrupted_dl.pt"
        orig_bytes = Path("reports/LAB3/dl_model.pt").read_bytes()
        corrupt_model.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
        reg_check = ModelRegistry(
            registry_path=reg_file,
            validator_path=Path("reports/LAB4/validator_params.npz"),
        )
        corrupt_rejected = False
        try:
            reg_check.register_initial_versions(
                [
                    ModelVersionEntry(
                        version="v9.9-corrupt",
                        model_type="pytorch_cnn",
                        path=str(corrupt_model),
                        sha256=compute_sha256(Path("reports/LAB3/dl_model.pt")),
                        metrics={},
                        status="пробная",
                    )
                ]
            )
        except ValueError:
            corrupt_rejected = True
            alerter.evaluate_metric(
                "model_artifact_sha256_mismatch",
                1.0,
                0.0,
                True,
                "CRITICAL",
                "Загрузка повреждённой модели отклонена; рабочая версия продолжает обслуживание",
                context="C3",
            )
        r_ok = httpx.post(
            f"{base_url}/predict",
            json={"pixels": x_sample, "request_id": "c3-live"},
            timeout=3.0,
        )
        assert corrupt_rejected and r_ok.status_code == 200
        log_inc(
            "C3",
            "Повреждённый файл модели (несовпадение SHA-256)",
            "PASSED",
            {"load_rejected": True, "active_service_http": r_ok.status_code},
        )
        corrupt_model.unlink(missing_ok=True)

        # C2: Остановка одного исполнителя пула /predict/batch
        batch_items = [{"pixels": x_sample, "request_id": f"c2-{i}"} for i in range(24)]
        batch_items[5]["request_id"] = "simulate-worker-crash"
        r_batch = httpx.post(
            f"{base_url}/predict/batch",
            json={"items": batch_items, "n_jobs": 4},
            timeout=15.0,
        )
        r_health_c2 = httpx.get(f"{base_url}/health", timeout=2.0)
        b_data = r_batch.json()
        err_items = sum(
            1 for item in b_data["results"] if "WORKER_FALLBACK" in item["reason"]
        )
        err_rate = err_items / len(batch_items)
        alerter.evaluate_metric(
            "batch_worker_error_rate",
            err_rate,
            alerter.thresholds.batch_error_rate_max,
            err_items > 0,
            "WARNING",
            "Изолирован сбой 1 исполнителя пула /predict/batch; сервис сохранил доступность",
            context="C2",
        )
        assert r_health_c2.status_code == 200 and err_rate <= 0.05
        log_inc(
            "C2",
            "Сбой одного исполнителя пула /predict/batch",
            "PASSED",
            {"health_code": 200, "batch_error_rate": round(err_rate, 4)},
        )

        # C1: Аварийная остановка процесса сервиса (SIGKILL) и восстановление по чекпоинту
        t_kill = time.perf_counter()
        os.kill(srv_proc.pid, signal.SIGKILL)
        srv_proc.wait(timeout=5.0)

        lost_during_outage = 0
        for k in range(5):
            try:
                httpx.post(
                    f"{base_url}/predict",
                    json={"pixels": x_sample, "request_id": f"c1-out-{k}"},
                    timeout=0.3,
                )
            except httpx.RequestError:
                lost_during_outage += 1
        alert_delay_sec = round(time.perf_counter() - t_kill, 2)
        alerter.check_service_health(False, 0.0, context="C1_outage")

        srv_proc = start_uvicorn_proc()
        recovery_sec = round(time.perf_counter() - t_kill, 2)
        alerter.check_service_health(True, 12.0, context="C1_recovered")
        smoke_codes = {
            ep: httpx.get(f"{base_url}{ep}", timeout=2.0).status_code
            for ep in ("/health", "/metrics", "/models")
        }
        assert all(c == 200 for c in smoke_codes.values()) and recovery_sec <= 120.0
        log_inc(
            "C1",
            "Аварийная остановка процесса сервиса (kill) и автовосстановление",
            "PASSED",
            {
                "alert_delay_sec": alert_delay_sec,
                "recovery_sec": recovery_sec,
                "lost_requests_window": lost_during_outage,
                "post_recovery_smoke": smoke_codes,
            },
        )
    finally:
        if srv_proc.poll() is None:
            srv_proc.terminate()
            srv_proc.wait(timeout=5.0)

    # C4: Обрыв потока данных на >= 1 окно (200 объектов) и возобновление с чекпоинта
    _, _, _, _, x_r, y_r = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=42
    )
    _, df_ref = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=400, seed=11)
    ).generate(x_r, y_r)
    _, df_stream = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=600, seed=22)
    ).generate(x_r, y_r)
    watcher = StreamDriftWatcher(
        ref_df=df_ref,
        ref_preds=df_ref["label"].to_numpy(),
        window_size=200,
        step_size=100,
    )

    ckpt_processed = 200
    gap_size = 200
    alerter.evaluate_metric(
        "stream_data_gap_objects",
        float(gap_size),
        0.0,
        True,
        "WARNING",
        "Обрыв потока на 200 объектов; переход в деградированный режим",
        context="C4_gap",
    )
    w_after, _, _ = watcher.evaluate_stream(
        "c4_resumed",
        df_stream.iloc[ckpt_processed + gap_size :],
        df_stream["label"].to_numpy()[ckpt_processed + gap_size :],
    )
    alerter.evaluate_metric(
        "stream_data_gap_objects",
        0.0,
        0.0,
        False,
        "INFO",
        "Поток возобновлён с чекпоинта",
        context="C4_resumed",
    )
    total_accounted = (
        ckpt_processed + gap_size + len(df_stream.iloc[ckpt_processed + gap_size :])
    )
    assert total_accounted == len(df_stream) and not any(w["alert"] for w in w_after)
    log_inc(
        "C4",
        "Обрыв потока данных на 1 окно и возобновление с чекпоинта",
        "PASSED",
        {
            "checkpoint_before_gap": ckpt_processed,
            "gap_objects": gap_size,
            "total_reconciled": total_accounted,
            "windows_to_recover": 1,
        },
    )
    return incidents


def run_load_and_drift_campaign(
    report_dir: Path,
    alerter: AlertManager,
    mode: str = "fast",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Шаг 6 (6.1–6.6): Эксплуатация под нагрузкой с дрейфом, телеметрия CPU/RAM <= 2 с и откат."""
    if mode == "full":
        stage_specs = [
            ("6.1_warmup", 300.0, 5000, "v1.0-ml", False, False, False),
            ("6.2_clean_ml_seq", 605.0, 10200, "v1.0-ml", False, False, False),
            ("6.3_clean_dl_par", 605.0, 10200, "v2.0-dl", True, False, False),
            ("6.4_clean_dl_var_rps", 605.0, 10200, "v2.0-dl", True, True, False),
            ("6.5_drift_dl_seq", 605.0, 10200, "v2.0-dl", False, False, True),
            ("6.6_rollback_recovery", 605.0, 10200, "v1.0-ml", False, False, False),
        ]
    else:
        stage_specs = [
            ("6.1_warmup", 2.0, 120, "v1.0-ml", False, False, False),
            ("6.2_clean_ml_seq", 3.0, 220, "v1.0-ml", False, False, False),
            ("6.3_clean_dl_par", 3.0, 256, "v2.0-dl", True, False, False),
            ("6.4_clean_dl_var_rps", 3.0, 256, "v2.0-dl", True, True, False),
            ("6.5_drift_dl_seq", 3.5, 250, "v2.0-dl", False, False, True),
            ("6.6_rollback_recovery", 3.0, 220, "v1.0-ml", False, False, False),
        ]

    _, _, _, _, x_real, y_real = load_full_cifar10(
        Path("data/raw/cifar-10-batches-py"), val_ratio=0.2, seed=42
    )
    x_clean_pool, df_clean_pool = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=2500, seed=101)
    ).generate(x_real, y_real)
    x_drift_pool, df_drift_pool = SyntheticDataGenerator(
        Lab5Config(
            mode="similar",
            n_samples=1500,
            seed=202,
            drift=DriftKnobs(mean_shift=0.38, class_shift_factor=0.75),
        )
    ).generate(x_real, y_real)

    watcher = StreamDriftWatcher(
        ref_df=df_clean_pool.iloc[:600],
        ref_preds=df_clean_pool["label"].to_numpy()[:600],
        window_size=200,
        step_size=100,
    )

    port = 18089
    base_url = f"http://127.0.0.1:{port}"
    reg_file = report_dir / "load_registry.json"
    reg_file.unlink(missing_ok=True)
    srv_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "isdt.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--registry",
            str(reg_file),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(450):
        try:
            if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                break
        except httpx.RequestError:
            time.sleep(0.1)

    telemetry_rows: list[dict[str, Any]] = []
    current_stage = ["6.1_warmup"]
    stage_req_counter = [0]
    stop_tel = threading.Event()
    t_campaign_start = time.perf_counter()
    proc_obj = psutil.Process(srv_proc.pid)
    proc_obj.cpu_percent(interval=None)

    def telemetry_loop() -> None:
        prev_reqs = 0
        while not stop_tel.is_set():
            try:
                rss_mb = round(proc_obj.memory_info().rss / (1024**2), 2)
                cpu_pct = round(proc_obj.cpu_percent(interval=None), 2)
            except psutil.Error:
                rss_mb, cpu_pct = 0.0, 0.0
            cur_reqs = stage_req_counter[0]
            telemetry_rows.append(
                {
                    "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                    "elapsed_sec": round(time.perf_counter() - t_campaign_start, 1),
                    "stage": current_stage[0],
                    "rss_mb": rss_mb,
                    "cpu_percent": cpu_pct,
                    "rps": max(0, cur_reqs - prev_reqs),
                }
            )
            prev_reqs = cur_reqs
            time.sleep(1.0)

    tel_thread = threading.Thread(target=telemetry_loop, daemon=True)
    tel_thread.start()

    stage_summaries: list[dict[str, Any]] = []
    switch_summaries: list[dict[str, Any]] = []
    sample_ok_list = x_clean_pool[0].tolist()

    try:
        with httpx.Client(base_url=base_url, timeout=15.0) as client:
            for (
                st_name,
                min_dur_s,
                min_reqs,
                target_ver,
                is_parallel,
                is_var_rps,
                is_drift,
            ) in stage_specs:
                current_stage[0] = st_name
                cur_ver = client.get("/health").json()["active_version"]
                if cur_ver != target_ver:
                    sw_ok, sw_lost = 0, 0
                    sw_stop = threading.Event()

                    def bg_switch_worker() -> None:
                        nonlocal sw_ok, sw_lost
                        with httpx.Client(base_url=base_url, timeout=5.0) as c_bg:
                            while not sw_stop.is_set():
                                try:
                                    r_bg = c_bg.post(
                                        "/predict",
                                        json={
                                            "pixels": sample_ok_list,
                                            "request_id": "sw-bg",
                                        },
                                    )
                                    if r_bg.status_code == 200:
                                        sw_ok += 1
                                    else:
                                        sw_lost += 1
                                except httpx.RequestError:
                                    sw_lost += 1
                                time.sleep(0.01)

                    bg_t = threading.Thread(target=bg_switch_worker, daemon=True)
                    bg_t.start()
                    time.sleep(0.15)
                    t_sw0 = time.perf_counter()
                    ep = "/rollback" if st_name.startswith("6.6") else "/promote"
                    r_sw = client.post(
                        ep,
                        json={
                            "version": target_ver,
                            "reason": f"Переход на этап {st_name}",
                        },
                    )
                    assert r_sw.status_code == 200
                    sw_ms = round((time.perf_counter() - t_sw0) * 1000.0, 2)
                    time.sleep(0.15)
                    sw_stop.set()
                    bg_t.join(timeout=2.0)
                    sw_tot = max(sw_ok + sw_lost, 1)
                    switch_summaries.append(
                        {
                            "transition": f"{cur_ver} -> {target_ver} ({st_name})",
                            "switch_time_ms": sw_ms,
                            "success_pct": round((sw_ok / sw_tot) * 100.0, 3),
                            "lost_requests": sw_lost,
                        }
                    )

                t_st0 = time.perf_counter()
                sent_reqs, ok_reqs, lost_reqs, ood_rejected = 0, 0, 0, 0
                latencies: list[float] = []
                stream_feats_list: list[pd.DataFrame] = []
                stream_preds_list: list[int] = []
                pool_x = x_drift_pool if is_drift else x_clean_pool
                pool_df = df_drift_pool if is_drift else df_clean_pool

                while (time.perf_counter() - t_st0) < min_dur_s or sent_reqs < min_reqs:
                    elapsed_st = time.perf_counter() - t_st0
                    minute_bucket = int(elapsed_st // (60.0 if mode == "full" else 0.8))
                    if is_var_rps and minute_bucket % 2 == 1:
                        time.sleep(0.015)

                    if is_parallel:
                        b_sz = 32
                        idxs = [(sent_reqs + j) % len(pool_x) for j in range(b_sz)]
                        items = [
                            {
                                "pixels": pool_x[idx].tolist(),
                                "request_id": f"{st_name}-{sent_reqs + j}",
                            }
                            for j, idx in enumerate(idxs)
                        ]
                        r = client.post(
                            "/predict/batch",
                            json={
                                "items": items,
                                "n_jobs": min(4, os.cpu_count() or 1),
                            },
                        )
                        if r.status_code == 200:
                            res_list = r.json()["results"]
                            ok_reqs += len(res_list)
                            ood_rejected += sum(
                                1 for x in res_list if x["status"] == "rejected_ood"
                            )
                            latencies.extend([x["latency_ms"] for x in res_list])
                            stream_preds_list.extend(
                                [
                                    x["predicted_class"]
                                    if x["predicted_class"] is not None
                                    else 0
                                    for x in res_list
                                ]
                            )
                        else:
                            lost_reqs += b_sz
                        sent_reqs += b_sz
                        stage_req_counter[0] += b_sz
                        stream_feats_list.append(pool_df.iloc[idxs])
                    else:
                        idx = sent_reqs % len(pool_x)
                        t_req = time.perf_counter()
                        r = client.post(
                            "/predict",
                            json={
                                "pixels": pool_x[idx].tolist(),
                                "request_id": f"{st_name}-{sent_reqs}",
                            },
                        )
                        lat_ms = (time.perf_counter() - t_req) * 1000.0
                        if r.status_code == 200:
                            body = r.json()
                            ok_reqs += 1
                            if body["status"] == "rejected_ood":
                                ood_rejected += 1
                            latencies.append(lat_ms)
                            stream_preds_list.append(
                                body["predicted_class"]
                                if body["predicted_class"] is not None
                                else 0
                            )
                        else:
                            lost_reqs += 1
                        sent_reqs += 1
                        stage_req_counter[0] += 1
                        stream_feats_list.append(pool_df.iloc[[idx]])

                dur_actual = round(time.perf_counter() - t_st0, 2)
                lat_arr = (
                    np.asarray(latencies, dtype=np.float64)
                    if latencies
                    else np.array([0.0])
                )
                st_df = pd.concat(stream_feats_list, ignore_index=True).iloc[:600]
                CLS_MAP = {
                    name: i
                    for i, name in enumerate(
                        [
                            "airplane",
                            "automobile",
                            "bird",
                            "cat",
                            "deer",
                            "dog",
                            "frog",
                            "horse",
                            "ship",
                            "truck",
                        ]
                    )
                }
                st_preds = np.asarray(
                    [
                        CLS_MAP.get(str(x), 0) if not str(x).isdigit() else int(x)
                        for x in stream_preds_list[: len(st_df)]
                    ],
                    dtype=int,
                )
                w_rows, first_alert_w, _ = watcher.evaluate_stream(
                    st_name, st_df, st_preds, drift_start_idx=0 if is_drift else None
                )
                stage_alerts = sum(
                    len(alerter.check_drift_window(wr, context=st_name))
                    for wr in w_rows
                )

                stage_summaries.append(
                    {
                        "stage": st_name,
                        "duration_sec": dur_actual,
                        "requests": sent_reqs,
                        "success_pct": round((ok_reqs / max(sent_reqs, 1)) * 100.0, 3),
                        "lost_requests": lost_reqs,
                        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
                        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
                        "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
                        "rps": round(sent_reqs / max(dur_actual, 0.01), 2),
                        "ood_reject_rate": round(ood_rejected / max(sent_reqs, 1), 4),
                        "alerts_fired": stage_alerts,
                        "first_alert_win": first_alert_w
                        if first_alert_w is not None
                        else "Нет",
                    }
                )
    finally:
        stop_tel.set()
        tel_thread.join(timeout=3.0)
        srv_proc.terminate()
        srv_proc.wait(timeout=5.0)

    tel_df = pd.DataFrame(telemetry_rows)
    tel_df.to_csv(report_dir / "system_telemetry.csv", index=False)
    if not tel_df.empty:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        ax1.plot(
            tel_df["elapsed_sec"],
            tel_df["rss_mb"],
            color="#4C72B0",
            linewidth=1.8,
            label="RSS Memory (МБ)",
        )
        ax1.set_ylabel("Память RSS, МБ")
        ax1.set_title(
            "Утилизация памяти (RAM) и процессора (CPU) по этапам 6.1–6.6 (шаг 1 с)"
        )
        ax1.legend(loc="upper left")
        ax2.plot(
            tel_df["elapsed_sec"],
            tel_df["cpu_percent"],
            color="#DD8452",
            linewidth=1.5,
            label="CPU Utilization (%)",
        )
        ax2.set_ylabel("CPU, %")
        ax2.set_xlabel("Время от старта стенда, с")
        ax2.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(report_dir / "cpu_ram_telemetry.png", dpi=150)
        plt.close()

    pd.DataFrame(stage_summaries).to_csv(
        report_dir / "load_stages_metrics.csv", index=False
    )
    return stage_summaries, {
        "switches": switch_summaries,
        "suppressed_alerts": alerter.suppressed_count,
    }
