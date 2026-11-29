from __future__ import annotations

import re
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

from isdt.configs.lab5 import Lab5Config
from isdt.data.cifar10 import load_full_cifar10
from isdt.data.synthetic_generator import SyntheticDataGenerator, compute_sample_hash
from isdt.data.tabular_meta import extract_tabular_metadata
from isdt.utils.drift import compute_ks, compute_psi

FEATURE_COLS = [
    "r_mean",
    "g_mean",
    "b_mean",
    "r_std",
    "g_std",
    "b_std",
    "brightness",
    "contrast",
    "saturation",
]


def get_git_short_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def run_pytest_with_coverage(log_path: Path) -> tuple[str, int]:
    """Запускает pytest с измерением покрытия модуля генератора и сохраняет лог."""
    cmd = [
        "uv",
        "run",
        "pytest",
        "tests/test_lab5_generator.py",
        "--cov=isdt.data.synthetic_generator",
        "--cov=isdt.utils.drift",
        "--cov=isdt.configs.lab5",
        "--cov-report=term-missing",
        "-v",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    full_output = res.stdout + "\n" + res.stderr
    log_path.write_text(full_output, encoding="utf-8")

    match = re.search(r"TOTAL\s+.*?(\d+)%", full_output)
    cov_pct = int(match.group(1)) if match else 0
    return full_output, cov_pct


def run_lab5_pipeline(config_path: Path) -> None:
    cfg = Lab5Config.from_json(config_path)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Прогон pytest + pytest-cov -> generator_tests.log
    _, cov_pct = run_pytest_with_coverage(cfg.report_dir / "generator_tests.log")
    assert cov_pct >= 80, (
        f"Покрытие генератора ({cov_pct}%) ниже обязательного порога 80%!"
    )

    # 2. Загрузка реальных данных и генерация в двух режимах ('similar' и 'random')
    _, _, _, _, x_real, y_real = load_full_cifar10(
        cfg.raw_data_dir, val_ratio=0.2, seed=cfg.seed
    )
    df_real = extract_tabular_metadata(x_real[: cfg.n_samples])

    cfg_sim = cfg.model_copy(update={"mode": "similar"})
    cfg_rnd = cfg.model_copy(update={"mode": "random"})

    x_sim, df_sim = SyntheticDataGenerator(cfg_sim).generate(x_real, y_real)
    x_sim_repeat, df_sim_repeat = SyntheticDataGenerator(cfg_sim).generate(
        x_real, y_real
    )
    hash_1 = compute_sample_hash(x_sim, df_sim)
    hash_2 = compute_sample_hash(x_sim_repeat, df_sim_repeat)
    assert hash_1 == hash_2, "Нарушена воспроизводимость по зерну!"

    _, df_rnd = SyntheticDataGenerator(cfg_rnd).generate()

    # Сохранение эталонного generator_config.json
    (cfg.report_dir / "generator_config.json").write_text(
        cfg_sim.model_dump_json(indent=2), encoding="utf-8"
    )

    # 3. Расчёт мер отличия PSI и KS по всем 10 признакам профиля P2
    rows = []
    for mode_name, df_syn in [("similar", df_sim), ("random", df_rnd)]:
        for feat in FEATURE_COLS:
            exp_arr = df_real[feat].to_numpy()
            act_arr = df_syn[feat].to_numpy()
            psi_v = compute_psi(exp_arr, act_arr)
            ks_v = compute_ks(exp_arr, act_arr)
            rows.append(
                {
                    "mode": mode_name,
                    "feature": feat,
                    "real_mean": round(float(exp_arr.mean()), 4),
                    "syn_mean": round(float(act_arr.mean()), 4),
                    "psi": round(psi_v, 4),
                    "ks": round(ks_v, 4),
                }
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(cfg.report_dir / "synthetic_metrics.csv", index=False)

    sim_sub = metrics_df[metrics_df["mode"] == "similar"]
    rnd_sub = metrics_df[metrics_df["mode"] == "random"]

    sim_pass_share = float(((sim_sub["psi"] <= 0.1) & (sim_sub["ks"] <= 0.1)).mean())
    rnd_pass_share = float((rnd_sub["psi"] >= 0.2).mean())
    assert sim_pass_share >= 0.80, (
        f"Критерий 'similar' не выполнен: {sim_pass_share:.2f} < 0.80"
    )
    assert rnd_pass_share >= 0.50, (
        f"Критерий 'random' не выполнен: {rnd_pass_share:.2f} < 0.50"
    )

    comp_lines = [
        "| Признак | Реальные (mean) | Similar (mean) | Similar PSI | Similar KS | Random (mean) | Random PSI | Random KS |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for feat in FEATURE_COLS:
        s_r = sim_sub[sim_sub["feature"] == feat].iloc[0]
        r_r = rnd_sub[rnd_sub["feature"] == feat].iloc[0]
        comp_lines.append(
            f"| `{feat}` | {s_r['real_mean']:.4f} | {s_r['syn_mean']:.4f} | {s_r['psi']:.4f} | {s_r['ks']:.4f} | {r_r['syn_mean']:.4f} | {r_r['psi']:.4f} | {r_r['ks']:.4f} |"
        )

    md = f"""# Лабораторная работа №5: Управляемый генератор синтетических данных

## Паспорт отчёта
- **Вариант:** № 15 — «CIFAR-10 шум меток (10–40 %)», профиль P2 (Изображения + табличные статистики)
- **Номер работы:** LAB5 | **Дата:** {date.today().isoformat()} | **Автор:** Полянцев Н.С. (SQuiaet)
- **Хеш коммита:** `{get_git_short_hash()}`
- **SHA-256 эталонной выборки (`mode="similar"`, `seed={cfg.seed}`):** `{hash_1}`

## 1. Схема настроек и управляемые ручки дрейфа
Настройки генератора описаны моделью `Lab5Config` (`src/isdt/configs/lab5.py`) и сохранены в `reports/LAB5/generator_config.json`.
- **Режимы генерации (`src/isdt/data/synthetic_generator.py`):**
  - `similar`: стратифицированный бутстрэп реальных изображений CIFAR-10 с микроаугментациями (горизонтальный флип + гауссовский шум `sigma=0.015`).
  - `random`: равномерный синтетический шум в допустимых пределах ``.
- **4 ручки дрейфа (`DriftKnobs`):** `mean_shift` (сдвиг яркости/средних), `class_shift_factor` (перекос долей классов), `label_flip_rate` (переворот меток для моделирования проблемы варианта 15) и `seasonality_amp` (синусоидальный дрейф яркости по потоку).

## 2. Сравнение режимов с реальными данными (`synthetic_metrics.csv`)
- **Критерий режима `similar`:** `PSI <= 0.1` и `KS <= 0.1` не менее чем по 80% признаков. Фактически выполнено по **{sim_pass_share * 100:.0f}%** признаков (вердикт: **ПРОЙДЕНО**).
- **Критерий режима `random`:** `PSI >= 0.2` не менее чем по 50% признаков. Фактически выполнено по **{rnd_pass_share * 100:.0f}%** признаков (вердикт: **ПРОЙДЕНО**).

{chr(10).join(comp_lines)}

## 3. Покрытие тестами и воспроизводимость (`generator_tests.log`)
- **Воспроизводимость:** два независимых запуска с `seed={cfg.seed}` сформировали идентичный SHA-256 хеш `{hash_1}`.
- **Покрытие кода (`pytest-cov`):** суммарное покрытие модулей генератора, дрейфа и конфигурации составило **{cov_pct}%** при обязательном пороге `>= 80%` (все тесты зелёные).

## 4. Выводы
1. **Статистическое сходство в режиме `similar`:** по **{sim_pass_share * 100:.0f}%** признаков `PSI` и `KS` не превышают порог `0.1`, что позволяет использовать генератор как источник реалистичного потока в ЛАБ 6–8 (`scripts/run_lab5.py`).
2. **Контраст режима `random`:** по **{rnd_pass_share * 100:.0f}%** признаков `PSI` превышает `0.2`, что обеспечивает надёжную генерацию чужеродных данных для тестирования валидатора (`scripts/run_lab5.py`).
3. **Тестовое покрытие:** автотесты `pytest` проверяют все 4 ручки дрейфа, негативные конфигурации и детерминизм с покрытием **{cov_pct}%** (`scripts/run_lab5.py`).
"""
    (cfg.report_dir / "lab5_report.md").write_text(md, encoding="utf-8")
