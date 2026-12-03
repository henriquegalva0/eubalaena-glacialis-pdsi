"""Curva de operação com eventos por pico nos dados de desenvolvimento (24 h da NOAA).

As 24 h já avaliadas (Nantucket, Hatteras e Brunswick) passam a ser desenvolvimento para o
teste de Georges Bank. Este comando reaproveita os scores por janela já salvos, varre variante,
separação mínima entre picos e limiar, e lista o melhor ponto por orçamento de falsos alarmes.
Uso: python -m src.peak_calibration --data <pasta noaa_nefsc>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .events import TOLERANCE, evaluate
from .operating_curve import load_window_scores, moving_average

VARIANTS = {
    "cnn_original": ("cnn", False),
    "cnn_media_5": ("cnn", True),
    "molde_2d": ("molde", False),
}
GAPS = (1.0, 2.0, 3.0, 5.0, 8.0, 10.0)
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.01), 2)
BUDGETS = (1, 2, 5, 10, 25)


def build(recordings, truth, scores, tolerance):
    hours = recordings["duration_s"].sum() / 3600
    rows = []
    for variant, (model, smooth) in VARIANTS.items():
        values = scores[model]
        if smooth:
            values = {name: moving_average(series) for name, series in values.items()}
        for gap in GAPS:
            for threshold in THRESHOLDS:
                rows.append({"variant": variant, "min_gap_s": gap, "threshold": threshold, "hours": hours,
                             **evaluate(values, truth, threshold, gap, hours, tolerance)})
        print(f"  {variant}: pronto", flush=True)
    return pd.DataFrame(rows)


def best_by_budget(curve):
    picks = []
    for (variant, gap), group in curve.groupby(["variant", "min_gap_s"], sort=False):
        for budget in BUDGETS:
            ok = group.loc[group["false_alarms_per_hour"] <= budget]
            if ok.empty:
                continue
            best = ok.sort_values(["recall", "false_alarms_per_hour", "threshold"],
                                  ascending=[False, True, False]).iloc[0]
            picks.append({"budget_fp_h": budget, **best.to_dict()})
    return pd.DataFrame(picks)


def main():
    parser = argparse.ArgumentParser(description="Curva de operação com eventos por pico (desenvolvimento).")
    parser.add_argument("--data", type=Path, required=True, help="Pasta com recordings.csv e annotations.csv")
    parser.add_argument("--scores", type=Path, default=Path("artifacts/novos_testes/noaa"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/georges_bank/desenvolvimento"))
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()
    recordings = pd.read_csv(args.scores / "manifesto_gravacoes.csv")
    annotations = pd.read_csv(args.data / "annotations.csv", sep=";")
    truth = {name: annotations.loc[annotations["filename"] == name] for name in recordings["filename"]}
    scores = {model: load_window_scores(args.scores / f"{model}_janelas.csv", recordings)
              for model in ("cnn", "molde")}
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Desenvolvimento: {len(recordings)} arquivos, {recordings['duration_s'].sum() / 3600:.1f} h, "
          f"tolerância {args.tolerance} s", flush=True)
    curve = build(recordings, truth, scores, args.tolerance)
    suffix = f"tol{args.tolerance:g}".replace(".", "_")
    curve.to_csv(args.output / f"curva_picos_{suffix}.csv", index=False)
    picks = best_by_budget(curve)
    picks.to_csv(args.output / f"pontos_picos_{suffix}.csv", index=False)
    columns = ["variant", "min_gap_s", "threshold", "recall", "false_alarms_per_hour", "candidates_per_hour",
               "tp", "fn", "timestamp_abs_p95_s"]
    print(picks.loc[picks["budget_fp_h"] == 5, columns].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
