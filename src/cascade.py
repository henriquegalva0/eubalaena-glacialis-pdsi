"""Cascata em duas etapas: candidatos sensíveis (CNN ou molde) e um classificador que decide.

Etapa 1: picos da CNN suavizada OU do molde 2D acima de limiares permissivos; picos a menos de
`MERGE_S` segundos viram um só candidato (vale o horário do pico da CNN, se houver).
Etapa 2: regressão logística sobre atributos de cada candidato:
  - fusão: maior score da CNN suavizada e do molde a até 1 s do candidato;
  - fusão + contorno: os dois scores mais duração, frequências inicial e final, inclinação,
    regularidade (R²) e energia do contorno do chamado em relação ao fundo.

Uso (desenvolvimento nas 24 h da NOAA já avaliadas):
  python -m src.cascade desenvolver --data <pasta noaa_nefsc>
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .events import FIRST_CENTER, STEP, TOLERANCE, detect_peaks, match_one_to_one
from .operating_curve import load_window_scores, moving_average
from .preprocessing import (BAND_MASK, CONTOUR_MASK, FREQUENCIES, HOP_SAMPLES, SAMPLE_RATE, CLIP_SAMPLES,
                            denoised_spectrogram, mono_float, resample, stft_power)

GAP_S = 3.0
MERGE_S = 1.0
BUDGET = 10
COVERAGE_TARGET = 0.90
STAGE1_CNN = (0.30, 0.35, 0.40, 0.45, 0.52)
STAGE1_TEMPLATE = (0.20, 0.22, 0.24, 0.26, 0.28, 1.01)  # 1.01 = sem candidatos do molde
SCORE_FEATURES = ["cnn", "molde"]
CONTOUR_FEATURES = ["duracao_s", "f_inicio_hz", "f_fim_hz", "inclinacao_hz_s", "regularidade_r2", "energia_db"]
VARIANTS = {"fusao": SCORE_FEATURES, "fusao_contorno": SCORE_FEATURES + CONTOUR_FEATURES}
ACTIVE_DB = 6.0
OUT = Path("artifacts/cascata")


# ------------------------------------------------------------------ etapa 1
def candidate_times(cnn_smooth, template, threshold_cnn, threshold_template, gap=GAP_S, merge=MERGE_S):
    from_cnn, _ = detect_peaks(cnn_smooth, threshold_cnn, gap)
    from_template, _ = detect_peaks(template, threshold_template, gap)
    times = np.concatenate([from_cnn, from_template])
    is_cnn = np.r_[np.ones(len(from_cnn), bool), np.zeros(len(from_template), bool)]
    order = np.argsort(times, kind="stable")
    times, is_cnn = times[order], is_cnn[order]
    merged, group = [], []
    for time, cnn in zip(times, is_cnn):
        if group and time - group[0][0] > merge:
            merged.append(_representative(group))
            group = []
        group.append((time, cnn))
    if group:
        merged.append(_representative(group))
    return np.array(merged, dtype=np.float64)


def _representative(group):
    cnn = [time for time, is_cnn in group if is_cnn]
    return cnn[0] if cnn else group[0][0]


def score_features(times, cnn_smooth, template):
    centers = FIRST_CENTER + np.arange(len(cnn_smooth)) * STEP
    rows = []
    for time in times:
        near = np.abs(centers - time) <= 1.0
        rows.append({"cnn": float(cnn_smooth[near].max()), "molde": float(template[near].max())})
    return pd.DataFrame(rows, columns=SCORE_FEATURES)


# ----------------------------------------------------------------- contorno
def contour_features(windows):
    """Atributos do contorno em janelas de 3 s centradas no candidato (1 kHz)."""
    spectra = denoised_spectrogram(stft_power(windows))[:, CONTOUR_MASK, :]
    freqs = FREQUENCIES[BAND_MASK][CONTOUR_MASK]
    frame_time = (np.arange(spectra.shape[2]) * HOP_SAMPLES + 128) / SAMPLE_RATE  # centro de cada quadro
    central = np.abs(frame_time - 1.5) <= 1.0
    rows = []
    for spectrum in spectra:
        ridge_bin = spectrum.argmax(axis=0)
        energy = spectrum.max(axis=0)
        # o máximo por quadro já fica alguns dB acima de zero só por ruído: o limiar é relativo
        # à mediana desses máximos na janela
        floor = np.median(energy)
        energy = energy - floor
        active = (energy >= ACTIVE_DB) & central
        start, length = _longest_run(active, allow_gap=1)
        if length < 3:
            rows.append({"duracao_s": length * HOP_SAMPLES / SAMPLE_RATE, "f_inicio_hz": 0.0, "f_fim_hz": 0.0,
                         "inclinacao_hz_s": 0.0, "regularidade_r2": 0.0,
                         "energia_db": float(energy[central].mean())})
            continue
        span = slice(start, start + length)
        t, f = frame_time[span], freqs[ridge_bin[span]]
        slope, intercept = np.polyfit(t, f, 1)
        residual = f - (slope * t + intercept)
        variance = np.sum((f - f.mean()) ** 2)
        rows.append({"duracao_s": length * HOP_SAMPLES / SAMPLE_RATE,
                     "f_inicio_hz": float(np.median(f[:3])), "f_fim_hz": float(np.median(f[-3:])),
                     "inclinacao_hz_s": float(slope),
                     "regularidade_r2": float(1 - np.sum(residual ** 2) / variance) if variance > 0 else 0.0,
                     "energia_db": float(energy[span].mean())})
    return pd.DataFrame(rows, columns=CONTOUR_FEATURES)


def _longest_run(mask, allow_gap=1):
    best_start, best_len, start, gap = 0, 0, None, 0
    for index, value in enumerate(np.r_[mask, False, False]):
        if value:
            if start is None:
                start = index
            gap = 0
        elif start is not None:
            gap += 1
            if gap > allow_gap:
                length = index - gap + 1 - start
                if length > best_len:
                    best_start, best_len = start, length
                start, gap = None, 0
    return best_start, best_len


class AudioTimeline:
    """Arquivos WAV consecutivos vistos como uma linha do tempo contínua a 1 kHz."""

    def __init__(self, paths):
        self.paths, self.starts, self.cache = list(paths), [], {}
        offset = 0.0
        for path in self.paths:
            rate, data = wavfile.read(path, mmap=True)
            self.starts.append(offset)
            offset += len(data) / rate
        self.duration = offset

    def _audio(self, index):
        if index not in self.cache:
            if len(self.cache) > 2:
                self.cache.pop(next(iter(self.cache)))
            rate, data = wavfile.read(self.paths[index])
            self.cache[index] = resample(mono_float(data), rate).astype(np.float32)
        return self.cache[index]

    def window(self, center):
        start = min(max(center - 1.5, 0.0), self.duration - CLIP_SAMPLES / SAMPLE_RATE)
        pieces, need, cursor = [], CLIP_SAMPLES, start
        index = int(np.searchsorted(self.starts, cursor, side="right") - 1)
        while need > 0 and index < len(self.paths):
            audio = self._audio(index)
            first = int(round((cursor - self.starts[index]) * SAMPLE_RATE))
            piece = audio[first:first + need]
            pieces.append(piece)
            need -= len(piece)
            cursor = self.starts[index] + (first + len(piece)) / SAMPLE_RATE
            index += 1
        out = np.concatenate(pieces)
        return np.pad(out, (0, CLIP_SAMPLES - len(out)))


def candidate_table(times, cnn_smooth, template, timeline):
    table = score_features(times, cnn_smooth, template)
    if len(times):
        windows = np.stack([timeline.window(time) for time in times])
        table = pd.concat([table, contour_features(windows)], axis=1)
    else:
        table = table.reindex(columns=SCORE_FEATURES + CONTOUR_FEATURES)
    table.insert(0, "t", times)
    return table


# --------------------------------------------------------------- avaliação
def label_candidates(times, truth, tolerance=TOLERANCE):
    """1 = pareia com chamada confirmada; 0 = falso alarme; -1 = pareia só com chamada possível."""
    confirmed = truth.loc[~truth["uncertain"], "timestamp"].to_numpy()
    uncertain = truth.loc[truth["uncertain"], "timestamp"].to_numpy()
    pairs = match_one_to_one(times, confirmed, tolerance)
    labels = np.where(pairs >= 0, 1, 0)
    rest = np.flatnonzero(pairs < 0)
    possible = match_one_to_one(times[rest], uncertain, tolerance) >= 0
    labels[rest[possible]] = -1
    return labels


def operating_point(probabilities, labels, n_confirmed, hours, budget=BUDGET):
    """Maior recall com até `budget` falsos alarmes/h; devolve limiar, recall, FA/h e candidatos/h."""
    order = np.argsort(-probabilities, kind="stable")
    p, y = probabilities[order], labels[order]
    tp, fp, kept = np.cumsum(y == 1), np.cumsum(y == 0), np.arange(1, len(y) + 1)
    last = np.r_[p[1:] != p[:-1], True]  # só cortes entre scores distintos
    ok = last & (fp / hours <= budget)
    if not ok.any():
        return {"threshold": 1.01, "recall": 0.0, "false_alarms_per_hour": 0.0, "candidates_per_hour": 0.0}
    best = np.flatnonzero(ok)[np.argmax(tp[ok] - 1e-9 * fp[ok])]
    return {"threshold": float(p[best]), "recall": tp[best] / n_confirmed,
            "false_alarms_per_hour": fp[best] / hours, "candidates_per_hour": kept[best] / hours,
            "tp": int(tp[best]), "fp": int(fp[best])}


def apply_threshold(probabilities, labels, threshold, n_confirmed, hours):
    keep = probabilities >= threshold
    tp, fp = int((labels[keep] == 1).sum()), int((labels[keep] == 0).sum())
    return {"recall": tp / n_confirmed, "tp": tp, "fp": fp, "false_alarms_per_hour": fp / hours,
            "candidates_per_hour": int(keep.sum()) / hours}


def fit(features, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    return model.fit(features, labels)


# ----------------------------------------------------------- desenvolvimento
def develop(data, scores_dir):
    recordings = pd.read_csv(scores_dir / "manifesto_gravacoes.csv")
    annotations = pd.read_csv(data / "annotations.csv", sep=";")
    truth = {name: annotations.loc[annotations["filename"] == name] for name in recordings["filename"]}
    cnn = {k: moving_average(v) for k, v in load_window_scores(scores_dir / "cnn_janelas.csv", recordings).items()}
    template = load_window_scores(scores_dir / "molde_janelas.csv", recordings)
    hours = recordings["duration_s"].sum() / 3600
    n_confirmed = int((~annotations.loc[annotations["filename"].isin(recordings["filename"]), "uncertain"]).sum())
    OUT.mkdir(parents=True, exist_ok=True)

    # Etapa 1: menor número de candidatos com cobertura >= 90% das chamadas confirmadas
    grid = []
    for threshold_cnn in STAGE1_CNN:
        for threshold_template in STAGE1_TEMPLATE:
            found = candidates = 0
            for name in recordings["filename"]:
                times = candidate_times(cnn[name], template[name], threshold_cnn, threshold_template)
                labels = label_candidates(times, truth[name])
                found += int((labels == 1).sum())
                candidates += len(times)
            grid.append({"limiar_cnn": threshold_cnn, "limiar_molde": threshold_template,
                         "cobertura": found / n_confirmed, "candidatos_h": candidates / hours})
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / "etapa1_grade.csv", index=False)
    eligible = grid.loc[grid["cobertura"] >= COVERAGE_TARGET].sort_values(["candidatos_h", "cobertura"],
                                                                          ascending=[True, False])
    stage1 = eligible.iloc[0].to_dict()
    print("Etapa 1 escolhida:", {k: round(v, 3) for k, v in stage1.items()}, flush=True)

    # Tabela de candidatos com atributos
    tables = []
    for record in recordings.itertuples(index=False):
        times = candidate_times(cnn[record.filename], template[record.filename],
                                stage1["limiar_cnn"], stage1["limiar_molde"])
        table = candidate_table(times, cnn[record.filename], template[record.filename],
                                AudioTimeline([data / record.filename]))
        table["label"] = label_candidates(times, truth[record.filename])
        tables.append(table.assign(site=record.site, filename=record.filename))
    candidates = pd.concat(tables, ignore_index=True)
    candidates.to_csv(OUT / "candidatos_desenvolvimento.csv", index=False)
    usable = candidates.loc[candidates["label"] >= 0]
    sites = recordings.groupby("site")["duration_s"].sum() / 3600
    confirmed_by_site = (annotations.merge(recordings[["filename", "site"]])
                         .loc[lambda d: ~d["uncertain"]].groupby("site").size())

    report = {"stage1": stage1, "budget_fp_h": BUDGET, "variants": {}}
    for variant, columns in VARIANTS.items():
        oof = pd.Series(np.nan, index=usable.index)
        per_site = []
        for site in sites.index:
            train, test = usable.loc[usable["site"] != site], usable.loc[usable["site"] == site]
            model = fit(train[columns], train["label"])
            oof.loc[test.index] = model.predict_proba(test[columns])[:, 1]
            # limiar escolhido só nos dois locais de treino (predições fora da amostra deles)
            inner = pd.Series(np.nan, index=train.index)
            for other in sites.index.drop(site):
                a, b = train.loc[train["site"] != other], train.loc[train["site"] == other]
                inner.loc[b.index] = fit(a[columns], a["label"]).predict_proba(b[columns])[:, 1]
            point = operating_point(inner.to_numpy(), train["label"].to_numpy(),
                                    int(confirmed_by_site.drop(site).sum()), sites.drop(site).sum())
            measured = apply_threshold(oof.loc[test.index].to_numpy(), test["label"].to_numpy(), point["threshold"],
                                       int(confirmed_by_site[site]), sites[site])
            per_site.append({"site": site, "threshold": point["threshold"], **measured})
        pooled = operating_point(oof.to_numpy(), usable["label"].to_numpy(), n_confirmed, hours)
        final = fit(usable[columns], usable["label"])
        joblib.dump(final, OUT / f"modelo_{variant}.joblib")
        report["variants"][variant] = {"features": columns, "pooled_oof": pooled, "per_site": per_site,
                                       "threshold": pooled["threshold"]}
        totals = pd.DataFrame(per_site)
        print(f"\n{variant}: limiar (OOF agrupado) {pooled['threshold']:.3f} -> recall {pooled['recall']:.3f}, "
              f"FA/h {pooled['false_alarms_per_hour']:.2f}", flush=True)
        print(totals.round(3).to_string(index=False), flush=True)
        print(f"  soma deixa-um-local-de-fora: {totals['tp'].sum()}/{n_confirmed}, "
              f"FA/h {totals['fp'].sum() / hours:.2f}", flush=True)
    (OUT / "desenvolvimento.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Cascata detector + classificador (desenvolvimento).")
    parser.add_argument("stage", choices=("desenvolver",))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=Path("artifacts/novos_testes/noaa"))
    args = parser.parse_args()
    develop(args.data, args.scores)


if __name__ == "__main__":
    main()
