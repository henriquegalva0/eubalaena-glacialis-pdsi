"""Avaliação congelada da cascata em 26/09/2014 UTC (NE Offshore, NOAA)."""

import argparse
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
import torch

from .cascade import SCORE_FEATURES, candidate_times, label_candidates, score_features
from .cnn import load_checkpoint
from .events import detect_peaks, match_one_to_one
from .long_recording import score_stream
from .operating_curve import moving_average
from .sbnms_test import code_sha256, file_sha256


ROOT = Path("artifacts/rodada_final")
PROTOCOL = ROOT / "protocolo.json"
SECONDS_PER_DAY = 86_400
SCORE_RATE = 10_000
SOURCE_SECONDS = 7_200
COLUMNS = ["Start_DateTime_ISO8601", "End_DateTime_ISO8601", "Detection_Confidence"]


def frozen_protocol():
    recorded = subprocess.check_output(["git", "show", f"HEAD:{PROTOCOL.as_posix()}"])
    if recorded.replace(b"\r\n", b"\n") != PROTOCOL.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("O protocolo local difere da versão registrada em Git.")
    protocol = json.loads(recorded)
    for path, expected in protocol["code_sha256"].items():
        if code_sha256(path) != expected:
            raise ValueError(f"Código alterado depois do congelamento: {path}")
    for path, expected in protocol["models_sha256"].items():
        if file_sha256(path) != expected:
            raise ValueError(f"Modelo alterado depois do congelamento: {path}")
    return protocol


def download_one(entry, directory):
    target = directory / entry["file"]
    if not target.is_file() or target.stat().st_size != entry["bytes"]:
        partial = target.with_suffix(target.suffix + ".part")
        for attempt in range(3):
            try:
                with urlopen(entry["url"], timeout=60) as source, partial.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                if partial.stat().st_size != entry["bytes"]:
                    raise OSError(f"Download incompleto: {target.name}")
                partial.replace(target)
                break
            except (OSError, URLError):
                if attempt == 2:
                    raise
    print(f"Arquivo conferido: {target.name}", flush=True)
    return target.name, file_sha256(target)


def download(protocol, directory):
    directory.mkdir(parents=True, exist_ok=True)
    files = [*protocol["audio"], protocol["annotations"]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        hashes = dict(pool.map(lambda entry: download_one(entry, directory), files))
    (ROOT / "dados_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")


def source_intervals(protocol):
    day_start = pd.Timestamp(protocol["day_start_utc"])
    spans = []
    for source in protocol["audio"]:
        origin = (pd.Timestamp(source["start_utc"]) - day_start).total_seconds()
        left = max(0, origin)
        right = min(SECONDS_PER_DAY, origin + SOURCE_SECONDS)
        if left < right:
            if spans and spans[-1][2] > left:
                raise ValueError("O manifesto contém intervalos sobrepostos.")
            spans.append((origin, left, right))
    return spans


def truth_in_coverage(raw, day_start, spans):
    raw = raw.drop_duplicates(COLUMNS)
    if not set(raw["Detection_Confidence"]) <= {"Detected", "Possibly_Detected"}:
        raise ValueError("Valor de confiança ausente ou desconhecido.")
    if not raw["Species"].eq("RIWH").all():
        raise ValueError("O registro contém anotações de outra espécie.")
    start = pd.to_datetime(raw[COLUMNS[0]], format="ISO8601", utc=True)
    end = pd.to_datetime(raw[COLUMNS[1]], format="ISO8601", utc=True)
    if start.isna().any() or end.isna().any() or (end < start).any():
        raise ValueError("Intervalo de anotação inválido.")
    offset = ((start + (end - start) / 2) - pd.Timestamp(day_start)).dt.total_seconds()
    observed = np.zeros(len(raw), dtype=bool)
    for _, left, right in spans:
        observed |= (offset >= left) & (offset < right)
    truth = pd.DataFrame({"timestamp": offset[observed],
                          "uncertain": raw.loc[observed, "Detection_Confidence"].eq("Possibly_Detected")})
    in_gaps = (offset >= 0) & (offset < SECONDS_PER_DAY) & ~observed
    return truth.sort_values("timestamp").reset_index(drop=True), int(in_gaps.sum())


def proposals(table, protocol, models):
    cnn = moving_average(table["cnn"].to_numpy(dtype=float))
    template = table["molde"].to_numpy(dtype=float)
    variants = {}
    for name, scores in (("cnn", cnn), ("molde", template)):
        config = protocol[name]
        times, values = detect_peaks(scores, config["threshold"], config["min_gap_s"])
        variants[name] = pd.DataFrame({"timestamp": times, "score": values})
    for config in protocol["cascades"]:
        name = config["name"]
        times = candidate_times(cnn, template, config["threshold_cnn"], config["threshold_template"])
        features = score_features(times, cnn, template)
        values = models[name].predict_proba(features[SCORE_FEATURES])[:, 1] if len(times) else np.empty(0)
        events = pd.DataFrame({"timestamp": times, "score": values})
        if name == "fusao":
            variants["uniao"] = events
        variants[name] = events.loc[values >= config["threshold"]]
    return variants


def event_metrics(events, truth, seconds, tolerance):
    times = events["timestamp"].to_numpy(dtype=float)
    labels = label_candidates(times, truth, tolerance=tolerance)
    true = truth.loc[~truth["uncertain"], "timestamp"].to_numpy(dtype=float)
    tp = int((labels == 1).sum())
    fp = int((labels == 0).sum())
    return {"tp": tp, "fn": len(true) - tp, "fp": fp, "possible": int((labels == -1).sum()),
            "candidates": len(events), "recall": tp / len(true) if len(true) else None,
            "false_alarms_h": fp * 3600 / seconds, "candidates_h": len(events) * 3600 / seconds}, labels


def hourly_rows(events, labels, truth, spans):
    times = events["timestamp"].to_numpy(dtype=float)
    rows = []
    for hour in range(24):
        start = hour * 3600
        end = start + 3600
        inside = (times >= start) & (times < end)
        n_true = ((truth["timestamp"] >= start) & (truth["timestamp"] < end) & ~truth["uncertain"]).sum()
        coverage = sum(max(0, min(end, right) - max(start, left)) for _, left, right in spans)
        rows.append({"hour_utc": hour, "audio_s": coverage, "confirmed": int(n_true),
                     "tp": int((labels[inside] == 1).sum()), "fp": int((labels[inside] == 0).sum()),
                     "candidates": int(inside.sum())})
    return pd.DataFrame(rows)


def rank_curve(variants, truth, seconds, protocol):
    rows = []
    max_candidates = int(protocol["curve_max_candidates_h"] * seconds / 3600)
    for name, raw in variants.items():
        ranking = raw.sort_values("score", ascending=False, kind="stable")
        values = ranking["score"].to_numpy()
        bounds = np.flatnonzero(np.r_[values[:-1] != values[1:], True]) + 1 if len(values) else []
        for end in bounds:
            if end > max_candidates:
                break
            current = ranking.iloc[:end]
            point, _ = event_metrics(current, truth, seconds, protocol["tolerance_s"])
            rows.append({"variant": name, "threshold": float(values[end - 1]), **point})
    return pd.DataFrame(rows)


def evaluate(protocol, directory):
    out = ROOT / "resultado"
    if (out / "resumo.json").exists():
        raise FileExistsError(f"A rodada já tem um resultado em {out}.")
    manifest = json.loads((ROOT / "dados_sha256.json").read_text(encoding="utf-8"))
    for entry in [*protocol["audio"], protocol["annotations"]]:
        if file_sha256(directory / entry["file"]) != manifest[entry["file"]]:
            raise ValueError(f"Arquivo de entrada diferente da aquisição: {entry['file']}")
    spans = source_intervals(protocol)
    seconds = sum(right - left for _, left, right in spans)
    truth, outside = truth_in_coverage(pd.read_csv(directory / protocol["annotations"]["file"]),
                                       protocol["day_start_utc"], spans)
    model = load_checkpoint(Path(protocol["cnn"]["model"]))
    cascades = {config["name"]: joblib.load(config["model"]) for config in protocol["cascades"]}
    out.mkdir(parents=True, exist_ok=True)
    full_cnn = []
    results = {}
    coverage_rows = []
    windows = 0
    score_seconds = 0.0
    begin = time.perf_counter()
    for source, (origin, left, right) in zip(protocol["audio"], spans, strict=True):
        path = directory / source["file"]
        began_scoring = time.perf_counter()
        table, rate, duration = score_stream([path], model, block_seconds=300)
        score_seconds += time.perf_counter() - began_scoring
        if rate != SCORE_RATE or duration != SOURCE_SECONDS:
            raise ValueError(f"Formato de áudio inesperado em {path}: {rate} Hz, {duration} s")
        windows += int(table["center_s"].between(left - origin, right - origin, inclusive="left").sum())
        coverage_rows.append({"file": path.name, "start_s": origin, "left_s": left,
                              "right_s": right, "covered_s": right - left})
        for name, events in proposals(table, protocol, cascades).items():
            events = events.assign(timestamp=events["timestamp"] + origin)
            events = events.loc[events["timestamp"].between(left, right, inclusive="left")]
            results.setdefault(name, []).append(events)
        # A curva descritiva pode baixar o limiar da CNN e da fusão já pontuadas.
        series = moving_average(table["cnn"].to_numpy(dtype=float))
        centers, values = detect_peaks(series, 0.40, protocol["cnn"]["min_gap_s"])
        ranked = pd.DataFrame({"timestamp": centers + origin, "score": values})
        full_cnn.append(ranked.loc[ranked["timestamp"].between(left, right, inclusive="left")])
        print(f"Áudio pontuado: {path.name}", flush=True)

    target = truth.loc[~truth["uncertain"], "timestamp"].to_numpy(dtype=float)
    summaries, found = [], {}
    for name, frames in results.items():
        events = pd.concat(frames, ignore_index=True)
        counts, labels = event_metrics(events, truth, seconds, protocol["tolerance_s"])
        events.assign(label=labels).to_csv(out / f"eventos_{name}.csv", index=False)
        hourly_rows(events, labels, truth, spans).to_csv(out / f"por_hora_{name}.csv", index=False)
        hits = match_one_to_one(events["timestamp"], target, tolerance=protocol["tolerance_s"])
        found[name] = set(hits[hits >= 0])
        summaries.append({"variant": name, **counts})
    scores = pd.DataFrame(summaries)
    scores.to_csv(out / "resultado.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(out / "cobertura.csv", index=False)
    rank_curve({"cnn": pd.concat(full_cnn), "fusao": pd.concat(results["uniao"])},
               truth, seconds, protocol).to_csv(out / "curva_exploratoria.csv", index=False)
    report = {"hours": seconds / 3600, "gap_s": SECONDS_PER_DAY - seconds, "windows": windows,
              "confirmed": len(target), "possible": int(truth["uncertain"].sum()),
              "annotations_in_gaps": outside, "score_seconds": score_seconds,
              "total_seconds": time.perf_counter() - begin,
              "paired": {name: {"gained": len(ids - found["cnn"]), "lost": len(found["cnn"] - ids)}
                         for name, ids in found.items() if name in cascades}}
    (out / "resumo.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(scores.round(3).to_string(index=False))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baixar", "avaliar"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    protocol = frozen_protocol()
    torch.set_num_threads(4)
    if args.stage == "baixar":
        download(protocol, args.data)
    else:
        evaluate(protocol, args.data)


if __name__ == "__main__":
    main()
