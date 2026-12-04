"""Teste da cascata em um dia novo: SBNMS (Stellwagen Bank), 27/01/2008, 24 h locais (UTC-5).

Implantação nunca usada no projeto (MARU a 78 m, 2 kHz, 96 arquivos de 15 min). Escolhida antes
do desenvolvimento da cascata por critério objetivo: implantação não usada, 24 h contínuas
anotadas por inteiro, mais chamadas confirmadas entre as candidatas.

Etapas: protocolo → baixar → pontuar (python -m src.long_recording score) → avaliar.
A avaliação só roda com o protocolo commitado e o código inalterado.
"""
import argparse
import hashlib
import json
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import wavfile

from .cascade import AudioTimeline, SCORE_FEATURES, VARIANTS, candidate_table, candidate_times, label_candidates
from .events import TOLERANCE, detect_peaks
from .operating_curve import moving_average

ROOT = Path("artifacts/sbnms")
PROTOCOL = ROOT / "protocolo.json"
PREFIX = "nefsc/products/detections/nefsc_baleen/nefsc_sbnms_200712_nopp1_ch10_20080127_narw/"
BUCKET = "https://storage.googleapis.com/noaa-passive-bioacoustic/"
LOG_NAME = "NEFSC_SBNMS_200712_NOPP1_CH10_20080127_upcall-detection-log.csv"
DAY_START = "2008-01-27T05:00:00Z"  # 00:00 local (UTC-5), início do primeiro arquivo
CODE = ["src/cascade.py", "src/sbnms_test.py", "src/events.py", "src/long_recording.py", "src/operating_curve.py",
        "src/preprocessing.py", "src/cnn.py", "src/template_detector.py", "src/continuous.py"]
SINGLE_STAGE = [{"variant": "cnn_media_5", "threshold": 0.52, "min_gap_s": 3.0},
                {"variant": "molde_2d", "threshold": 0.27, "min_gap_s": 10.0}]


def code_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audio_paths(data):
    paths = sorted(data.glob("SBNMS_20080127_*_CH10.wav"))
    if len(paths) != 96:
        raise ValueError(f"Esperados 96 arquivos de 15 min, encontrados {len(paths)}")
    for index, path in enumerate(paths):
        stamp = re.search(r"_(\d{6})_CH10", path.name)[1]
        if int(stamp[:2]) * 3600 + int(stamp[2:4]) * 60 + int(stamp[4:]) != index * 900:
            raise ValueError(f"Arquivo fora da sequência de 15 min: {path.name}")
    return paths


# ----------------------------------------------------------------- protocolo
def write_protocol():
    development = json.loads(Path("artifacts/cascata/desenvolvimento.json").read_text(encoding="utf-8"))
    ranked = sorted(development["variants"].items(),
                    key=lambda item: (-item[1]["pooled_oof"]["recall"], len(item[1]["features"])))
    primary_name = ranked[0][0]
    cascade = [{"variant": name, "features": info["features"], "threshold": info["threshold"],
                "model": f"artifacts/cascata/modelo_{name}.joblib",
                "model_sha256": file_sha256(f"artifacts/cascata/modelo_{name}.joblib"),
                "development": {"pooled_oof": info["pooled_oof"], "per_site": info["per_site"]}}
               for name, info in ranked]
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "objective": "Testar uma vez, num dia novo, se a cascata (candidatos da CNN ou do molde + classificador) "
                     "recupera mais chamadas que a CNN sozinha com o mesmo orçamento de falsos alarmes.",
        "test_day_choice": "Escolhido antes do desenvolvimento da cascata: implantação nunca usada (SBNMS 2008, MARU "
                           "a 78 m), 24 h contínuas anotadas por inteiro, mais chamadas confirmadas entre as "
                           "implantações não usadas (129 confirmadas e 55 possíveis em 14 horas).",
        "overlap_note": "O conjunto C inclui clipes negativos da mesma implantação SBNMS, inclusive deste dia. C nunca "
                        "entrou em treino nem em ajuste; a CNN, o molde e a cascata não viram este áudio.",
        "development_data": "24 h da NOAA já avaliadas (Nantucket, Hatteras, Brunswick); Georges Bank 27/06/2018 "
                            "fica como referência histórica e não entrou no desenvolvimento da cascata.",
        "test_data": {"prefix": BUCKET + PREFIX, "files": "96 WAV de 15 min, SBNMS_20080127_HHMMSS_CH10.wav",
                      "recording_start_utc": DAY_START, "file_times": "hora local UTC-5 nos nomes",
                      "annotations": "centro = ponto médio entre início e fim; 'Detected' confirmada, "
                                     "'Possibly_Detected' possível; duplicatas removidas; janela [0, 24 h)"},
        "stage1": development["stage1"],
        "budget_fp_h": development["budget_fp_h"],
        "primary": cascade[0],
        "cascade_comparators": cascade[1:],
        "single_stage_comparators": SINGLE_STAGE,
        "matching": f"um a um, a até {TOLERANCE} s do centro anotado; chamadas possíveis fora do recall e "
                    "detecções pareadas só com elas não contam como falso alarme",
        "selection_rule": "Etapa 1: menor taxa de candidatos com cobertura >= 90% nas 24 h de desenvolvimento. "
                          "Etapa 2: regressão logística; limiar com maior recall e até 10 falsos alarmes/h nas "
                          "predições fora da amostra (deixa um local de fora) das 24 h; principal = maior recall "
                          "nessas predições, empate pelo menor número de atributos.",
        "report": ["recall, falsos alarmes/h, candidatos/h por variante",
                   "acertos/total, falsos alarmes e candidatos por hora",
                   "cobertura da etapa 1 (teto de recall da cascata)",
                   "tempo de processamento"],
        "code_sha256": {path: code_sha256(path) for path in CODE},
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(json.dumps(protocol, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    print(f"Principal: {primary_name}, limiar {cascade[0]['threshold']:.3f}; etapa 1 {development['stage1']}")


# -------------------------------------------------------------------- baixar
def download(data):
    data.mkdir(parents=True, exist_ok=True)
    listing = json.loads(urllib.request.urlopen(
        f"https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o?prefix={PREFIX}"
        "&fields=items(name,size)&maxResults=5000").read())["items"]
    wanted = [item for item in listing if item["name"].endswith(".wav") or item["name"].endswith(LOG_NAME)]

    def fetch(item):
        target = data / Path(item["name"]).name
        if not target.exists() or target.stat().st_size != int(item["size"]):
            urllib.request.urlretrieve(BUCKET + item["name"], target)
        return target

    with ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(fetch, wanted))
    paths = audio_paths(data)
    for path in paths:
        rate, samples = wavfile.read(path, mmap=True)
        if rate != 2000 or len(samples) != 900 * rate:
            raise ValueError(f"Formato inesperado: {path.name}")
    hashes = {path.name: file_sha256(path) for path in files}
    (ROOT / "dados_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"{len(paths)} arquivos de áudio e o registro de anotações conferidos", flush=True)


# ------------------------------------------------------------------- avaliar
def require_versioned_protocol():
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(PROTOCOL)], capture_output=True)
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(PROTOCOL)])
    if tracked.returncode != 0 or clean.returncode != 0:
        raise SystemExit("O protocolo precisa estar commitado e sem alterações antes da avaliação.")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    changed = [p for p, digest in protocol["code_sha256"].items() if code_sha256(p) != digest]
    changed += [c["model"] for c in [protocol["primary"], *protocol["cascade_comparators"]]
                if file_sha256(c["model"]) != c["model_sha256"]]
    if changed:
        raise SystemExit(f"Alterado depois do protocolo: {changed}")
    return protocol


def load_annotations(data, duration):
    raw = pd.read_csv(data / LOG_NAME).drop_duplicates(
        subset=["Start_DateTime_ISO8601", "End_DateTime_ISO8601", "Detection_Confidence"])
    start = pd.to_datetime(raw["Start_DateTime_ISO8601"], utc=True)
    end = pd.to_datetime(raw["End_DateTime_ISO8601"], utc=True)
    offset = ((start + (end - start) / 2) - pd.Timestamp(DAY_START)).dt.total_seconds()
    keep = (offset >= 0) & (offset < duration)
    return pd.DataFrame({"timestamp": offset[keep].to_numpy(),
                         "uncertain": raw.loc[keep, "Detection_Confidence"].eq("Possibly_Detected").to_numpy()})


def summarize(name, times, labels, n_confirmed, hours):
    tp, fp = int((labels == 1).sum()), int((labels == 0).sum())
    return {"variant": name, "recall": tp / n_confirmed, "tp": tp, "fn": n_confirmed - tp, "fp": fp,
            "ignored_uncertain": int((labels == -1).sum()), "false_alarms_per_hour": fp / hours,
            "candidates_per_hour": len(times) / hours}


def hourly(times, labels, truth):
    confirmed = truth.loc[~truth["uncertain"], "timestamp"].to_numpy()
    rows = []
    for hour in range(24):
        inside = (times >= hour * 3600) & (times < (hour + 1) * 3600)
        rows.append({"hour_local": hour, "confirmed": int(((confirmed >= hour * 3600)
                                                            & (confirmed < (hour + 1) * 3600)).sum()),
                     "found": int((labels[inside] == 1).sum()), "false_alarms": int((labels[inside] == 0).sum()),
                     "candidates": int(inside.sum())})
    return pd.DataFrame(rows)


def run_evaluation(data):
    protocol = require_versioned_protocol()
    windows = pd.read_csv(ROOT / "pontuacao" / "janelas.csv")
    cost = json.loads((ROOT / "pontuacao" / "custo_processamento.json").read_text(encoding="utf-8"))
    hours = cost["audio_hours"]
    truth = load_annotations(data, hours * 3600)
    n_confirmed = int((~truth["uncertain"]).sum())
    cnn = moving_average(windows["cnn"].to_numpy(dtype=np.float64))
    template = windows["molde"].to_numpy(dtype=np.float64)
    out = ROOT / "resultado"
    out.mkdir(parents=True, exist_ok=True)
    rows, hourly_tables = [], {}

    for config in protocol["single_stage_comparators"]:
        series = cnn if config["variant"] == "cnn_media_5" else template
        times, _ = detect_peaks(series, config["threshold"], config["min_gap_s"])
        labels = label_candidates(times, truth)
        rows.append({**summarize(config["variant"], times, labels, n_confirmed, hours), "kind": "uma etapa"})
        hourly_tables[config["variant"]] = hourly(times, labels, truth)

    stage1 = protocol["stage1"]
    times = candidate_times(cnn, template, stage1["limiar_cnn"], stage1["limiar_molde"])
    table = candidate_table(times, cnn, template, AudioTimeline(audio_paths(data)))
    labels = label_candidates(times, truth)
    table["label"] = labels
    table.to_csv(out / "candidatos.csv", index=False)
    rows.append({**summarize("etapa1_cobertura", times, labels, n_confirmed, hours), "kind": "teto"})
    for config in [protocol["primary"], *protocol["cascade_comparators"]]:
        model = joblib.load(config["model"])
        probability = model.predict_proba(table[config["features"]])[:, 1]
        keep = probability >= config["threshold"]
        rows.append({**summarize(config["variant"], times[keep], labels[keep], n_confirmed, hours),
                     "kind": "cascata", "primary": config is protocol["primary"]})
        hourly_tables[config["variant"]] = hourly(times[keep], labels[keep], truth)
    result = pd.DataFrame(rows)
    result.to_csv(out / "resultado.csv", index=False)
    for name, frame in hourly_tables.items():
        frame.to_csv(out / f"por_hora_{name}.csv", index=False)
    (out / "resumo.json").write_text(json.dumps({"hours": hours, "confirmed": n_confirmed,
                                                 "possible": int(truth["uncertain"].sum()),
                                                 "processing": cost}, indent=2), encoding="utf-8")
    print(result.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Teste da cascata no SBNMS (27/01/2008).")
    parser.add_argument("stage", choices=("protocolo", "baixar", "avaliar"))
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    {"protocolo": lambda: write_protocol(), "baixar": lambda: download(args.data),
     "avaliar": lambda: run_evaluation(args.data)}[args.stage]()


if __name__ == "__main__":
    main()
