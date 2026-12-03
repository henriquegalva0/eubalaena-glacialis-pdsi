"""Teste de 24 h consecutivas em Georges Bank (NOAA NEFSC, 27/06/2018), com protocolo prévio.

Etapas, nesta ordem:
  protocolo  grava artifacts/georges_bank/protocolo.json (configuração escolhida no desenvolvimento)
  baixar     baixa o FLAC de 24 h e o registro de anotações e confere tamanho e SHA-256
  pontuar    pontua o dia inteiro em blocos (CNN e molde 2D)
  avaliar    só roda se o protocolo estiver versionado no git e sem alterações; aplica a
             configuração congelada uma única vez e grava os resultados
"""
import argparse
import hashlib
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .events import TOLERANCE, detect_peaks, evaluate, match_one_to_one
from .operating_curve import aggregate_at_threshold, moving_average

ROOT = Path("artifacts/georges_bank")
PROTOCOL = ROOT / "protocolo.json"
BUCKET = ("https://storage.googleapis.com/noaa-passive-bioacoustic/nefsc/products/detections/nefsc_baleen/"
          "nefsc_georges-bank_201806_wat-hz_narw/")
AUDIO_URL = BUCKET + "ancillary/source-audio/WAT_HZ_04_180627_000000_df100.x.flac"
LOG_URL = BUCKET + "data/NEFSC_GEORGES-BANK_201806_WAT-HZ_upcall-detection-log.csv"
AUDIO_BYTES = 156_882_756
DAY_START = "2018-06-27T00:00:00Z"
CODE = ["src/events.py", "src/long_recording.py", "src/georges_bank.py", "src/operating_curve.py",
        "src/preprocessing.py", "src/cnn.py", "src/template_detector.py", "src/continuous.py"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_sha256(path):
    """SHA-256 do texto com quebras de linha normalizadas (o git pode trocar LF por CRLF)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ----------------------------------------------------------------- protocolo
def write_protocol(development):
    points = pd.read_csv(development / "pontos_picos_tol1.csv")
    budget = 10
    at_budget = points.loc[points["budget_fp_h"] == budget]
    order = ["recall", "false_alarms_per_hour", "min_gap_s", "threshold"]
    ranked = at_budget.sort_values(order, ascending=[False, True, False, False])
    variants = []
    for variant, group in ranked.groupby("variant", sort=False):
        best = group.iloc[0]
        variants.append({
            "variant": variant, "min_gap_s": float(best["min_gap_s"]), "threshold": float(best["threshold"]),
            "development": {key: float(best[key]) for key in
                            ("recall", "false_alarms_per_hour", "candidates_per_hour", "timestamp_abs_p95_s")},
        })
    primary = variants[0]
    frozen = json.loads(Path("artifacts/protocolo_teste.json").read_text(encoding="utf-8"))
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "objective": "Medir a transferência da configuração escolhida no desenvolvimento para 24 h consecutivas "
                     "de outro local, data e equipamento (HARP a 845 m), uma única vez.",
        "development_data": "NOAA NEFSC já avaliada: Nantucket, Hatteras e Brunswick, 96 arquivos de 15 min (24 h). "
                            "Usada para escolher variante, separação de picos e limiar; deixa de ser teste.",
        "selection_rule": f"Maior recall com até {budget} falsos alarmes/h nas 24 h de desenvolvimento; "
                          "empate: menos falsos alarmes, maior separação, maior limiar.",
        "test_data": {
            "audio_url": AUDIO_URL, "audio_bytes": AUDIO_BYTES, "annotation_url": LOG_URL,
            "annotation_day": DAY_START[:10], "recording_start_utc": DAY_START,
            "recording_start_source": "nome do arquivo (180627_000000)",
            "hours_denominator": "duração efetivamente processada",
            "annotation_rule": "centro = ponto médio entre início e fim anotados; 'Detected' = confirmada; "
                               "'Possibly_Detected' = possível; linhas duplicadas removidas",
        },
        "model": {"cnn_checkpoint": "artifacts/cnn/seed_42.pt",
                  "cnn_sha256": next(r["sha256"] for r in frozen["runs"]["cnn"] if r["seed"] == 42),
                  "template": "artifacts/novos_testes/molde/frozen.json"},
        "events": {"definition": "picos locais da sequência de scores (passo 0,5 s) acima do limiar, "
                                 "separados por pelo menos min_gap_s; média móvel de 5 scores aplicada "
                                 "à sequência contínua quando a variante a usa",
                   "matching": f"um a um (pareamento máximo), pico a até {TOLERANCE} s do centro anotado",
                   "possible_calls": "detecção pareada só com chamada possível não é acerto nem falso alarme; "
                                     "chamadas possíveis ficam fora do recall",
                   "block_processing": "blocos de 10 min; equivalência verificada em "
                                       "artifacts/georges_bank/validacao/equivalencia_blocos.json"},
        "primary": primary,
        "comparators": variants[1:],
        "budget_fp_h": budget,
        "reference_goals": {"recall": 0.85, "false_alarms_per_hour": budget, "timestamp_abs_p95_s": 1.5,
                            "note": "Referências para um único dia, não critérios de aprovação. "
                                    "No desenvolvimento, nenhuma configuração alcançou 85% com até 10/h."},
        "report": ["recall, precisão, falsos alarmes/h e candidatos/h, globais",
                   "acertos/total, falsos alarmes e candidatos por hora UTC",
                   "recall sem a hora com mais chamadas (sensibilidade)",
                   "erro absoluto de horário (mediana e percentil 95) entre os pareados",
                   "sensibilidade: tolerância de 1,5 s; métrica antiga por intervalo (comparação histórica)",
                   "custo: tempo de processamento e candidatos encaminhados à revisão",
                   "auditoria de ~30 candidatos sorteados (semente 2018), estratificados por hora, rotulados "
                   "como upcall não anotado, navio, outro som biológico, ruído do equipamento ou indeterminado"],
        "code_sha256": {path: code_sha256(path) for path in CODE},
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"primary": primary, "comparators": variants[1:]}, indent=2, ensure_ascii=False))


# -------------------------------------------------------------------- baixar
def download(data):
    data.mkdir(parents=True, exist_ok=True)
    for url in (AUDIO_URL, LOG_URL):
        target = data / Path(url).name
        if not target.exists():
            print(f"Baixando {target.name}...", flush=True)
            urllib.request.urlretrieve(url, target)
    audio = data / Path(AUDIO_URL).name
    if audio.stat().st_size != AUDIO_BYTES:
        raise ValueError(f"Tamanho inesperado: {audio.stat().st_size} bytes")
    hashes = {path.name: sha256(path) for path in (audio, data / Path(LOG_URL).name)}
    (ROOT / "dados_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(hashes, flush=True)


# ------------------------------------------------------------------- avaliar
def require_versioned_protocol():
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(PROTOCOL)], capture_output=True)
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(PROTOCOL)])
    if tracked.returncode != 0 or clean.returncode != 0:
        raise SystemExit("O protocolo precisa estar commitado e sem alterações antes da avaliação.")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    changed = [path for path, digest in protocol["code_sha256"].items() if code_sha256(path) != digest]
    if changed:
        raise SystemExit(f"Código alterado depois do protocolo: {changed}")
    return protocol


def load_annotations(data, duration):
    raw = pd.read_csv(data / Path(LOG_URL).name).drop_duplicates(
        subset=["Start_DateTime_ISO8601", "End_DateTime_ISO8601", "Detection_Confidence"])
    if not raw["Species"].eq("RIWH").all():
        raise ValueError("Espécie inesperada no registro")
    start = pd.to_datetime(raw["Start_DateTime_ISO8601"], utc=True)
    end = pd.to_datetime(raw["End_DateTime_ISO8601"], utc=True)
    offset = ((start + (end - start) / 2) - pd.Timestamp(DAY_START)).dt.total_seconds()
    keep = (offset >= 0) & (offset < duration)
    return pd.DataFrame({"timestamp": offset[keep].to_numpy(), "snr": np.nan,
                         "uncertain": raw.loc[keep, "Detection_Confidence"].eq("Possibly_Detected").to_numpy()})


def series_for(variant, windows):
    model = "molde" if variant == "molde_2d" else "cnn"
    values = windows[model].to_numpy(dtype=np.float64)
    return moving_average(values) if variant == "cnn_media_5" else values


def hourly(peaks, truth, threshold, gap, tolerance):
    confirmed = truth.loc[~truth["uncertain"], "timestamp"].to_numpy()
    uncertain = truth.loc[truth["uncertain"], "timestamp"].to_numpy()
    pairs = match_one_to_one(peaks, confirmed, tolerance)
    rest = np.flatnonzero(pairs < 0)
    possible = np.zeros(len(peaks), dtype=bool)
    possible[rest] = match_one_to_one(peaks[rest], uncertain, tolerance) >= 0
    false_alarm = (pairs < 0) & ~possible
    found = np.zeros(len(confirmed), dtype=bool)
    found[pairs[pairs >= 0]] = True
    rows = []
    for hour in range(24):
        in_hour = lambda t: (t >= hour * 3600) & (t < (hour + 1) * 3600)
        rows.append({"hour_utc": hour, "confirmed": int(in_hour(confirmed).sum()),
                     "found": int((found & in_hour(confirmed)).sum()),
                     "possible": int(in_hour(uncertain).sum()),
                     "false_alarms": int((false_alarm & in_hour(peaks)).sum()),
                     "candidates": int(in_hour(peaks).sum())})
    return pd.DataFrame(rows), false_alarm, possible, pairs


def run_evaluation(data):
    protocol = require_versioned_protocol()
    windows = pd.read_csv(ROOT / "pontuacao" / "janelas.csv")
    cost = json.loads((ROOT / "pontuacao" / "custo_processamento.json").read_text(encoding="utf-8"))
    duration = cost["audio_hours"] * 3600
    hours = cost["audio_hours"]
    truth = load_annotations(data, duration)
    rows, sensitivity = [], []
    out = ROOT / "resultado"
    out.mkdir(parents=True, exist_ok=True)
    for config in [protocol["primary"], *protocol["comparators"]]:
        name, threshold, gap = config["variant"], config["threshold"], config["min_gap_s"]
        series = series_for(name, windows)
        result = evaluate({"dia": series}, {"dia": truth}, threshold, gap, hours, TOLERANCE)
        rows.append({"variant": name, "primary": config is protocol["primary"], "min_gap_s": gap,
                     "threshold": threshold, "hours": hours, **result})
        loose = evaluate({"dia": series}, {"dia": truth}, threshold, gap, hours, 1.5)
        interval = aggregate_at_threshold({"dia": series}, {"dia": truth}, threshold, 1, hours)
        sensitivity.append({"variant": name, "recall_tol_1_5": loose["recall"],
                            "fa_h_tol_1_5": loose["false_alarms_per_hour"],
                            "recall_intervalo": interval["recall"],
                            "fa_h_intervalo": interval["false_alarms_per_hour"]})
        if config is protocol["primary"]:
            peaks, peak_scores = detect_peaks(series, threshold, gap)
            table, false_alarm, possible, pairs = hourly(peaks, truth, threshold, gap, TOLERANCE)
            table.to_csv(out / "por_hora.csv", index=False)
            busiest = int(table.loc[table["confirmed"].idxmax(), "hour_utc"])
            rest = table.loc[table["hour_utc"] != busiest]
            sensitivity[-1].update({"hora_mais_chamadas_utc": busiest,
                                    "recall_sem_essa_hora": rest["found"].sum() / max(rest["confirmed"].sum(), 1)})
            label = np.where(pairs >= 0, "acerto", np.where(possible, "possivel", "falso_alarme"))
            events = pd.DataFrame({"peak_s": peaks, "score": peak_scores, "label": label,
                                   "utc": [(pd.Timestamp(DAY_START) + pd.Timedelta(seconds=float(t))).isoformat()
                                           for t in peaks]})
            events.to_csv(out / "eventos_principal.csv", index=False)
            rng = np.random.default_rng(2018)
            sample = (events.loc[events["label"] != "acerto"].assign(hour=lambda d: (d["peak_s"] // 3600).astype(int))
                      .groupby("hour", group_keys=False)
                      .apply(lambda g: g.sample(min(len(g), 2), random_state=int(rng.integers(1 << 31)))))
            if len(sample) > 30:
                sample = sample.sample(30, random_state=2018)
            sample.sort_values("peak_s").assign(rotulo="").to_csv(out / "auditoria_amostra.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "resultado.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "sensibilidade.csv", index=False)
    summary = {"hours": hours, "confirmed": int((~truth["uncertain"]).sum()),
               "possible": int(truth["uncertain"].sum()), "processing": cost}
    (out / "resumo.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["variant", "threshold", "min_gap_s", "recall", "precision", "false_alarms_per_hour",
                              "candidates_per_hour", "tp", "fn", "fp", "timestamp_abs_p95_s"]].round(3)
          .to_string(index=False))
    print(pd.DataFrame(sensitivity).round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Teste de 24 h em Georges Bank.")
    parser.add_argument("stage", choices=("protocolo", "baixar", "avaliar"))
    parser.add_argument("--data", type=Path, help="Pasta para o áudio e o registro de anotações")
    parser.add_argument("--development", type=Path, default=ROOT / "desenvolvimento")
    args = parser.parse_args()
    if args.stage == "protocolo":
        write_protocol(args.development)
    elif args.stage == "baixar":
        download(args.data)
    else:
        run_evaluation(args.data)


if __name__ == "__main__":
    main()
