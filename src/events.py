"""Eventos por pico e pareamento um a um com as anotações.

A regra antiga (`continuous.group_events` + `match_events`) agrupa janelas seguidas acima do
limiar em um único intervalo e aceita qualquer anotação dentro dele. Com limiares baixos, um
intervalo pode cobrir quase uma gravação inteira e contar como um só evento. Aqui cada detecção
é um pico local da sequência de scores, e cada anotação pode parear com no máximo uma detecção,
a até `tolerance_s` do centro anotado.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .preprocessing import CLIP_SAMPLES, SAMPLE_RATE

STEP = 0.5
FIRST_CENTER = CLIP_SAMPLES / (2 * SAMPLE_RATE)
TOLERANCE = 1.0


def detect_peaks(scores, threshold, min_gap_s, *, step=STEP, first_center=FIRST_CENTER):
    """Picos locais acima do limiar, separados por pelo menos `min_gap_s`.

    Em trechos longos acima do limiar, `find_peaks` mantém os picos mais altos e descarta os
    vizinhos a menos de `min_gap_s`. As bordas são preenchidas com -inf para que um pico na
    primeira ou na última janela também conte.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return np.empty(0), np.empty(0)
    padded = np.concatenate(([-np.inf], scores, [-np.inf]))
    distance = max(1, int(round(min_gap_s / step)))
    peaks, _ = find_peaks(padded, height=threshold, distance=distance)
    indices = peaks - 1
    return first_center + indices * step, scores[indices]


def match_one_to_one(detections, annotations, tolerance=TOLERANCE):
    """Pareamento máximo um a um entre detecções e anotações a até `tolerance` segundos.

    Devolve, para cada detecção, o índice da anotação pareada ou -1.
    """
    detections = np.asarray(detections, dtype=np.float64)
    annotations = np.asarray(annotations, dtype=np.float64)
    assigned = np.full(len(detections), -1)
    if len(detections) == 0 or len(annotations) == 0:
        return assigned
    distance = np.abs(detections[:, None] - annotations[None, :])
    feasible = distance <= tolerance
    # Custo infinito não é aceito; um custo maior que qualquer soma viável faz o algoritmo
    # maximizar primeiro o número de pares e, entre eles, minimizar o erro total.
    cost = np.where(feasible, distance, tolerance * (len(detections) + len(annotations) + 1) + 1)
    rows, cols = linear_sum_assignment(cost)
    keep = feasible[rows, cols]
    assigned[rows[keep]] = cols[keep]
    return assigned


def evaluate(score_arrays, annotations, threshold, min_gap_s, hours, tolerance=TOLERANCE):
    """Conta acertos, perdas, falsos alarmes e candidatos à revisão em um conjunto de gravações.

    `annotations[nome]` é um DataFrame com `timestamp` (centro anotado, em s) e `uncertain`.
    Detecções que não pareiam com chamadas confirmadas, mas pareiam (um a um) com chamadas
    possíveis, não contam como falso alarme nem como acerto: entram em `ignored_uncertain`.
    """
    counts = {"tp": 0, "fp": 0, "fn": 0, "ignored_uncertain": 0, "candidates": 0}
    errors = []
    for name, scores in score_arrays.items():
        peaks, _ = detect_peaks(scores, threshold, min_gap_s)
        truth = annotations[name]
        confirmed = truth.loc[~truth["uncertain"], "timestamp"].to_numpy()
        uncertain = truth.loc[truth["uncertain"], "timestamp"].to_numpy()
        pairs = match_one_to_one(peaks, confirmed, tolerance)
        matched = pairs >= 0
        errors.extend(np.abs(peaks[matched] - confirmed[pairs[matched]]))
        rest = peaks[~matched]
        possible = match_one_to_one(rest, uncertain, tolerance) >= 0
        counts["tp"] += int(matched.sum())
        counts["fn"] += len(confirmed) - int(matched.sum())
        counts["ignored_uncertain"] += int(possible.sum())
        counts["fp"] += int((~possible).sum())
        counts["candidates"] += len(peaks)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return {
        **counts,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "false_alarms_per_hour": fp / hours,
        "candidates_per_hour": counts["candidates"] / hours,
        "timestamp_abs_median_s": float(np.median(errors)) if errors else np.nan,
        "timestamp_abs_p95_s": float(np.percentile(errors, 95)) if errors else np.nan,
    }
