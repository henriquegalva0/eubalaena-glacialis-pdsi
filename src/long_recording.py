"""Pontua gravações longas (WAV ou FLAC) em blocos, com o mesmo resultado do arquivo inteiro.

O áudio é lido em blocos na taxa original e reamostrado para 1 kHz com sobreposição, de modo
que cada amostra de saída seja igual à da reamostragem do arquivo inteiro. As janelas de 3 s
seguem a grade de 0,5 s contada desde o início da gravação, inclusive as que cruzam a fronteira
entre blocos. O Butterworth e a STFT continuam dentro de cada janela. A média móvel e os picos
são calculados depois, sobre a sequência contínua de scores.

Uso:
  python -m src.long_recording score --input <arquivo(s)> --output <pasta>
  python -m src.long_recording equivalencia --input <wav1> <wav2> --output <pasta>
"""
import argparse
import json
import re
import subprocess
import time
import tracemalloc
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.io import wavfile

from .cnn import load_checkpoint, predict
from .events import FIRST_CENTER, STEP
from .preprocessing import CLIP_SAMPLES, SAMPLE_RATE, denoised_spectrogram, mono_float, resample, stft_power
from .template_detector import score_spectrograms

WINDOW_STEP = int(round(STEP * SAMPLE_RATE))


# ---------------------------------------------------------------- leitura
def flac_rate(path):
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                           capture_output=True, text=True)
    found = re.search(r"Audio: .*?, (\d+) Hz", probe.stderr)
    if not found:
        raise ValueError(f"Taxa de amostragem não encontrada em {path}")
    return int(found[1])


def read_blocks(paths, block_samples):
    """Gera (taxa, bloco float32 mono) de um ou mais arquivos consecutivos, na taxa original."""
    rate = None
    for path in map(Path, paths):
        if path.suffix.lower() == ".wav":
            file_rate, data = wavfile.read(path, mmap=True)
            chunks = (mono_float(np.asarray(data[start:start + block_samples]))
                      for start in range(0, len(data), block_samples))
        else:
            file_rate = flac_rate(path)
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                       "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-"]
            process = subprocess.Popen(command, stdout=subprocess.PIPE)

            def stream(process=process):
                while True:
                    raw = process.stdout.read(4 * block_samples)
                    if not raw:
                        break
                    yield np.frombuffer(raw[:len(raw) // 4 * 4], dtype=np.float32)
                if process.wait() != 0:
                    raise RuntimeError(f"FFmpeg falhou ao decodificar {path}")
            chunks = stream()
        if rate is not None and file_rate != rate:
            raise ValueError("Os arquivos consecutivos têm taxas diferentes")
        rate = file_rate
        for chunk in chunks:
            yield rate, chunk


# ------------------------------------------------------- reamostragem em blocos
class BlockResampler:
    """Reamostragem polifásica por blocos, idêntica à do arquivo inteiro fora das bordas extremas."""

    def __init__(self, rate):
        divisor = np.gcd(rate, SAMPLE_RATE)
        self.up, self.down = SAMPLE_RATE // divisor, rate // divisor
        half = int(np.ceil(10 * max(self.up, self.down) / self.up)) + 1  # meia largura do FIR, em amostras de entrada
        self.pad = self.down * (int(np.ceil(2 * half / self.down)) + 4)
        self.buffer = np.empty(0, dtype=np.float64)
        self.buffer_start = 0  # índice absoluto (entrada) de buffer[0]
        self.done = 0  # entrada já convertida em saída: [0, done)

    def _convert(self, end, final):
        start = max(self.done - self.pad, 0)
        stop = self.buffer_start + len(self.buffer) if final else end + self.pad
        segment = self.buffer[start - self.buffer_start:stop - self.buffer_start]
        out = signal.resample_poly(segment, self.up, self.down)
        first = (self.done - start) * self.up // self.down
        last = None if final else (end - start) * self.up // self.down
        self.done = end
        keep = max(self.done - self.pad, 0) - self.buffer_start
        self.buffer, self.buffer_start = self.buffer[keep:], self.buffer_start + keep
        return out[first:last]

    def push(self, block):
        self.buffer = np.concatenate([self.buffer, np.asarray(block, dtype=np.float64)])
        if self.up == self.down:
            return self._passthrough()
        available = self.buffer_start + len(self.buffer) - self.pad
        end = available // self.down * self.down
        if end <= self.done:
            return np.empty(0)
        return self._convert(end, final=False)

    def _passthrough(self):
        out, self.buffer_start = self.buffer, self.buffer_start + len(self.buffer)
        self.buffer, self.done = np.empty(0), self.buffer_start
        return out

    def finish(self):
        if self.up == self.down:
            return self._passthrough()
        return self._convert(self.buffer_start + len(self.buffer), final=True)


# ------------------------------------------------------------ pontuação
class WindowScorer:
    def __init__(self, model, batch_size):
        self.model, self.batch_size = model, batch_size
        self.buffer = np.empty(0, dtype=np.float32)
        self.buffer_start = 0  # índice absoluto (1 kHz) de buffer[0]
        self.next_window = 0
        self.cnn, self.template = [], []

    def _score(self, windows):
        spectra = denoised_spectrogram(stft_power(windows))
        self.cnn.append(predict(self.model, spectra, self.batch_size))
        self.template.append(score_spectrograms(spectra, self.batch_size))

    def push(self, samples, flush_size):
        self.buffer = np.concatenate([self.buffer, np.asarray(samples, dtype=np.float32)])
        end = self.buffer_start + len(self.buffer)
        count = max(0, (end - CLIP_SAMPLES - self.next_window * WINDOW_STEP) // WINDOW_STEP + 1)
        if count < flush_size:
            return
        offset = self.next_window * WINDOW_STEP - self.buffer_start
        view = np.lib.stride_tricks.sliding_window_view(self.buffer[offset:], CLIP_SAMPLES)[::WINDOW_STEP][:count]
        for start in range(0, count, self.batch_size):
            self._score(view[start:start + self.batch_size])
        self.next_window += count
        keep = self.next_window * WINDOW_STEP - self.buffer_start
        self.buffer, self.buffer_start = self.buffer[keep:], self.buffer_start + keep

    def finish(self):
        self.push(np.empty(0), flush_size=1)
        cnn = np.concatenate(self.cnn) if self.cnn else np.empty(0)
        template = np.concatenate(self.template) if self.template else np.empty(0)
        centers = FIRST_CENTER + np.arange(len(cnn)) * STEP
        return pd.DataFrame({"center_s": centers, "cnn": cnn, "molde": template}), self.buffer_start


def input_rate(path):
    path = Path(path)
    if path.suffix.lower() == ".wav":
        return wavfile.read(path, mmap=True)[0]
    return flac_rate(path)


def score_stream(paths, model, block_seconds=600, batch_size=160):
    seconds = 0.0
    rate = input_rate(paths[0])
    block_samples = int(block_seconds * rate)
    resampler, scorer = BlockResampler(rate), WindowScorer(model, batch_size)
    for _, block in read_blocks(paths, block_samples):
        seconds += len(block) / rate
        scorer.push(resampler.push(block), flush_size=batch_size * 8)
    scorer.push(resampler.finish(), flush_size=1)
    table, _ = scorer.finish()
    return table, rate, seconds


def score_whole(paths, model, batch_size=160):
    """Referência: o arquivo inteiro na memória, como em `noaa_validation.score_data`."""
    parts, rate = [], None
    for path in paths:
        rate, data = wavfile.read(path)
        parts.append(mono_float(data))
    audio = resample(np.concatenate(parts), rate)
    windows = np.lib.stride_tricks.sliding_window_view(audio, CLIP_SAMPLES)[::WINDOW_STEP]
    cnn, template = [], []
    for start in range(0, len(windows), batch_size):
        spectra = denoised_spectrogram(stft_power(windows[start:start + batch_size]))
        cnn.append(predict(model, spectra, batch_size))
        template.append(score_spectrograms(spectra, batch_size))
    cnn = np.concatenate(cnn)
    return pd.DataFrame({"center_s": FIRST_CENTER + np.arange(len(cnn)) * STEP, "cnn": cnn,
                         "molde": np.concatenate(template)}), audio


def selected_model(cnn_dir):
    runs = json.loads((cnn_dir / "frozen.json").read_text(encoding="utf-8"))
    run = max(runs, key=lambda item: (item["val_auc"], -item["seed"]))
    return load_checkpoint(cnn_dir / run["checkpoint"]), run


# ------------------------------------------------------------------- CLI
def command_score(args):
    model, run = selected_model(args.cnn)
    tracemalloc.start()
    began = time.perf_counter()
    table, rate, seconds = score_stream(args.input, model, args.block_minutes * 60)
    elapsed = time.perf_counter() - began
    _, peak = tracemalloc.get_traced_memory()
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "janelas.csv", index=False, float_format="%.7g")
    report = {"inputs": [str(Path(p).name) for p in args.input], "input_rate_hz": rate,
              "audio_hours": seconds / 3600, "windows": len(table), "cnn_seed": run["seed"],
              "block_minutes": args.block_minutes, "seconds_elapsed": elapsed,
              "peak_python_memory_mb": peak / 2**20, "threads": torch.get_num_threads()}
    (args.output / "custo_processamento.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def command_equivalence(args):
    from .events import detect_peaks
    from .operating_curve import moving_average
    model, _ = selected_model(args.cnn)
    whole, _ = score_whole(args.input, model)
    report = {"inputs": [Path(p).name for p in args.input], "windows": len(whole), "blocks": [],
              "stream_inputs": [Path(p).name for p in (args.stream_input or args.input)]}
    for minutes in args.block_minutes:
        blocks, rate, _ = score_stream(args.stream_input or args.input, model, minutes * 60)
        same_grid = len(blocks) == len(whole) and np.allclose(blocks["center_s"], whole["center_s"])
        row = {"block_minutes": minutes, "input_rate_hz": rate, "same_grid": bool(same_grid)}
        if same_grid:
            for column in ("cnn", "molde"):
                row[f"max_abs_diff_{column}"] = float(np.abs(blocks[column] - whole[column]).max())
            row["same_events"], row["events"] = True, {}
            for threshold in args.threshold:
                peaks = [detect_peaks(moving_average(table["cnn"].to_numpy()), threshold, args.min_gap)[0]
                         for table in (whole, blocks)]
                same = len(peaks[0]) == len(peaks[1]) and np.allclose(peaks[0], peaks[1])
                row["same_events"] = bool(row["same_events"] and same)
                row["events"][str(threshold)] = len(peaks[0])
        report["blocks"].append(row)
        print(row, flush=True)
    ok = all(row["same_grid"] and row["same_events"] and row["max_abs_diff_cnn"] < 1e-4
             for row in report["blocks"])
    report["equivalent"] = ok
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "equivalencia_blocos.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("EQUIVALENTE" if ok else "DIFERENTE", flush=True)
    if not ok:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Pontuação de gravações longas em blocos.")
    sub = parser.add_subparsers(dest="stage", required=True)
    score = sub.add_parser("score")
    score.add_argument("--input", nargs="+", required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--block-minutes", type=float, default=10)
    equivalence = sub.add_parser("equivalencia")
    equivalence.add_argument("--input", nargs="+", required=True)
    equivalence.add_argument("--output", type=Path, required=True)
    equivalence.add_argument("--block-minutes", type=float, nargs="+", default=[5, 7.3])
    equivalence.add_argument("--stream-input", nargs="+", help="Mesma gravação em outro formato (ex.: FLAC)")
    equivalence.add_argument("--threshold", type=float, nargs="+", default=[0.52, 0.2])
    equivalence.add_argument("--min-gap", type=float, default=3.0)
    for sub_parser in (score, equivalence):
        sub_parser.add_argument("--cnn", type=Path, default=Path("artifacts/cnn"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    command_score(args) if args.stage == "score" else command_equivalence(args)


if __name__ == "__main__":
    main()
