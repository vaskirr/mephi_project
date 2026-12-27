"""Поиск техногенного шума в WAV с помощью предобученной YAMNet."""

import ssl
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.request import urlopen
from zipfile import ZipFile

import certifi
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
MODEL_HASH = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"
RATE, WINDOW, HOP = 16000, 15600, 7680
THRESHOLD = 0.73  # Выбор порога показан в EcoSound.ipynb.

# Общая метка Vehicle не позволяет определить конкретный вид транспорта.
GROUPS = {
    "Бензопила": ["Chainsaw"],
    "Инструменты": [
        "Tools",
        "Hammer",
        "Jackhammer",
        "Sawing",
        "Sanding",
        "Power tool",
        "Drill",
        "Lawn mower",
    ],
    "Моторы и транспорт": [
        "Vehicle",
        "Engine",
        "Light engine (high frequency)",
        "Medium engine (mid frequency)",
        "Heavy engine (low frequency)",
        "Engine knocking",
        "Engine starting",
        "Idling",
        "Accelerating, revving, vroom",
    ],
    "Автотранспорт": [
        "Motor vehicle (road)",
        "Car",
        "Vehicle horn, car horn, honking",
        "Car alarm",
        "Tire squeal",
        "Car passing by",
        "Race car, auto racing",
        "Truck",
        "Air brake",
        "Air horn, truck horn",
        "Reversing beeps",
        "Bus",
        "Motorcycle",
        "Traffic noise, roadway noise",
    ],
    "Поезда": [
        "Rail transport",
        "Train",
        "Train whistle",
        "Train horn",
        "Railroad car, train wagon",
        "Train wheels squealing",
    ],
    "Авиация": [
        "Aircraft",
        "Aircraft engine",
        "Jet engine",
        "Propeller, airscrew",
        "Helicopter",
        "Fixed-wing aircraft, airplane",
    ],
    "Водный транспорт": ["Boat, Water vehicle", "Motorboat, speedboat", "Ship"],
    "Сирены": [
        "Siren",
        "Civil defense siren",
        "Fire alarm",
        "Police car (siren)",
        "Ambulance (siren)",
        "Fire engine, fire truck (siren)",
    ],
    "Импульсные звуки": [
        "Explosion",
        "Gunshot, gunfire",
        "Machine gun",
        "Fusillade",
        "Artillery fire",
        "Fireworks",
        "Firecracker",
    ],
}


@lru_cache(maxsize=1)
def _context():
    return ssl.create_default_context(cafile=certifi.where())


def download(url, name):
    """Скачиваем файл один раз. При временной сетевой ошибке повторяем запрос."""
    path = Path(".cache") / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urlopen(url, timeout=60, context=_context()) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                sleep(2**attempt)
        path.write_bytes(data)
    return path


def windows(path):
    """Преобразуем WAV PCM 16 бит в перекрывающиеся окна моно 16 кГц."""
    rate, audio = wavfile.read(path)
    if audio.dtype != np.int16 or not audio.size or audio.ndim > 2:
        raise ValueError("Нужна непустая запись WAV PCM 16 бит")
    wave = audio.astype(np.float32) / 32768
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != RATE:
        wave = resample_poly(wave, RATE, rate).clip(-1, 1)

    # Дополняем нулями только последнее окно, если ему не хватает отсчётов.
    for start in range(0, len(wave), HOP):
        part = wave[start : start + WINDOW]
        if len(part) < WINDOW:
            part = np.pad(part, (0, WINDOW - len(part)))
        yield start / RATE, part
        if start + WINDOW >= len(wave):
            break


class EcoSound:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter

        path = download(MODEL_URL, "yamnet.tflite")
        if sha256(path.read_bytes()).hexdigest() != MODEL_HASH:
            raise ValueError("Проверьте файл модели .cache/yamnet.tflite")
        with ZipFile(path) as archive:
            labels = archive.read("yamnet_label_list.txt").decode().splitlines()
        self.indices = {
            g: [labels.index(label) for label in names] for g, names in GROUPS.items()
        }
        self.model = Interpreter(model_path=str(path), num_threads=1)
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]["index"]
        self.output = self.model.get_output_details()[0]["index"]

    def analyze(self, path):
        """Для каждой группы сохраняем максимальный отклик и начало его окна в секундах."""
        peaks = {group: (-1.0, 0.0) for group in GROUPS}
        for start, samples in windows(path):
            self.model.set_tensor(self.input, samples)
            self.model.invoke()
            scores = self.model.get_tensor(self.output).ravel()
            for group, indices in self.indices.items():
                score = float(scores[indices].max())
                if score > peaks[group][0]:
                    peaks[group] = (score, start)
        return peaks

    def check(self, path, threshold=THRESHOLD):
        """Выводим текстовое предупреждение для инспектора."""
        if not 0 < threshold <= 1:
            raise ValueError("Порог должен быть больше 0 и не больше 1")
        peaks = self.analyze(path)
        matches = [
            f"{group} ({start:.2f} с)"
            for group, (score, start) in peaks.items()
            if score >= threshold
        ]
        message = (
            "Проверить — " + ", ".join(matches)
            if matches
            else "Сигналов выше порога нет"
        )
        print(f"{Path(path).name} · {message}")
