"""Cache synchronized scratch dialogue and the duration of each Kokoro token."""

from provision import CACHE, ROOT, verify
import sys, time, json, hashlib
import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(CACHE / "lib"))
RATE = 24000
START = 4.23
VOICES = {"female": "af_heart", "male": "am_michael"}
LINES = {
    "Approach": ("Maybe we can help.", "mˈAbi wi kən hˈɛlp."),
    "Reply": ("Let me show you.", "lˈɛt mi ʃˈO ju."),
    "Pickup": ("Put it back, please.", "pˈʊt ɪt bˈæk, plˈiz."),
}


def cues(n, line):
    frame = json.loads((ROOT / "sources" / n / "recipe.json").read_text())["frame"]
    key = VOICES[frame] + "-" + line
    path = CACHE / "audio" / (key + ".json")
    data = json.loads(path.read_text())
    if data["wave"] != sha(path.with_suffix(".wav")):
        raise ValueError("Changed audio")
    return data, path.with_suffix(".wav")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthesize(lines):
    import onnxruntime as rt

    verify()
    vocab = json.loads((CACHE / "tokenizer.json").read_text())["model"]["vocab"]
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 4
    net = rt.InferenceSession(
        str(CACHE / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    folder = CACHE / "audio"
    folder.mkdir(exist_ok=True)
    for line in lines:
        text, phones = LINES[line]
        tokens = "$" + phones + "$"
        ids = np.array([[vocab[k] for k in tokens]], dtype=np.int64)
        for voice in VOICES.values():
            path = folder / (voice + "-" + line + ".wav")
            if path.with_suffix(".json").is_file():
                rec = json.loads(path.with_suffix(".json").read_text())
                if (rec["text"], rec["tokens"], rec["wave"], rec["start"]) != (
                    text,
                    tokens,
                    sha(path),
                    START,
                ):
                    raise ValueError(f"Stale {path}")
                continue
            tick = time.monotonic()
            style = np.fromfile(CACHE / (voice + ".bin"), dtype="<f4").reshape(-1, 256)[
                len(phones) - 1
            ][None]
            wave, dur = net.run(
                None, {"input_ids": ids, "speed": np.ones(1, "f"), "style": style}
            )
            samples = wave.flatten()
            durations = dur.flatten()
            if (
                len(durations) != len(tokens)
                or sum(durations) * 600 != len(samples)
                or not np.isfinite(samples).all()
            ):
                raise ValueError((len(samples), sum(durations), tokens, durations))
            full = np.zeros(7 * RATE, "f")
            i = round(START * RATE)
            full[i : i + len(samples)] = samples
            tmp = path.with_suffix(".partial")
            wavfile.write(tmp, RATE, np.int16(np.round(np.clip(full, -1, 1) * 32767)))
            tmp.replace(path)
            record = dict(
                text=text,
                tokens=tokens,
                frames=durations.tolist(),
                frameSec=0.025,
                start=START,
                end=START + len(samples) / RATE,
                voice=voice,
                wave=sha(path),
                seconds=round(time.monotonic() - tick, 3),
            )
            path.with_suffix(".json").write_text(json.dumps(record, indent=2))
            print(path.name, record["end"], record["seconds"], durations, flush=True)


if __name__ == "__main__":
    synthesize(sys.argv[1:])
