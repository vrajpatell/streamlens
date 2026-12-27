"""Real Transformers pipelines with tiny, randomly initialised models built on the spot."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.core.processor import describe_target
from streamlens.errors import ConfigurationError
from streamlens.inputs import SyntheticAudio, SyntheticFrames
from streamlens.outputs.codec import encode_wav

from .conftest import need, record_run

torch = need("torch")
transformers = need("transformers")
need("PIL")

from streamlens.integrations.transformers import (  # noqa: E402
    PipelineAdapter,
    SpeechRecognizer,
    TextGenerator,
    load_pipeline,
)


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    small = {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "patch_size": 16,
        "id2label": {0: "cat", 1: "dog"},
        "label2id": {"cat": 0, "dog": 1},
    }
    size = {"height": 64, "width": 64}
    transformers.ViTForImageClassification(
        transformers.ViTConfig(image_size=64, **small)
    ).save_pretrained(root / "vit")
    transformers.ViTImageProcessor(size=size).save_pretrained(root / "vit")

    transformers.YolosForObjectDetection(
        transformers.YolosConfig(image_size=[64, 64], num_detection_tokens=4, **small)
    ).save_pretrained(root / "yolos")
    edges = {"shortest_edge": 64, "longest_edge": 64}
    transformers.YolosImageProcessor(size=edges).save_pretrained(root / "yolos")

    speech = root / "speech"
    speech.mkdir()
    vocabulary = {c: i for i, c in enumerate(["<pad>", "<s>", "</s>", "<unk>", "|", "A", "B", "C"])}
    (speech / "vocab.json").write_text(json.dumps(vocabulary))
    transformers.Wav2Vec2CTCTokenizer(str(speech / "vocab.json")).save_pretrained(speech)
    transformers.Wav2Vec2FeatureExtractor(sampling_rate=16_000).save_pretrained(speech)
    transformers.Wav2Vec2ForCTC(
        transformers.Wav2Vec2Config(
            vocab_size=8,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            conv_dim=(16, 16),
            conv_stride=(5, 4),
            conv_kernel=(10, 8),
            num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=2,
        )
    ).save_pretrained(speech)

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    letters = {chr(97 + i): i for i in range(26)} | {"<eos>": 26, "Ġ": 27, "<unk>": 28}
    tokenizer = Tokenizer(models.BPE(vocab=letters, merges=[], unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<eos>", pad_token="<eos>", unk_token="<unk>"
    ).save_pretrained(root / "gpt")
    transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=29, n_positions=512, n_embd=16, n_layer=1, n_head=2,
            bos_token_id=26, eos_token_id=26,
        )
    ).save_pretrained(root / "gpt")  # fmt: skip
    return root


def test_a_plain_pipeline_is_a_processor(models: Path, tmp_path: Path) -> None:
    pipe = transformers.pipeline("image-classification", model=str(models / "vit"))
    app = sl.App(store=tmp_path)
    app.stream(pipe, input="image", output="predictions", name="classify")
    session = record_run(app, "classify", SyntheticFrames(4), "hf")
    frames = list(session.frames())
    assert {p["label"] for p in frames[0].output} == {"cat", "dog"}
    assert frames[0].output[0]["score"] >= 0.5
    model = session.record.model
    assert model["name"] == "vit"
    assert model["task"] == "image-classification"
    assert model["revision"].startswith("local-")
    # The same model must agree with itself; replaying through the pipeline object also works.
    assert session.replay(pipe).report.verdict == "match"


def test_loading_pins_formats_and_remote_code(models: Path) -> None:
    with pytest.raises(ConfigurationError, match="pinned commit"):
        load_pipeline("image-classification", "someone/model", allow_remote_code=True)
    with pytest.raises(ConfigurationError, match="allow_remote_code instead"):
        load_pipeline("image-classification", models / "vit", trust_remote_code=True)
    with pytest.raises(ConfigurationError, match="No model"):
        load_pipeline("image-classification")
    with pytest.raises(ConfigurationError, match="not in the local cache"):
        load_pipeline("image-classification", "someone/not-cached", offline=True)


@pytest.fixture
def cached(models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """A Hub cache in which "main" moved on from an older commit; nothing contacts the Hub."""
    hub = need("huggingface_hub")
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    commits = {"old": "a" * 40, "main": "b" * 40}
    for source, repo in (("vit", "models--acme--vit"), ("gpt", "models--acme--gpt")):
        root = tmp_path / "hub" / repo
        (root / "refs").mkdir(parents=True)
        for ref, commit in commits.items():
            (root / "refs" / ref).write_text(commit)
            shutil.copytree(models / source, root / "snapshots" / commit)
    return commits


@pytest.mark.parametrize("offline", [True, False])
def test_the_exact_commit_is_recorded(cached: dict[str, str], offline: bool) -> None:
    for revision, commit in ((None, cached["main"]), ("old", cached["old"])):
        model = load_pipeline(
            "image-classification", "acme/vit", revision=revision, offline=offline
        )
        info = describe_target(model)
        assert (info["name"], info["revision"]) == ("acme/vit", commit)
        writer = TextGenerator.from_pretrained("acme/gpt", revision=revision, offline=offline)
        info = describe_target(writer)
        assert (info["name"], info["revision"]) == ("acme/gpt", commit)


def test_pickle_weights_are_refused_by_default(models: Path, tmp_path: Path) -> None:
    target = tmp_path / "pickled"
    target.mkdir()
    for file in (models / "vit").iterdir():
        if file.suffix == ".json":
            (target / file.name).write_bytes(file.read_bytes())
    model = transformers.ViTForImageClassification.from_pretrained(models / "vit")
    torch.save(model.state_dict(), target / "pytorch_model.bin")
    with pytest.raises(ConfigurationError, match="no safetensors"):
        load_pipeline("image-classification", target)
    allowed = load_pipeline("image-classification", target, allow_pickle=True)
    assert allowed(np.zeros((64, 64, 3), np.uint8))


def test_object_detection_boxes(models: Path) -> None:
    detect = load_pipeline("object-detection", models / "yolos", call_options={"threshold": 0.0})
    assert isinstance(detect, PipelineAdapter)
    predictions = detect(np.zeros((64, 64, 3), np.uint8))
    assert predictions
    assert set(predictions[0]["box"]) == {"xmin", "ymin", "xmax", "ymax"}


def test_comparing_two_real_models(models: Path) -> None:
    first = load_pipeline("image-classification", models / "vit")
    torch.manual_seed(5)
    altered = transformers.pipeline("image-classification", model=str(models / "vit"))
    with torch.no_grad():
        altered.model.classifier.bias += torch.tensor([-50.0, 50.0])
    report = sl.compare({"first": first, "altered": altered}, SyntheticFrames(5), trials=1)
    assert report.regressions["altered"].divergent == 5


def test_speech_recognition_converts_and_resamples(models: Path) -> None:
    asr = load_pipeline("automatic-speech-recognition", models / "speech")
    rng = np.random.default_rng(0)
    stereo = sl.AudioChunk(rng.normal(0, 0.1, (48_000, 2)).astype(np.float32), 48_000)
    converted = asr.convert(stereo)
    assert converted["sampling_rate"] == 16_000
    assert converted["raw"].shape == (16_000,)
    assert isinstance(asr(stereo)["text"], str)


def test_audio_files_end_with_a_final_transcript(tmp_path: Path) -> None:
    path = tmp_path / "speech.wav"
    tone = np.sin(np.linspace(0, 900, 16_000)).astype(np.float32) * 0.3
    path.write_bytes(encode_wav(sl.AudioChunk(tone, 16_000)))  # stops without a pause
    app = sl.App(store=tmp_path / "store")
    app.stream(SpeechRecognizer(lambda _: "hello"), input="microphone", output="json", name="s")
    source = sl.AudioFile(path, chunk_seconds=0.1, silence=1.0)
    last = [f.output for f in record_run(app, "s", source).frames() if f.output][-1]
    assert (last["text"], last["final"], last["start"]) == ("hello", True, 0.0)


def test_live_speech_segments(models: Path, tmp_path: Path) -> None:
    recognizer = SpeechRecognizer(
        load_pipeline("automatic-speech-recognition", models / "speech"),
        step=0.5, window=2.0, silence=0.3,
    )  # fmt: skip
    rng = np.random.default_rng(0)

    def noise(seconds: float, level: float) -> list[sl.AudioChunk]:
        samples = rng.normal(0, 1, int(16_000 * seconds)).astype(np.float32) * level
        return [sl.AudioChunk(c, 16_000) for c in np.split(samples, int(seconds * 10))]

    chunks = noise(0.5, 0) + noise(1.0, 0.2) + noise(0.5, 0) + noise(3.0, 0.2)
    app = sl.App(store=tmp_path)
    app.stream(recognizer, input="audio", output="json", name="asr")
    session = record_run(app, "asr", chunks, "speech")
    results = [f.output for f in session.frames() if f.output is not None]
    finals = [r for r in results if r["final"]]
    assert finals[0]["start"] == pytest.approx(0.5)
    assert finals[0]["end"] == pytest.approx(1.8)  # speech until 1.5 s plus 0.3 s of silence
    assert finals[1]["end"] - finals[1]["start"] == pytest.approx(2.0)  # limited by the window
    assert any(not r["final"] for r in results)


def test_text_is_generated_incrementally(models: Path, tmp_path: Path) -> None:
    generator = TextGenerator.from_pretrained(models / "gpt", max_new_tokens=24, do_sample=False)
    app = sl.App(store=tmp_path)
    app.stream(generator, input="text", output="text", name="chat")
    session = record_run(app, "chat", ["ab cd"], "chat")
    [frame] = session.frames()
    assert frame.error is None
    assert frame.record.chunks > 1
    ids = generator.tokenizer("ab cd", return_tensors="pt")
    whole = generator.model.generate(**ids, max_new_tokens=24, do_sample=False)
    new = whole[0][ids["input_ids"].shape[1] :]
    expected = generator.tokenizer.decode(new, skip_special_tokens=True)
    assert frame.output == expected


def _context() -> Any:
    from streamlens.core.context import Context

    return Context(session_id="s", stream="t", seq=0, trace_id="t", timestamp=0.0)


def test_generation_stops_when_the_reader_leaves(models: Path) -> None:
    generator = TextGenerator.from_pretrained(
        models / "gpt", max_new_tokens=400, min_new_tokens=400, do_sample=False
    )
    pieces = generator("ab", _context())
    next(pieces)
    pieces.close()
    assert not [t for t in threading.enumerate() if t.name == "streamlens-generate"]


def test_generation_errors_reach_the_caller(models: Path) -> None:
    generator = TextGenerator.from_pretrained(models / "gpt", max_new_tokens=5, num_beams=2)
    with pytest.raises(ValueError, match="beam"):
        list(generator("ab", _context()))


def test_whole_audio_source(models: Path) -> None:
    asr = load_pipeline("automatic-speech-recognition", models / "speech")
    texts = [asr(item.value)["text"] for item in SyntheticAudio(seconds=1.0).items()]
    assert all(isinstance(text, str) for text in texts)
