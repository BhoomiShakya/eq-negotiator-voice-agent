"""Emotional delivery of the reply: phrase splitting, per-phrase contours, pauses, splicing.

No network: the call to the speech service is replaced by a fake that returns a tone.
"""
import asyncio
import io
import wave

import numpy as np
import pytest

from app import tts
from app.tts import Phrase, assemble, gap_after_ms, phrase_prosody, split_phrases, trim_silence

EMOTIONS = sorted(tts.PROSODY)
REPLY = "I am so sorry you are carrying this, and I wish I could point you to one answer. Can we look at your options together? Take it one step at a time."


def tone(seconds=0.3, lead=0.0, tail=0.0, freq=220.0, amp=0.5):
    n = int(seconds * tts.SAMPLE_RATE)
    t = np.arange(n) / tts.SAMPLE_RATE
    body = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.concatenate([np.zeros(int(lead * tts.SAMPLE_RATE), np.float32), body, np.zeros(int(tail * tts.SAMPLE_RATE), np.float32)])


def wav_info(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


# --- splitting ---------------------------------------------------------------------------------
def test_sentences_and_long_clauses_become_phrases_with_the_right_kinds():
    phrases = split_phrases(REPLY)
    assert [p.kind for p in phrases] == ["clause", "statement", "question", "statement"]
    assert phrases[0].text.endswith("carrying this,")
    assert [p.text for p in phrases][-1] == "Take it one step at a time."


def test_a_short_comma_piece_is_not_split_off():
    assert [p.text for p in split_phrases("Yes, I can help.")] == ["Yes, I can help."]
    assert [p.kind for p in split_phrases("Wow! Really?")] == ["exclaim", "question"]


def test_markdown_is_stripped_and_empty_text_gives_no_phrases():
    assert split_phrases("**Sure** - we can help.")[0].text.startswith("Sure")
    assert "*" not in "".join(p.text for p in split_phrases("**Sure** `x`"))
    assert split_phrases("  ") == [] and split_phrases("***") == []


def test_a_very_long_reply_is_capped_and_loses_no_words():
    text = " ".join(f"Sentence number {i} is here." for i in range(20))
    phrases = split_phrases(text)
    assert len(phrases) == tts.MAX_PHRASES
    assert " ".join(p.text for p in phrases).split() == text.split()


# --- contours ----------------------------------------------------------------------------------
def contour(emotion, phrases, field):
    return [phrase_prosody(emotion, i, len(phrases), p)[field] for i, p in enumerate(phrases)]


PLAIN = [Phrase(f"This is statement number {i} of the reply", "statement") for i in range(4)]


def test_sadness_trails_off():
    for field in ("rate", "pitch", "volume"):
        values = contour("sadness", PLAIN, field)
        assert values == sorted(values, reverse=True) and values[-1] < values[0]  # lower, slower, quieter


def test_anger_is_louder_than_neutral_and_drops_at_the_end():
    angry, calm = contour("anger", PLAIN, "volume"), contour("neutral", PLAIN, "volume")
    assert all(a > c for a, c in zip(angry, calm))
    assert contour("anger", PLAIN, "pitch")[-1] < contour("anger", PLAIN, "pitch")[0]


def test_surprise_starts_high_and_quick_then_settles():
    assert contour("surprise", PLAIN, "pitch")[0] > contour("surprise", PLAIN, "pitch")[-1]
    assert contour("surprise", PLAIN, "rate")[0] > contour("surprise", PLAIN, "rate")[-1]


def test_fear_is_uneven_and_gets_quieter():
    pitch = contour("fear", PLAIN, "pitch")
    assert len(set(pitch)) > 1 and contour("fear", PLAIN, "volume")[-1] < contour("fear", PLAIN, "volume")[0]


def test_neutral_is_flat():
    for field in ("rate", "pitch", "volume"):
        assert set(contour("neutral", PLAIN, field)) == {0}


@pytest.mark.parametrize("emotion", EMOTIONS)
def test_a_question_lifts_in_every_mood(emotion):
    statement = phrase_prosody(emotion, 0, 1, Phrase("Is that right", "statement"))
    question = phrase_prosody(emotion, 0, 1, Phrase("Is that right", "question"))
    assert question["pitch"] > statement["pitch"]


@pytest.mark.parametrize("emotion", EMOTIONS)
def test_every_phrase_stays_inside_what_the_voice_renders_cleanly(emotion):
    phrases = split_phrases(REPLY * 3)
    for i, p in enumerate(phrases):
        params = phrase_prosody(emotion, i, len(phrases), p)
        assert abs(params["rate"]) <= tts.RATE_LIMIT and abs(params["pitch"]) <= tts.PITCH_LIMIT and abs(params["volume"]) <= tts.VOLUME_LIMIT


def test_a_single_phrase_gets_its_emotions_base_delivery():
    assert phrase_prosody("joy", 0, 1, Phrase("Great news", "statement")) == {
        "rate": tts.PROSODY["joy"]["rate"],
        "pitch": tts.PROSODY["joy"]["pitch"] + 3,  # the opening brightness of joy
        "volume": tts.PROSODY["joy"]["volume"],
    }


# --- pauses ------------------------------------------------------------------------------------
def test_pauses_are_longer_for_sadness_shorter_for_anger_and_shorter_between_clauses():
    end, mid = Phrase("x y z", "statement"), Phrase("x y z", "clause")
    assert gap_after_ms("sadness", end) > gap_after_ms("neutral", end) > gap_after_ms("anger", end)
    assert gap_after_ms("neutral", mid) < gap_after_ms("neutral", end)


# --- splicing ----------------------------------------------------------------------------------
def test_trim_silence_removes_the_quiet_edges():
    padded = tone(0.2, lead=0.15, tail=0.15)
    trimmed = trim_silence(padded)
    assert trimmed.size < padded.size - 0.2 * tts.SAMPLE_RATE and trimmed.size >= 0.2 * tts.SAMPLE_RATE
    assert np.array_equal(trim_silence(np.zeros(100, np.float32)), np.zeros(100, np.float32))  # all silence: untouched


def test_assemble_joins_clips_with_the_requested_silences_into_a_wav():
    clips = [tone(0.3, lead=0.1, tail=0.1), tone(0.2)]
    data = assemble(clips, [300, 90])
    channels, width, rate, frames = wav_info(data)
    assert (channels, width, rate) == (1, 2, tts.SAMPLE_RATE)
    seconds = frames / rate
    assert 0.3 + 0.2 + 0.3 + 0.09 - 0.05 < seconds < 0.3 + 0.2 + 0.3 + 0.09 + 0.1  # clips + gaps, minus the trimmed edges' pad


def rms_db(samples):
    voiced = samples[np.abs(samples) > 0.05 * np.abs(samples).max()]  # same definition as tts.level
    return 20 * np.log10(np.sqrt(np.mean(voiced**2)))


def wav_samples(data):
    with wave.open(io.BytesIO(data)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def test_level_brings_any_clip_to_the_same_loudness_then_applies_the_gain():
    quiet, loud = tone(0.3, amp=0.05), tone(0.3, amp=0.6)
    assert rms_db(tts.level(quiet)) == pytest.approx(tts.TARGET_RMS_DB, abs=0.2)
    assert rms_db(tts.level(loud)) == pytest.approx(tts.TARGET_RMS_DB, abs=0.2)
    assert rms_db(tts.level(loud, +6)) == pytest.approx(tts.TARGET_RMS_DB + 6, abs=0.2)
    assert np.array_equal(tts.level(np.zeros(50, np.float32)), np.zeros(50, np.float32))  # silence stays silence


def test_assemble_applies_per_clip_gain_and_never_clips():
    audio = wav_samples(assemble([tone(0.3), tone(0.3)], [100, 0], [+9.0, -9.0]))
    first, second = audio[: int(0.3 * tts.SAMPLE_RATE)], audio[-int(0.3 * tts.SAMPLE_RATE) :]
    assert rms_db(first) - rms_db(second) == pytest.approx(18.0, abs=1.0)  # the relative 18 dB survives the limiter
    assert np.abs(audio).max() <= tts.PEAK_LIMIT + 1e-3


def test_anger_is_audibly_louder_and_sadness_softer_than_neutral(monkeypatch):
    async def fake_speak(phrase, params, voice, gate):
        return tone(0.3, amp=0.3)  # same raw clip for every emotion: only the delivery settings differ

    monkeypatch.setattr(tts, "_speak_phrase", fake_speak)
    loudness = {e: rms_db(wav_samples(asyncio.run(tts.synthesize(REPLY, e, "v")))) for e in ("anger", "neutral", "sadness")}
    assert loudness["anger"] - loudness["neutral"] > 3.0  # more than the ~1 dB the service's own volume setting gave
    assert loudness["neutral"] - loudness["sadness"] > 2.0


def test_decode_audio_reads_the_mp3_that_edge_tts_returns():
    import av

    try:
        out = io.BytesIO()
        container = av.open(out, "w", format="mp3")
        stream = container.add_stream("libmp3lame", rate=tts.SAMPLE_RATE)
        stream.layout = "mono"
    except Exception:
        pytest.skip("this PyAV build has no MP3 encoder")
    samples = (tone(0.5) * 32767).astype("<i2").reshape(1, -1)
    frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
    frame.sample_rate = tts.SAMPLE_RATE
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()

    decoded = tts.decode_audio(out.getvalue())
    assert decoded.dtype == np.float32 and 0.4 < decoded.size / tts.SAMPLE_RATE < 0.7 and np.abs(decoded).max() > 0.2


# --- the whole flow, with the network faked ------------------------------------------------------
def test_synthesize_speaks_each_phrase_with_its_own_delivery_and_returns_one_wav(monkeypatch):
    calls = []

    async def fake_speak(phrase, params, voice, gate):
        async with gate:
            calls.append((phrase.text, params, voice))
            return tone(0.2, lead=0.05, tail=0.05)

    monkeypatch.setattr(tts, "_speak_phrase", fake_speak)
    data = asyncio.run(tts.synthesize(REPLY, "sadness", "en-US-AriaNeural"))

    assert len(calls) == 4 and {c[2] for c in calls} == {"en-US-AriaNeural"}
    pitches = [c[1]["pitch"] for c in calls]
    kinds = [p.kind for p in split_phrases(REPLY)]
    falling = [pitch for pitch, kind in zip(pitches, kinds) if kind != "question"]  # the question lifts, by design
    assert falling == sorted(falling, reverse=True) and pitches[0] > pitches[-1]  # sadness falls phrase by phrase
    assert pitches[kinds.index("question")] > pitches[kinds.index("question") - 1]  # ...but the question rises
    assert wav_info(data)[2] == tts.SAMPLE_RATE and wav_info(data)[3] > 0


def test_synthesize_rejects_text_with_nothing_to_say(monkeypatch):
    with pytest.raises(ValueError):
        asyncio.run(tts.synthesize("***", "joy", "en-US-AriaNeural"))


def test_a_failing_phrase_fails_the_whole_reply_so_the_browser_can_take_over(monkeypatch):
    async def fake_speak(phrase, params, voice, gate):
        raise RuntimeError("edge-tts returned no audio")

    monkeypatch.setattr(tts, "_speak_phrase", fake_speak)
    with pytest.raises(RuntimeError):
        asyncio.run(tts.synthesize(REPLY, "joy", "en-US-AriaNeural"))
