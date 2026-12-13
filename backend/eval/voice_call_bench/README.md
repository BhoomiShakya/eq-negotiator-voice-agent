# Voice emotion benchmark on real calls

Runs the app's voice emotion models (`backend/app/voice_models.py`) on the 309 caller lines of the text
benchmark (`angry_calls_emotion_test.xlsx`), using each line's own audio cut from the call recording, and
writes `voice_call_emotion_test.xlsx` in the project folder.

Recordings never leave the VM (`ip-100-45-60-209`, US production, reached through Teleport). Only
`out/matches.json` (line id, call id, times) and `out/voice_preds.json` (model answers) come back.

## Files

- `data/lines.json`: line id + the line as the bot's ASR wrote it (names masked). Used on the VM to find each line.
- `data/calls_manifest.txt`: where each of the 291 calls with a recording lives in `s3://us-production-call-recordings`.
- `data/lines_with_text_results.json`: the text benchmark (labels, how clear, text-model answers), for the workbook.
- `vm/`: the scripts that run on the VM, in this order:
  1. `setup.sh`: Python venv under `/skit/voicebench` (CPU PyTorch, same package versions as the laptop).
  2. `fetch.py`: downloads the recordings to `/skit/voicebench/audio`.
  3. `transcribe.py`: Whisper word timings per channel (`words/`).
  4. `match_cut.py`: finds each line in its call and cuts the caller's audio (`clips/`).
  5. `run_voice.py`: every voice model on every clip, 1 CPU thread each, with the app's own code (`app_code/app`).
- `build_voice_xlsx.py`: on the laptop, builds the workbook from the two result files plus the app's blend with
  RoBERTa-large ONNX.

## Run

```
tsh login --proxy=teleport.skit.ai:443 --user=<you>
tsh scp -r vm data/lines.json data/calls_manifest.txt root@ip-100-45-60-209:/skit/voicebench/
tsh scp -r ../../app root@ip-100-45-60-209:/skit/voicebench/app_code/      # app code only, never backend/.env
tsh ssh root@ip-100-45-60-209 'cd /skit/voicebench && bash vm/setup.sh && venv/bin/python vm/fetch.py && ...'
tsh scp root@ip-100-45-60-209:/skit/voicebench/out/{matches,voice_preds}.json data/
PYTHONPATH=<folder with openpyxl> .venv/bin/python eval/voice_call_bench/build_voice_xlsx.py ../voice_call_emotion_test.xlsx
```

When done: delete `/skit/voicebench/audio` and `words/` (full calls); `clips/` holds only the benchmark lines.

## Caveat

The line labels come from reading the words, not from listening. The workbook therefore measures how often a
voice model agrees with what the words say; a caller saying angry words calmly counts against the voice model.
