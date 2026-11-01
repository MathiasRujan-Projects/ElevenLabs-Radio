# F1 26 Race Engineer Radio

Standalone generator for 96 prerecorded Formula 1 race-engineer radio messages. Each message becomes its own MP3. The files are for a later playback stage in the F1 26 race engineer. This project does not read telemetry, choose strategy, or play audio.

Priority is information for that later stage. It does not authorize playback. The race engineer must validate the triggering condition before a clip is played.

## Layout

```text
ElevenLabs-Radio/
├── generate.py
├── config.py
├── messages.json
├── requirements.txt
├── .env.example
├── audio/
│   └── START, RACE, PIT, STRAT, TYRE, TEMP, FUEL, PACE, TRAFFIC, FLAG, CAR, COMMS
├── metadata/manifest.json    created on the first successful generation
└── tests/test_generator.py
```

`messages.json` is the script. `metadata/manifest.json` is the playback index and is written beside the audio, not inside the MP3s.

## Install

The ElevenLabs SDK contains very long filenames. On Windows, installing it inside this project folder can fail unless long paths are enabled. This environment uses a short virtual environment at `C:\elr`.

```powershell
cd C:\Users\mathi\Desktop\BachelorProject\ElevenLabs-Radio
python -m venv C:\elr
C:\elr\Scripts\python.exe -m pip install -r requirements.txt
```

Tested with Python 3.11 and `elevenlabs` 2.74.1.

Copy `.env.example` to `.env` if you do not already have one. `.env` is gitignored. The API key is never printed.

## Voice ID

British pronunciation comes from the voice. `ELEVENLABS_LANGUAGE_CODE=en` does not turn another accent into British English.

1. Create an original voice with ElevenLabs Voice Design, or pick a Voice Library voice. Describe a calm British man with clear diction and a measured pace, suitable for a Formula 1 race engineer. Do not name a real driver, commentator, or engineer, and do not ask for an impression of one.
2. Open the voice in My Voices. Copy the voice ID from the voice details or from the URL. It is the short id, not the display name.
3. Set `ELEVENLABS_VOICE_ID=` in `.env`. The equals sign is required. A line without `=` is ignored, and the value is not printed.
4. Run the account check below. It reads the voice name and accent label. It does not generate speech.

The voice currently configured on this account is **Eddie Stirling - British Corporate, Clear & Reliable** (`professional`, accent `british`, male, middle-aged, informative). Confirm that this is the voice you want before spending credits.

## Model and audio tags

`ELEVENLABS_MODEL_ID` stays `eleven_v4`. SDK 2.74.1 exposes that id, and this account lists Eleven v4 with `can_do_text_to_speech=true` and `character_cost_multiplier=1.0`.

Eleven v4 accepts audio tags as delivery direction. They are freeform bracket instructions, not a fixed menu. `[excited]` appears in ElevenLabs' published examples. The other tags in this library (`[focused]`, `[calm]`, `[firm]`, `[urgent]`, `[confident]`, `[reassuring]`, `[serious]`) follow that adjective pattern but are not in the published example list. They were left unchanged.

`[urgent]` is the tag most likely to sound like shouting. `[excited]` can sound theatrical on `TRAFFIC_006` and `FLAG_008`. If a listening clip is wrong, the dry-run prints a more controlled alternative. Edit `messages.json` yourself before a larger batch. The generator will not switch models or rewrite tags on its own.

Models outside Eleven v3 / v4, including Flash and Multilingual v2, are refused because they can speak the brackets aloud.

Generation sends only stability and similarity. Eleven v4 does not use style or speed. No `audio_effects` value is sent, so the source MP3s stay dry: no static, no music, and no extra normalization. Text normalization is `off`. Edge silence is left as ElevenLabs returns it so the voice is not altered before the listening test.

Default stability is `0.75` and similarity is `0.75`, so the delivery stays controlled. Eleven v4 only applies stability and similarity. If the direction tags are ignored, lower stability toward `0.55` and regenerate. A settings change produces a new signature, so older files are not reused.

## Commands

```powershell
C:\elr\Scripts\python.exe generate.py --dry-run
C:\elr\Scripts\python.exe generate.py --generate PIT_001
C:\elr\Scripts\python.exe generate.py --generate-category PIT
C:\elr\Scripts\python.exe generate.py --generate-all
C:\elr\Scripts\python.exe generate.py --regenerate PIT_001
C:\elr\Scripts\python.exe generate.py --validate
C:\elr\Scripts\python.exe generate.py --verify-account
```

`--dry-run` and `--validate` make no API request. `--verify-account` reads models, the voice, and the subscription. It does not generate speech.

A paid command prints the estimate, then waits. Type `yes` exactly. `--confirm` is the non-interactive approval. Anything else cancels the batch before a speech request. The batch budget defaults to 250 estimated credits. `--budget` overrides it for one process.

Files that already match the text, voice, model, and settings are skipped. A local MP3 with no manifest metadata is held and is not replaced unless you pass `--regenerate`. An interrupted batch can be started again: missing or failed clips are the ones sent. Retries use exponential backoff and stop after `ELEVENLABS_MAX_RETRIES` (default 3 retries, 4 attempts). Authentication errors stop the rest of the batch.

## Credit estimate

The dry-run on 21 October 2026, with no audio on disk:

| Selection | Messages | Characters submitted | Estimated credits | Estimated list price |
| --- | --- | --- | --- | --- |
| Full library | 96 | 3822 | 3822 | $0.305760 |
| Listening test | 3 | 84 | 84 | $0.006720 |

These are estimates, not a quote. The credit figure uses 1 credit per submitted character, including the audio tag. That matches this account's Eleven v4 `character_cost_multiplier` of 1.0. The dollar figure uses the published API list price of $0.08 per 1,000 characters for `eleven_v4`. Subscription credits and API dollar billing are different units.

The full library is above the default budget of 250, so `--generate-all` stops before any speech request. The three-clip test is inside the budget.

The API key can list models and read this voice. It does not have `user_read`, so the subscription balance could not be read. The first paid generation also needs permission to call text-to-speech.

## Listening test

Do not generate the other 93 messages until these three sound right:

```powershell
C:\elr\Scripts\python.exe generate.py --generate PIT_001 TYRE_001 FUEL_004
```

`PIT_001` is urgent, `TYRE_001` is calm, and `FUEL_004` is firm. The command prints the estimate and waits for `yes`. No audio has been generated yet.

## Manifest

After a successful generation, another Python program can load `metadata/manifest.json`:

```python
import json
from pathlib import Path

manifest = json.loads(Path("metadata/manifest.json").read_text(encoding="utf-8"))
entry = manifest["messages"]["PIT_001"]
if entry["available"]:
    path = Path(manifest["audio_root"]) / entry["filename"]
```

Each entry has `id`, `text`, `priority`, `filename`, `category`, `available`, `voice_id`, `model_id`, and `settings_signature`. `available` is true only when the MP3 is present and matches the current line, voice, model, and settings. `lookup_message` and `available_audio_path` in `generate.py` do the same lookup.

## Hybrid radio engine

`radio_assembly/` plays a transmission as `RADIOEFFECT/OPENING.mp3`, then the spoken segments, then `RADIOEFFECT/CLOSING.mp3`. The effects play once per transmission, never between segments. Each segment is resolved in this order:

1. A complete prerecorded message such as `PIT_001`, or a recorded override listed in `overrides.json`.
2. A sentence assembled from recorded fragments, for example `P_GAP_AHEAD_IS` + `N_SEC_2_4` ("Gap ahead is" + "two point four seconds.").
3. `needs_dynamic_tts`. The report gives the exact text to send to real-time TTS. If any segment needs TTS, no audio is produced, so incomplete speech is never played.

`radio_catalog.json` is what GPT should read. It lists the 96 complete messages and the numerical templates, not the hundreds of fragment files. GPT returns a plan of message ids and template ids. Your code fills the template slots from the ML snapshot and calls `RadioEngine`. Never send `fragments.json` to the model.

```python
from radio_assembly.catalog import calls_from_plan
from radio_assembly.engine import RadioEngine
from radio_assembly.readings import Reading

snapshot = {"fuel_laps_left": Reading("fuel_laps_left", 12.8, "laps", "prediction", True)}
calls = calls_from_plan(
    [{"message": "COMMS_004"}, {"template": "FUEL_LAPS_LEFT", "from": {"laps": "fuel_laps_left"}}],
    snapshot,
)
plan = RadioEngine.from_project(".").plan(calls)
```

Values come only from a `Reading` with `source` set to `telemetry` or `prediction` and `validated=True`. Quantity, unit and plausible range are checked. A bare number is refused. Values below 10 are spoken to one decimal (2.43 s becomes "two point four"); values from 10 up are spoken as whole numbers. Rates under one second are spoken in tenths. Values outside the recorded vocabulary fall back to dynamic TTS.

Templates: `GAP_AHEAD`, `GAP_BEHIND`, `PACE_GAIN_RATE`, `PACE_LOSS_RATE`, `GAINED_OVER_LAPS`, `LOST_OVER_LAPS`, `FUEL_LAPS_LEFT`, `FUEL_MARGIN`, `TYRE_WEAR`, `PIT_WINDOW_OPENS`, `LAPS_REMAINING`.

Fuel is spoken in laps, never kilograms. `FUEL_LAPS_LEFT` uses `strategy_sim.fuel_laps_left` and always rounds down, so 12.8 becomes "We have fuel for twelve more laps." Below one lap it plays the existing `FUEL_007` ("Fuel is critical. Save fuel now."). `FUEL_MARGIN` uses `fuel_margin_laps`: surplus, shortfall, or "Fuel is right on target." The kilogram clips stay on disk for logs and are not used on the radio.

Each number is recorded together with its unit and ends its sentence, so its last word keeps a natural ending. A sentence is at most an opening phrase plus one or two recorded parts:

| Clips | Range | Example |
|---|---|---|
| `N_SEC_*` | 0.1–9.9 s, 10–100 s | "two point four seconds." |
| `N_KG_*` | 0.0–9.9 kg, 10–110 kg | Kept, not used on the radio |
| `N_FUEL_LAPS_*` | 1–80 laps | "twelve more laps." after "We have fuel for" |
| `N_FUEL_PLUS_*` | 0.1–3.0 laps | "zero point three laps." after "Fuel margin is plus" |
| `N_FUEL_SHORT_*` | 0.1–3.0 laps | "zero point four laps short on fuel." after "We are" |
| `N_PCT_*` | 0–100 % | "forty-eight percent." |
| `N_TENTHS_LAP_*` | 0.1–0.9 s | "three tenths per lap." |
| `N_SEC_LAP_*` | 1.0–5.0 s | "one point two seconds per lap." |
| `N_LAPS_REM_*` | 1–80 | "Five laps remaining." |
| `N_WINDOW_*` | 2–20 laps | "Over the last five laps," then "you've gained" + `N_SEC_*` |
| `N_INT_*_END` | 1–80 | "twenty-three." after "Pit window opens on lap" |

```python
from radio_assembly.engine import MessageCall, RadioEngine, TemplateCall
from radio_assembly.readings import Reading

engine = RadioEngine.from_project(".")
plan = engine.plan([TemplateCall("GAP_AHEAD", {"gap": Reading("gap_ahead", 2.4, "s", "telemetry", True)})])
if plan.status == "ready":
    samples = engine.render(plan).samples
else:
    print(plan.dynamic_requests)
```

The assembler trims edge silence to 15 ms with 4 ms fades and evens fragment levels (up to 6 dB). It normalizes speech to -20 dBFS with a -1 dBFS peak ceiling, and leaves 20 ms between fragments and 350 ms between sentences. Joins with a loudness jump over 9 dB, a pitch jump over 4 semitones, or speech touching the clip edge are flagged for review in the report. A flagged join can be replaced by a prerecorded override in `overrides.json`.

Fragments are only played when `metadata/fragments_manifest.json` shows the same voice, model and settings signature as the 96 messages, the same text and context, and an unchanged checksum.

```powershell
C:\elr\Scripts\python.exe generate_fragments.py --dry-run --pilot --list
C:\elr\Scripts\python.exe generate_fragments.py --dry-run --all
C:\elr\Scripts\python.exe generate_fragments.py --generate --pilot
C:\elr\Scripts\python.exe generate_fragments.py --validate
C:\elr\Scripts\python.exe preview.py --examples
C:\elr\Scripts\python.exe preview.py --say PIT_002 --say GAP_AHEAD:gap=2.4 --format wav
```

`generate_fragments.py` sends preceding sentence text as `previous_text` so a clip is voiced mid-sentence. It never sends `next_text`: with it, Eleven v4 cuts the last word short ("two point fo"). It records the billed `character-cost`, stops if a request costs much more than estimated, and `--reported-cap` stops before the reported total could pass a limit. The audio tag has not been billed so far, so real cost has been close to the untagged text length. The same budget and `yes` confirmation apply as for `generate.py`. `FRAGMENT_AUDIO_TAG` in `.env` may be empty (the default) or `[focused, concise]`.

`preview.py` makes no ElevenLabs request. It writes audio and a JSON report to `previews/`. Preview values are marked as such and are refused outside preview mode.

## Tests

```powershell
C:\elr\Scripts\python.exe -m pytest
```

The tests use fake audio responses. They do not call ElevenLabs.
