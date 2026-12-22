# Demo runbook: "Try to fool it"

Three demos, from most fun to safest. Each one compares Bob's fixed 700 ms silence timer with the fine-tuned
end-of-turn model (decides 200 ms into a pause; threshold 0.525 and a 950 ms fallback, both picked on validation).
None of them stores audio.

| # | Demo | Needs | Opens at |
|---|---|---|---|
| 1 | Live microphone | laptop mic (a headset mic is better in a noisy room) | http://localhost:8765 |
| 2 | Real meeting moments (replay) | nothing: one offline HTML file | `demo/replay/index.html` |
| 3 | Bob in shadow mode | Bob on the same Wi-Fi, brain started with `--turn-shadow` | http://localhost:8766/shadow |

## 10 minutes before the talk

1. Plug the laptop in and stop heavy jobs (model latency rises from ~15 ms to 100+ ms under load).
2. **Demo 1**, terminal 1 (from `ml/turn-taking/`):
   `uv run --no-sync python demo/live/server.py`
   Open the URL it prints, click **Start microphone**, allow it, say one test sentence. **F** = full screen,
   **Space** = reset the scoreboard, **M** = switch to the original (not fine-tuned) Smart Turn.
3. **Demo 2**: open `demo/replay/index.html` in the browser (a snap browser cannot open files under `.claude/`:
   copy it first, e.g. `cp demo/replay/index.html ~/Desktop/bob-replay.html`). Check the sound plays.
4. **Demo 3** (optional, only if Bob is connected), terminal 2 (from the repository root):
   `uv run stackchan-agent run --xiaozhi -v --llm claude_haiku --understanding claude_haiku --vision claude_haiku --turn-shadow`
   then open http://localhost:8766/shadow. Bob behaves exactly as always; the page shows what the model would do.

## During the talk (3–4 minutes)

- **Demo 1.** Say *"I'd like to order a pizza."* and stop: the model answers at 200 ms, the timer still counts to
  700. Then *"I'd like to order a…"*, hold one second, *"…pizza"*: the timer cuts in, the model should wait.
  Invite someone to fool it: one-word answers, *"so…"*, lists (*"apples, pears, and…"*). When short phrases fool it,
  say: "that is exactly the weakness on the previous slide".
- **Demo 2.** ←/→ move, **Space** plays up to 200 ms into the pause, **1**/**2** record the room's guess
  (finished / pausing), **R** reveals (again = show all), **S** slow motion, **B** plays what Bob's microphone
  would hear. Cards 1–6 are wins, 7–8 are honest failures. The last two slides give the test-set numbers and how
  the examples were picked.
- **Demo 3.** Talk to Bob normally; the screen shows, per pause, "timer: 700 ms" vs the model's call and who was
  right.

## If something goes wrong

| Problem | Fix |
|---|---|
| Port 8765 busy | the server picks the next free port and prints it |
| Mic denied / no mic | browser site settings → allow microphone; or go straight to demo 2 |
| Room noise or laughter counts as "you kept talking" | use a headset, or start with `--vad-threshold 0.7` |
| Bob not connecting | skip demo 3; backup without Bob: `uv run --no-sync python scripts/turn_shadow_replay.py ml/turn-taking/data/raw/ami/audio/EN2002a/EN2002a.Headset-1.flac --start 300 --seconds 60 --realtime --jsonl /tmp/shadow.jsonl` and `uv run --no-sync python scripts/turn_shadow_view.py --jsonl /tmp/shadow.jsonl` → http://localhost:8790 (repository root) |
| Everything fails | demo 2 needs nothing but a browser |

Details: `live/README.md` (live demo), `scripts/build_demo_replay.py` (how replay examples are chosen; rebuild with
`uv run --no-sync python scripts/build_demo_replay.py`), `src/stackchan_agent/hearing/turn_shadow.py` (shadow mode).

Limits worth saying out loud: English-trained; a laptop mic is not Bob's mic; "finished" in demo 1 means 3 s of
silence, since nobody actually answers.
