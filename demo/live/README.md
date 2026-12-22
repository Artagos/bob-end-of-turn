# Live demo: "When should Bob answer?"

Talk into the laptop microphone. At every pause the page races two policies:

- **Bob today**: answers after a fixed **700 ms** of silence.
- **With the model**: at **200 ms** into the silence, the fine-tuned Smart Turn model gives P(you have finished). If p ≥ θ (0.525), Bob answers right away. Otherwise he waits, and answers at the **950 ms** fallback unless you start talking again.

If you start talking again within 3 s, you were only pausing, and any policy that had already answered **interrupted you**. If you stay silent for 3 s, the turn was finished, and the scoreboard counts how fast each policy answered.

## Start

From `ml/turn-taking/`:

```bash
uv run --no-sync python demo/live/server.py
```

Then open **http://localhost:8765** in Chrome, Edge or Firefox, click **Start microphone**, and allow the mic. If 8765 is busy, the server takes the next free port (8766, …) and prints the URL to open. It needs no extra dependencies: the HTTP and WebSocket parts use only the Python standard library.

Keys: **Space** resets the scoreboard · **M** switches between the fine-tuned model and the original Smart Turn v3.2 (θ = 0.5; switching also resets the scoreboard) · **F** toggles full screen (do this when projecting).

## What is on screen

| Panel | Shows |
|---|---|
| Your voice, last 10 s | Mic level per 32 ms frame. Shaded = speech according to Bob's voice detector. Each pause has a dot at 200 ms with the model's p (filled = answer now, hollow = wait), and a red band where someone interrupted you. |
| The race | The current pause: both timers fill up, an "answers" flag pops up where each policy would have answered, then the verdict (✗ Interrupted you! / ✓ Waited for you / ✓ Answered at … ms). A verdict stays up for at least 1.8 s. |
| P(you have finished) | The latest p, with the threshold θ marked. |
| Scoreboard | Pauses this session; how many times each policy interrupted you; average answer time on finished turns. |
| Try this | Things to say that show the effect, and how to fool it. |

## A 2-minute script for the talk

1. Press **F**, then **Start microphone**. Say *"Hi Bob."* and stop. Both answer; the model is usually faster.
2. *"I'd like to order a pizza."* and stop: the model answers at 200 ms, the timer at 700 ms. Point at the "answered 500 ms sooner" line.
3. *"I'd like to order a… [wait about a second] …pizza."* The timer goes off at 700 ms: **"Bob today cut you off"**. The model should have said *wait*. This is the key moment.
4. Hand the mic to the audience: *"Try to fool it."* Typical wins for them: lists ("apples, pears, …"), a flat voice mid-sentence, other languages. A one-word *"Yes."* looks finished, and it is.
5. Optional: press **M** to compare with the original (not fine-tuned) Smart Turn, then **Space** to reset.

## How it mirrors Bob

Same pipeline as the brain's listener (`src/stackchan_agent/listener.py`): Silero VAD v6, the copy bundled with faster-whisper, run on 512-sample (32 ms) frames with the per-frame DC offset removed. A frame is speech if P ≥ 0.5, 160 ms of speech starts an utterance, and the silence count resets on any speech frame. Bob's timer fires at 22 silent frames (704 ms). The model sees exactly the audio up to 200 ms after the pause onset, which matches its training cut. With 32 ms frames, that decision happens 224 ms into the pause in real time.

- Model: `runs/smartturn_ft/main_s0/model_int8dyn.onnx`.
- θ and the fallback are read from `runs/fusion/fallback_ami_headset_bobsim.csv` (row `smartturn_ft_main_s0`), the operating point picked on validation for the Bob-simulated mic.
- The original model is only offered if `data/raw/smartturn/model/smart-turn-v3.2-cpu.onnx` is already cached. The demo never downloads it.
- The browser's noise suppression, AGC and echo cancellation are **off**, as in Bob's listening state. Add `?clean=1` to the URL to turn them on, which can help in a noisy room.
- Answer times on the scoreboard are the policy times (200 / 700 / 950 ms), as in the offline evaluation. The model's own compute time (about 15–40 ms on 4 threads) is shown in the footer.

## Privacy

Audio is never written to disk or logged. The server keeps only an in-memory ring buffer of the last 10 s, which it needs for the model's 8 s window. Only event metadata (times, probabilities) goes to the browser and, with `--verbose`, to the log. The server listens on 127.0.0.1 only.

## Check it without a microphone

```bash
uv run --no-sync python demo/live/server.py --selftest                 # 90 s of an AMI test meeting (ES2004b, headset 1)
uv run --no-sync python demo/live/server.py --selftest some.wav --start 0 --seconds 0 --model orig --realtime
```

This feeds the file through the same session/engine as the WebSocket and prints each pause, decision, answer and verdict, then the scoreboard, model latency (mean/p50/p95) and speed. The last line is `SELFTEST OK` when at least one pause was decided and judged.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Microphone access was blocked" | Click the mic icon in the address bar → Allow → Start again. In Chrome: Settings → Privacy → Site settings → Microphone. |
| "secure page" message | Open `http://localhost:PORT`, not `http://127.0.0.1` or a LAN IP (browsers only allow the mic on localhost or https). |
| Red bar "Lost the demo server" | The server stopped. Start it again; the page reconnects by itself. |
| The level moves but "speech" never lights up | Speak closer, or check the input device in the system sound settings. Try `?clean=1`. |
| Audience noise counts as speech, so pauses never end or "interrupted" fires on laughter | Use a headset or a close mic; or `--vad-threshold 0.7`. |
| `cannot listen on …` | Another copy is running: stop it, or pass `--port 8770`. |
| Laggy on an old laptop | `--threads 2`, or close other apps. The model runs once per pause; the VAD costs <1 ms per frame. |

## Limitations

- English-trained (AMI meetings). Other languages work only by accident.
- Laptop mic ≠ Bob's mic. θ was picked on simulated Bob audio, so expect somewhat different behaviour on a laptop.
- "Finished" means you were silent for 3 s. In a real conversation Bob's answer would change what you do next; here nobody answers.
- Anything the voice detector calls speech, including other people in the room, counts as you resuming.

Files: `server.py` (pipeline, HTTP + WebSocket server, selftest), `index.html` (the page), `worklet.js` (mic capture → 16-bit PCM chunks).
