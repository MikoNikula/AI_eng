# Assignment 3: Painter-Critic ADK Drawing System

## Subject

The chosen subject is a red fox in a moonlit forest. The exact prompt is:

> Create a charming pixel-art red fox sitting in a moonlit forest. Use a clear 200x200 composition: pale full moon in the upper left, dark blue and teal pine silhouettes, an orange-red fox in the center with cream cheeks and tail tip and a bright ground mist line.

## Requirements

- Python 3.11 or newer
- University network or University VPN
- Google ADK 2.14.1 and LiteLLM 1.109.1

## Setup

From the `task2` folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `LEHMUS_API_KEY` to a valid Lehmus API key. Never commit `.env`.

Verify the pinned ADK version:

```powershell
python -c "import google.adk; print(google.adk.__version__)"
```

The version should print `2.14.1`.

## Run

```powershell
python main.py
```

The run writes:

- `images/round_001.png`, `images/round_002.png` and subsequent rounds
- `conversation_log.txt`

The run stops when the Critic calls ADK's `exit_loop` tool, when its structured response says `Decision: STOP`, or after `LoopAgent` reaches 30 iterations.

## Architecture and design

The system uses Google ADK's `LoopAgent` orchestration. Each loop iteration is exactly one Painter step followed by one Critic step, for a maximum of 30 iterations. The Painter is an `LlmAgent` with four drawing tools: `draw_rectangle`, `draw_circle`, `draw_line` and `clear_canvas`. An ADK `after_agent_callback` snapshots each completed Painter round. The Critic is a separate `LlmAgent` that can use ADK's built-in `exit_loop` tool.

Before each Painter or Critic model call, an ADK `before_model_callback` reads the current PNG and adds it to `LlmRequest.contents` as an inline `google.genai.types.Part`. Therefore, the Critic evaluates the actual rendered pixels rather than a text description. LiteLLM converts that ADK image part to the OpenAI-compatible vision format.

The loop pattern is appropriate because the critic should control stop decisions while the Painter and Critic need to exchange feedback repeatedly. A shared 200x200 RGB canvas is used. Individual tools receive coordinates and colors then modifies that canvas directly.

Each Painter turn is saved in two ways. The Painter can call `save_round` and an ADK `after_agent_callback` also saves the canvas if the Painter finishes without calling that tool. This is the boundary that updates `round_image` and guarantees the Critic has a real PNG to inspect. Once `save_round` is called, the Painter's `before_model_callback` returns a completed ADK response instead of sending another request to the model. This ends the Painter turn and hands control to the Critic, preventing repeated drawing/tool calls from overwriting the same round image.

The conversation log has explicit Painter and Critic lifecycle lines. `before_critic_callback` records that the Critic started and `after_critic_callback` records when its review finished. Model text feedback is also logged under `[Critic]` as normal ADK events. A Critic response containing `Decision: STOP` deterministically sets ADK's loop escalation action, even if the model fails to call `exit_loop` itself. Each new run clears the previous conversation log and numbered round images.

## Observations

The latest successful run produced three saved images. Round 1 established the moon, night colors, fox and ground line. Round 2 added tapered pine-like shapes and fox ears. Round 3 refined the tail and foreground/background layering. The artwork remains geometric and blocky, which is a limitation of drawing with basic shapes on a small canvas, but the subject is recognizable and shows visible iterative changes. The Critic reviewed the third image, returned `Decision: STOP` and ended the loop. Although the critic decided to stop, the image still could have been better with more iterations.
