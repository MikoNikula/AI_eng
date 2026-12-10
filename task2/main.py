import asyncio
import io
import re
import warnings
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from PIL import Image, ImageDraw
from google.adk import Runner
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import InMemorySessionService
from google.adk.tools import ToolContext, exit_loop
from google.genai import types


warnings.filterwarnings(
    "ignore",
    message=r"LoopAgent is deprecated in favor of Workflow.*",
    category=DeprecationWarning,
)


CANVAS_SIZE = 200
MAX_ROUNDS = 30
OUTPUT_DIR = Path(__file__).resolve().parent / "images"
LOG_PATH = Path(__file__).resolve().parent / "conversation_log.txt"
SUBJECT_PROMPT = (
    "Create a charming pixel-art red fox sitting in a moonlit forest. "
    "Use a clear 200x200 composition: pale full moon in the upper left, "
    "dark blue and teal pine silhouettes, an orange-red fox in the center "
    "with cream cheeks and tail tip, and a bright ground mist line."
)

CANVAS = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "#0b1026")
ROUND_COUNT = 0


def draw_rectangle(
    x: int,
    y: int,
    width: int,
    height: int,
    color: str,
    outline: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> dict:
    """Draw a solid rectangle or outlined rectangle on the 200x200 canvas."""
    box = (max(0, x), max(0, y), min(CANVAS_SIZE, x + width), min(CANVAS_SIZE, y + height))
    ImageDraw.Draw(CANVAS).rectangle(box, fill=color, outline=outline)
    return {"status": "success", "tool": "draw_rectangle", "box": box, "color": color}


def draw_circle(
    cx: int,
    cy: int,
    radius: int,
    color: str,
    outline: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> dict:
    """Draw a filled circle or circle outline, specified by center and radius."""
    box = (
        max(0, cx - radius),
        max(0, cy - radius),
        min(CANVAS_SIZE, cx + radius),
        min(CANVAS_SIZE, cy + radius),
    )
    ImageDraw.Draw(CANVAS).ellipse(box, fill=color, outline=outline)
    return {"status": "success", "tool": "draw_circle", "box": box, "color": color}


def draw_line(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str,
    width: int = 2,
    tool_context: Optional[ToolContext] = None,
) -> dict:
    """Draw a straight line on the canvas, useful for pines, branches, and fox features."""
    ImageDraw.Draw(CANVAS).line(
        (max(0, x1), max(0, y1), min(CANVAS_SIZE - 1, x2), min(CANVAS_SIZE - 1, y2)),
        fill=color,
        width=max(1, width),
    )
    return {
        "status": "success",
        "tool": "draw_line",
        "start": [x1, y1],
        "end": [x2, y2],
        "color": color,
        "width": width,
    }


def clear_canvas(
    color: str = "#0b1026",
    tool_context: Optional[ToolContext] = None,
) -> dict:
    """Clear the entire 200x200 canvas and fill it with one color."""
    CANVAS.paste(color, (0, 0, CANVAS_SIZE, CANVAS_SIZE))
    return {"status": "success", "tool": "clear_canvas", "color": color}


def save_round(tool_context: ToolContext) -> dict:
    """Save the Painter's current canvas as a numbered PNG and complete this round."""
    return save_current_round(tool_context)


def save_current_round(ctx) -> dict:
    global ROUND_COUNT
    existing_path = ctx.state.get("round_image")
    if ctx.state.get("painter_round_saved", False) and existing_path:
        path = Path(str(existing_path))
        if path.is_file():
            return {
                "status": "success",
                "tool": "save_round",
                "round": ROUND_COUNT,
                "path": str(path),
                "duplicate": True,
            }
    ROUND_COUNT += 1
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"round_{ROUND_COUNT:03d}.png"
    CANVAS.save(path, format="PNG")
    ctx.state["round"] = ROUND_COUNT
    ctx.state["round_image"] = str(path)
    ctx.state["painter_round_saved"] = True
    return {"status": "success", "tool": "save_round", "round": ROUND_COUNT, "path": str(path)}


def before_painter_callback(ctx) -> None:
    ctx.state["painter_round_saved"] = False


def after_painter_callback(ctx) -> None:
    """Guarantee one PNG is saved whenever the Painter agent finishes."""
    if not ctx.state.get("painter_round_saved", False):
        save_current_round(ctx)
    path = Path(str(ctx.state["round_image"]))
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(f"[SYSTEM] Painter completed round {ROUND_COUNT}: saved {path.name}\n")


def before_critic_callback(ctx) -> None:
    ctx.state["critic_stop_requested"] = False
    round_number = ctx.state.get("round", 0)
    round_path = ctx.state.get("round_image", "")
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(
            f"[SYSTEM] Critic starting review for round {round_number}: "
            f"{Path(str(round_path)).name}\n"
        )


def after_model_critic_callback(ctx, llm_response) -> None:
    if not llm_response.content:
        return
    response_text = "\n".join(
        part.text or ""
        for part in llm_response.content.parts or []
        if part.text
    )
    if re.search(r"^\s*Decision\s*:\s*STOP\b", response_text, re.IGNORECASE | re.MULTILINE):
        ctx.state["critic_stop_requested"] = True


def after_critic_callback(ctx) -> Optional[types.Content]:
    round_number = ctx.state.get("round", 0)
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(f"[SYSTEM] Critic completed review for round {round_number}\n")
    if ctx.state.get("critic_stop_requested", False):
        ctx.actions.escalate = True
        with LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(
                f"[SYSTEM] Critic's STOP decision escalated; ending after round {round_number}\n"
            )
        return types.Content(
            role="model",
            parts=[types.Part.from_text(text="Critic decided STOP; ending the drawing loop.")],
        )
    return None


def _image_bytes(path: Optional[Path] = None) -> tuple[bytes, Path]:
    if path is not None and path.is_file():
        data = path.read_bytes()
        return data, path
    buffer = io.BytesIO()
    CANVAS.save(buffer, format="PNG")
    return buffer.getvalue(), OUTPUT_DIR / "current_canvas.png"


def _attach_current_canvas(callback_name: str):
    def callback(ctx, llm_request):
        if callback_name == "painter" and ctx.state.get(
            "painter_round_saved", False
        ):
            with LOG_PATH.open("a", encoding="utf-8") as log:
                log.write(
                    f"[SYSTEM] Painter turn ended after saving round "
                    f"{ctx.state.get('round', 0)}; handing off to Critic.\n"
                )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Drawing saved; handing off to Critic.")],
                ),
                turn_complete=True,
            )

        round_path = Path(str(ctx.state.get("round_image", "")))
        if callback_name == "painter":
            image_data, image_path = _image_bytes()
        else:
            if not round_path.is_file():
                saved = save_current_round(ctx)
                round_path = Path(str(saved["path"]))
            image_data, image_path = _image_bytes(round_path)

        llm_request.contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=f"ACTUAL CANVAS IMAGE ({image_path.name}). Inspect this image visually."
                    ),
                    types.Part.from_bytes(data=image_data, mime_type="image/png"),
                ],
            )
        )
        with LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(
                f"[VISION] {callback_name}: attached actual PNG {image_path.name}\n"
            )
        return None

    return callback


load_dotenv()


def build_model() -> LiteLlm:
    import os

    api_key = os.environ.get("LEHMUS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "LEHMUS_API_KEY is not set. Copy .env.example to .env and add the Lehmus API key."
        )
    return LiteLlm(
        model="openai/jwwqblcgkizlhxjjbkcp",
        api_base="https://api.lehmus-ai.oulu.fi/v1",
        api_key=api_key,
        timeout=240,
        num_retries=0,
    )


def build_agents(model: LiteLlm) -> LoopAgent:
    painter = LlmAgent(
        name="Painter",
        model=model,
        instruction=(
            "You are the Painter in a two-agent art system. "
            "The subject is: " + SUBJECT_PROMPT + " "
            "Draw only with your drawing tools. Use many-pixel shapes, not single pixels. "
            "On round 1, create a strong initial composition. "
            "On later rounds, read the Critic feedback from conversation state and modify the canvas. "
            "You receive the actual canvas image visually through a PNG attachment before each turn. "
            "Use draw_rectangle, draw_circle, and draw_line for the artwork. "
            "When the drawing is complete for this round, call save_round exactly once as the final action. "
            "Do not call exit_loop."
        ),
        tools=[clear_canvas, draw_rectangle, draw_circle, draw_line, save_round],
        before_model_callback=_attach_current_canvas("painter"),
        before_agent_callback=before_painter_callback,
        after_agent_callback=after_painter_callback,
        include_contents="default",
    )

    critic = LlmAgent(
        name="Critic",
        model=model,
        instruction=(
            "You are the Critic in a two-agent art system. "
            "The target subject is: " + SUBJECT_PROMPT + " "
            "You receive the actual round image as a PNG attachment. Base every assessment on the visual output. "
            "Respond in exactly this structure:\n"
            "What works well:\n- ...\n"
            "What should change:\n- ...\n"
            "Suggestions for the next Painter round:\n- ...\n"
            "Decision: CONTINUE or STOP\n"
            "Continue while the composition can clearly improve. Stop only when the subject is recognizable "
            "and the major composition, silhouette, balance, and colors are complete. "
            "If you decide STOP, call the exit_loop tool after giving the structured feedback."
        ),
        tools=[exit_loop],
        before_model_callback=_attach_current_canvas("critic"),
        after_model_callback=after_model_critic_callback,
        before_agent_callback=before_critic_callback,
        after_agent_callback=after_critic_callback,
        include_contents="default",
    )

    return LoopAgent(
        name="PainterCriticLoop",
        description="Alternates Painter and Critic for at most 30 drawing rounds.",
        sub_agents=[painter, critic],
        max_iterations=MAX_ROUNDS,
    )


def extract_text(event) -> str:
    if not event.content or not event.content.parts:
        return ""
    texts = []
    for part in event.content.parts:
        if getattr(part, "text", None):
            texts.append(part.text)
        if getattr(part, "function_call", None):
            call = part.function_call
            texts.append(f"[Tool call: {call.name} {dict(call.args or {})}]")
        if getattr(part, "function_response", None):
            response = part.function_response
            texts.append(f"[Tool result: {dict(response.response or {})}]")
    return "\n".join(texts)


async def run() -> None:
    global ROUND_COUNT
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_round in OUTPUT_DIR.glob("round_*.png"):
        old_round.unlink()
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write("Painter-Critic conversation log\n")
        log.write(f"Subject: {SUBJECT_PROMPT}\n")
        log.write(f"Canvas: {CANVAS_SIZE}x{CANVAS_SIZE}\n")
        log.write("Max rounds: 30\n\n")

    CANVAS.paste("#0b1026", (0, 0, CANVAS_SIZE, CANVAS_SIZE))

    model = build_model()
    root_agent = build_agents(model)
    sessions = InMemorySessionService()
    session = await sessions.create_session(
        app_name="task2_painter_critic",
        user_id="user",
        session_id="drawing-session",
        state={"round": 0, "subject": SUBJECT_PROMPT},
    )
    runner = Runner(
        app_name="task2_painter_critic",
        agent=root_agent,
        session_service=sessions,
    )

    new_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=f"Start drawing: {SUBJECT_PROMPT}")],
    )

    try:
        async for event in runner.run_async(
            user_id="user",
            session_id=session.id,
            new_message=new_message,
        ):
            text = extract_text(event)
            if text:
                author = event.author or "system"
                print(f"\n[{author}]")
                print(text)
                with LOG_PATH.open("a", encoding="utf-8") as log:
                    log.write(f"[{author}] {text}\n")
    except Exception as exc:
        if ROUND_COUNT == 0:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / "round_001.png"
            CANVAS.save(path, format="PNG")
            ROUND_COUNT = 1
            print(f"\n[SYSTEM] Saved partial first-round canvas: {path}")
        error_text = f"{type(exc).__name__}: {exc}"
        print(f"\n[SYSTEM] Model run stopped with an error: {error_text}")
        with LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(f"[SYSTEM] Model run stopped with an error: {error_text}\n")
        raise

    print(f"\nSaved {ROUND_COUNT} round image(s) to {OUTPUT_DIR}")
    print(f"Conversation log: {LOG_PATH}")


if __name__ == "__main__":
    asyncio.run(run())
