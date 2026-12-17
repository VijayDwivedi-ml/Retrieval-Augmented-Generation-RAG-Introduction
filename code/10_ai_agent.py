import os
import re
import json
from dotenv import load_dotenv
from groq import Groq, BadRequestError

# 1. Setup Groq Client
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


# 2. Define Real & Simulated Tools
def calculator(expression: str) -> str:
    try:
        allowed = "0123456789+-*/(). "
        if not expression or not all(c in allowed for c in expression):
            return "Error: Invalid characters in expression"
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception:
        return "Error: Calculation failed"


def weather(city: str) -> str:
    # Simulated API response for classroom demo
    sample_weather = {
        "bangalore": "24°C, Partly Cloudy",
        "new york": "14°C, Clear Skies",
        "london": "11°C, Light Rain",
    }
    return sample_weather.get(city.strip().lower(), f"22°C, Sunny in {city.strip()}")


def search_web(query: str) -> str:
    # Simulated knowledge lookup for classroom demo
    return f"Top search result for '{query}': Enterprise AI adoption grew 42% in 2026."


# 3. Agent Blueprint (Goal, Tools, and Decision Rules)
SYSTEM_PROMPT = """
You are a helpful AI Operations Agent.
Your GOAL is to answer the user's request accurately, using tools when needed.

Available tools (respond with EXACTLY one line, no markdown, no code fences, no extra text):
CALCULATOR: <math expression>   e.g. CALCULATOR: 145 * 18
WEATHER: <city name>            e.g. WEATHER: Bangalore
SEARCH: <search query>          e.g. SEARCH: enterprise AI adoption 2026

When you have enough information to answer, respond with:
FINAL: <your final answer>

Rules:
- Use only ONE tool per step.
- After each tool call you will receive a message starting with "Observation:".
- Never write explanations before the tool line.
"""

# Matches: FINAL: ..., CALCULATOR: ..., WEATHER: ..., SEARCH: ...
TOOL_RE = re.compile(r"(?im)^\s*(FINAL|CALCULATOR|WEATHER|SEARCH)\s*:\s*(.+?)\s*$")


def parse_decision(text):
    """Return (TOOL, arg) or (None, text). Handles None, fences, case, quotes."""
    if not text:
        return None, None
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)   # strip opening fence
    text = re.sub(r"\s*```$", "", text).strip()     # strip closing fence

    m = TOOL_RE.search(text)
    if m:
        return m.group(1).upper(), m.group(2).strip().strip('"\'`')
    return None, text


def call_model(memory):
    """
    Call Groq. If the model illegally emits a native tool call (gpt-oss
    reasoning models do this even with tool_choice=none), recover by
    parsing the failed_generation payload into our prefix format.
    Returns raw text suitable for parse_decision().
    """
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=memory,
            temperature=0.0,
        )
        return response.choices[0].message.content
    except BadRequestError as e:
        body = e.body if isinstance(e.body, dict) else {}
        err = body.get("error", body)
        failed = err.get("failed_generation")
        if not failed:
            raise  # unrelated 400 — re-raise

        try:
            call = json.loads(failed)
        except json.JSONDecodeError:
            raise  # can't recover, re-raise

        tool_name = call.get("name", "").upper()
        args = call.get("arguments", {}) or {}
        # Flatten whatever argument key the model chose
        arg_val = next(iter(args.values()), "") if isinstance(args, dict) else str(args)
        raw = f"{tool_name}: {arg_val}"
        print(f"[Recovered from 400 tool_use_failed] → {raw}")
        return raw


def run_agent(user_request: str, max_steps: int = 6):
    print(f"\n--- New Goal: {user_request} ---")

    # Short-term memory stores the conversation + tool observations
    memory = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_request},
    ]
    last_action = None

    for step in range(1, max_steps + 1):
        # STEP A: Reasoning / Decision
        raw = call_model(memory)
        tool, arg = parse_decision(raw)
        print(f"\n[Step {step} - Raw]: {raw!r}")
        print(f"[Step {step} - Parsed]: tool={tool}, arg={arg!r}")

        # STEP B: Check if Goal is Complete
        if tool == "FINAL":
            print(f"\n✅ [Final Answer]: {arg}")
            return arg

        # STEP C: Tool Execution & Observation
        if tool in ("CALCULATOR", "WEATHER", "SEARCH"):
            action = (tool, arg)
            if action == last_action:
                print("⚠️ Repeated identical tool call; forcing stop.")
                break
            last_action = action

            if tool == "CALCULATOR":
                observation = calculator(arg)
            elif tool == "WEATHER":
                observation = weather(arg)
            else:
                observation = search_web(arg)

            print(f"[Step {step} - Tool Observation]: {observation}")

            # STEP D: Update Short-Term Memory for Next Loop Iteration
            memory.append({"role": "assistant", "content": f"{tool}: {arg}"})
            memory.append({"role": "user", "content": f"Observation: {observation}"})
            continue

        # Fallback: model replied with plain text (no prefix) → treat as final
        print(f"\n✅ [Final Answer (fallback)]: {arg}")
        return arg

    print("\n⚠️ Reached max steps without a final answer.")
    return None


if __name__ == "__main__":
    # Optional: print which model is in use
    print(f"Using model: {MODEL}")

    user_input = input("Ask the Agent (e.g., 'What is 145 * 18 and weather in Bangalore?'): ")
    run_agent(user_input)