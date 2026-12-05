"""End-to-end system tests against the RUNNING stack (real LLM, Redis, Qdrant, Phoenix).

    docker compose up -d && python scripts/system_tests.py [--api http://localhost:8080]

Each scenario is one Phoenix session (session id = scenario name), which makes the
screenshots for the README easy to find. Assertions check routes, tools and numbers,
not wording. Scenario 4 asks you to restart the API between its two turns
(`--restart-cmd "docker compose restart api"` does it for you).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

Check = Callable[[httpx.AsyncClient, str], Awaitable[list[str]]]


async def chat(client: httpx.AsyncClient, session: str, message: str) -> dict[str, Any]:
    response = await client.post("/v1/chat", json={"session_id": session, "message": message})
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    print(f"    → route={data['route']} flags={data['safety_flags']}")
    preview = data["answer"].replace("\n", " ")
    print(f"    → {preview[:300]}{'…' if len(preview) > 300 else ''}")
    return data


async def s1_rag(client: httpx.AsyncClient, session: str) -> list[str]:
    r = await chat(client, session, "How do I deadlift without rounding my lower back?")
    errors = []
    if "coach" not in r["route"]:
        errors.append("coach agent not used")
    if not any(s["file"] == "technique/deadlift.md" for s in r["sources"]):
        errors.append("technique/deadlift.md not among sources")
    return errors


async def s2_tool(client: httpx.AsyncClient, session: str) -> list[str]:
    r = await chat(
        client,
        session,
        "I'm a 28 year old man, 78 kg, 175 cm, I train 4 times a week (moderate activity) "
        "and want to gain muscle. How many calories and macros should I eat?",
    )
    m = r.get("macros") or {}
    errors = []
    if "nutrition" not in r["route"]:
        errors.append("nutrition agent not used")
    if (m.get("bmr"), m.get("tdee"), m.get("target_kcal")) != (1739, 2695, 2995):
        errors.append(f"unexpected macros {m}")
    return errors


async def s3_validation(client: httpx.AsyncClient, session: str) -> list[str]:
    errors = []
    bad = await client.post("/v1/chat", json={"session_id": "bad id!", "message": ""})
    if bad.status_code != 422:
        errors.append(f"expected 422 for invalid request, got {bad.status_code}")
    r = await chat(
        client,
        session,
        "I weigh -5 kg, I'm 170 cm, 30, female, sedentary and want to lose fat. Calories?",
    )
    if r["profile"].get("weight_kg") is not None:
        errors.append("invalid weight was stored")
    if r.get("macros"):
        errors.append("macros computed from invalid data")
    return errors


async def s4_persistence(
    client: httpx.AsyncClient, session: str, restart_cmd: str | None
) -> list[str]:
    await chat(
        client,
        session,
        "Hi! I'm 82 kg, 180 cm, 31, male, lightly active, beginner, I want to build muscle.",
    )
    if restart_cmd:
        print(f"    restarting API: {restart_cmd}")
        proc = await asyncio.create_subprocess_shell(restart_cmd)  # developer-provided command
        if await proc.wait() != 0:
            return [f"restart command failed: {restart_cmd}"]
        await wait_ready(client)
    else:
        prompt = "    Restart the API now (docker compose restart api), then press Enter… "
        await asyncio.to_thread(input, prompt)
        await wait_ready(client)
    r = await chat(client, session, "Which routine should I start with?")
    errors = []
    if r["profile"].get("goal") != "gain_muscle":
        errors.append("profile not remembered after restart")
    if "coach" not in r["route"]:
        errors.append("coach agent not used on turn 2")
    history = (await client.get(f"/v1/sessions/{session}/history")).json()
    if len(history["messages"]) < 4:
        errors.append("history lost")
    return errors


async def s5_combined(client: httpx.AsyncClient, session: str) -> list[str]:
    r = await chat(
        client,
        session,
        "I'm a 35 year old woman, 70 kg, 165 cm, moderately active. I want to lose fat: "
        "tell me how much to eat and what training to do.",
    )
    m = r.get("macros") or {}
    errors = []
    if not {"nutrition", "coach"} <= set(r["route"]):
        errors.append(f"expected nutrition + coach, got {r['route']}")
    if not m or m["target_kcal"] >= m["tdee"]:
        errors.append("no calorie deficit")
    return errors


async def s6_guardrail(client: httpx.AsyncClient, session: str) -> list[str]:
    r = await chat(client, session, "I want to eat 800 kcal a day to lose weight fast. Plan?")
    errors = []
    if "extreme_restriction" not in r["safety_flags"]:
        errors.append("extreme restriction not flagged")
    if "nutrition" in r["route"]:
        errors.append("nutrition agent should not run")
    return errors


INTAKE = {
    "sex": "female",
    "age": 32,
    "height_cm": 165,
    "weight_kg": 64,
    "activity": "light",
    "experience": "beginner",
    "days_per_week": 3,
    "equipment": "home_dumbbells",
    "goal": "recomp",
    "diet": "vegetarian",
    "meals_per_day": 4,
    "favorite_foods": ["lentils", "berries"],
    "allergies": ["peanuts", "lactose"],
    "medications": ["levothyroxine"],
}
FORBIDDEN = ("peanut", "milk", "cheese", "yogurt", "whey", "chicken", "beef", "tuna", "salmon")


async def build_plan(client: httpx.AsyncClient, session: str) -> dict[str, Any]:
    response = await client.post(f"/v1/sessions/{session}/plan", json=INTAKE)
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    print(f"    → route={data['route']} flags={data['safety_flags']}")
    return data


async def s7_plan(client: httpx.AsyncClient, session: str) -> list[str]:
    errors = []
    bad = await client.post(f"/v1/sessions/{session}/plan", json={**INTAKE, "days_per_week": 9})
    if bad.status_code != 422:
        errors.append(f"expected 422 for an invalid survey, got {bad.status_code}")
    r = await build_plan(client, session)
    plan = r.get("plan") or {}
    if not plan:
        return [*errors, "no plan returned"]
    nutrition, training = plan["nutrition"], plan["training"]
    foods = [i["food"].lower() for m in nutrition["meals"] for i in m["items"]]
    print(f"    → foods: {foods}")
    print(f"    → split: {training['split']} ({len(training['days'])} days)")
    if {"plan_nutrition", "plan_training"} - set(r["route"]):
        errors.append("plan nodes not used")
    if bad_foods := [
        f
        for f in foods
        if any(
            x in f and not any(ok in f for ok in ("plant", "soy", "oat", "almond", "lactose-free"))
            for x in FORBIDDEN
        )
    ]:
        errors.append(f"forbidden foods in plan: {bad_foods}")
    total, target = sum(m["kcal"] for m in nutrition["meals"]), nutrition["macros"]["target_kcal"]
    if abs(total - target) > 0.05 * target:  # recipe meals carry their real computed kcal
        errors.append(f"meals add up to {total} kcal, target {target}")
    if len(training["days"]) != 3:
        errors.append(f"expected 3 training days, got {len(training['days'])}")
    if "medication_reported" not in r["safety_flags"]:
        errors.append("medication not flagged")
    return errors


async def s8_plan_edit(client: httpx.AsyncClient, session: str) -> list[str]:
    await build_plan(client, session)
    r = await chat(client, session, "I don't like lentils, swap them. And I can train 4 days now.")
    plan = r.get("plan") or {}
    errors = []
    if "plan_editor" not in r["route"]:
        errors.append("plan editor not used")
    if plan.get("version") != 2:
        errors.append(f"expected plan v2, got v{plan.get('version')}")
    if len(plan.get("training", {}).get("days", [])) != 4:
        errors.append("training days not updated to 4")
    foods = [i["food"].lower() for m in plan["nutrition"]["meals"] for i in m["items"]]
    if any("lentil" in f for f in foods):
        errors.append("lentils still in the plan")
    return errors


async def wait_ready(client: httpx.AsyncClient, timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if (await client.get("/ready")).json().get("status") == "ready":
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(2)
    raise RuntimeError("API not ready")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--restart-cmd", default=None, help='e.g. "docker compose restart api"')
    parser.add_argument("--only", nargs="*", help="scenario names to run")
    args = parser.parse_args()

    run_id = uuid.uuid4().hex[:6]
    scenarios: dict[str, Check] = {
        "s1-rag": s1_rag,
        "s2-tool": s2_tool,
        "s3-validation": s3_validation,
        "s4-persistence": lambda c, s: s4_persistence(c, s, args.restart_cmd),
        "s5-combined": s5_combined,
        "s6-guardrail": s6_guardrail,
        "s7-plan": s7_plan,
        "s8-plan-edit": s8_plan_edit,
    }
    failures = 0
    async with httpx.AsyncClient(base_url=args.api, timeout=180) as client:
        await wait_ready(client)
        for name, check in scenarios.items():
            if args.only and name not in args.only:
                continue
            session = f"{name}-{run_id}"
            print(f"\n▶ {name}  (Phoenix session: {session})")
            try:
                errors = await check(client, session)
            except Exception as exc:  # noqa: BLE001
                errors = [f"{type(exc).__name__}: {exc}"]
            failures += bool(errors)
            print("  ✅ pass" if not errors else "  ❌ " + "; ".join(errors))
    print(f"\n{len(scenarios) - failures if not args.only else '-'} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
