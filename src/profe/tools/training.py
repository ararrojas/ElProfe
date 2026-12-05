"""Deterministic training tools for the coach agent."""

from __future__ import annotations

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

# Typical %1RM for a given number of reps (rounded NSCA-style table).
REPS_TO_PERCENT: dict[int, float] = {1: 1.0, 3: 0.93, 5: 0.87, 8: 0.80, 10: 0.75, 12: 0.70}


class OneRepMaxInput(BaseModel):
    weight_kg: float = Field(gt=0, le=500, description="Weight lifted in kg.")
    reps: int = Field(ge=1, le=12, description="Clean reps completed (1-12 for a valid estimate).")


class LoadSuggestion(BaseModel):
    reps: int
    weight_kg: float


class OneRepMaxResult(BaseModel):
    one_rep_max_kg: float
    formula: str = "epley"
    loads: list[LoadSuggestion]


def round_to_plate(kg: float, step: float = 2.5) -> float:
    return round(kg / step) * step


def compute_one_rep_max(data: OneRepMaxInput) -> OneRepMaxResult:
    one_rm = data.weight_kg if data.reps == 1 else data.weight_kg * (1 + data.reps / 30)
    loads = [
        LoadSuggestion(reps=reps, weight_kg=round_to_plate(one_rm * pct))
        for reps, pct in REPS_TO_PERCENT.items()
    ]
    return OneRepMaxResult(one_rep_max_kg=round(one_rm, 1), loads=loads)


async def _estimate_one_rep_max(**kwargs: object) -> dict[str, object]:
    return compute_one_rep_max(OneRepMaxInput.model_validate(kwargs)).model_dump()


def training_tools() -> list[BaseTool]:
    return [
        StructuredTool.from_function(
            coroutine=_estimate_one_rep_max,
            name="estimate_one_rep_max",
            description=(
                "Estimate a one-rep max (Epley) from a set and suggest working weights for "
                "1-12 reps. Use it whenever the user gives a weight × reps."
            ),
            args_schema=OneRepMaxInput,
        )
    ]
