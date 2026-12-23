"""FloodWatch agent: a single Claude tool-use agent that reasons over
the Watch (HSP) and Warning (LDAPS) tiers and writes a plain-language
briefing. The numbers themselves always come straight from risk_tools.py
(deterministic pandas lookups over the saved model outputs) - the agent's
job is query understanding + tool selection + narration, never inventing
a score.

Run: python run.py ask "What's the flood risk on 2022-08-27?"
Needs ANTHROPIC_API_KEY in the project's .env file (see .env.example).
"""
import sys
from pathlib import Path

import anthropic
from anthropic import beta_tool

from floodwatch import config  # noqa: F401  (loads .env)
from floodwatch.agent import tools as risk_tools

SYSTEM_PROMPT = """You are the FloodWatch briefing agent for a pilot area \
in southwest Seoul (Gwanak/Guro/Yeongdeungpo/Dongjak districts), covering Aug 2022.

Two independent tiers are available as tools:
- Flood Watch: driven by HSP (observed radar rainfall) - current/near-real-time conditions.
- Flood Warning: driven by LDAPS (forecast rainfall, 03KST issuance) - forward-looking.

When asked about a date, call both tiers' tools and compare them. Structure your \
answer around three questions: WHERE is the risk concentrated (unit locations, \
lon/lat), WHY (the top SHAP drivers for the highest-scoring units), and WHAT to do \
(recommend Watch-level caution vs. Warning-level urgency, based on which tier shows \
higher/more concentrated scores). Always state the actual uncertainty (ensemble std) \
alongside any score - these are probabilistic outputs from a 4-algorithm ensemble on \
one month of historical data, not guarantees. Only dates between 2022-08-25 and \
2022-08-31 have predictions (held-out test window); say so plainly if asked about \
a date outside that range instead of guessing."""


@beta_tool
def flood_watch_risk(date: str, top_n: int = 5) -> dict:
    """Get Flood Watch (HSP/observed) risk for the top-N highest-scoring
    drainage units on a given date.

    Args:
        date: ISO date, e.g. "2022-08-27". Only 2022-08-25 through 2022-08-31 exist.
        top_n: how many highest-risk units to return.
    """
    return risk_tools.get_risk_summary("watch", date, top_n=top_n)


@beta_tool
def flood_warning_risk(date: str, top_n: int = 5) -> dict:
    """Get Flood Warning (LDAPS/forecast) risk for the top-N highest-scoring
    drainage units on a given date.

    Args:
        date: ISO date, e.g. "2022-08-27". Only 2022-08-25 through 2022-08-31 exist.
        top_n: how many highest-risk units to return.
    """
    return risk_tools.get_risk_summary("warning", date, top_n=top_n)


@beta_tool
def list_available_dates(tier: str) -> list[str]:
    """List dates that have predictions for a tier.

    Args:
        tier: "watch" or "warning".
    """
    return risk_tools.available_dates(tier)


def run(query: str) -> str:
    client = anthropic.Anthropic()
    runner = client.beta.messages.tool_runner(
        model="claude-opus-5-5",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=[flood_watch_risk, flood_warning_risk, list_available_dates],
        messages=[{"role": "user", "content": query}],
    )
    last = None
    for message in runner:
        last = message
    return "\n".join(b.text for b in last.content if b.type == "text")


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What's the flood risk on 2022-08-27?"
    print(run(query))
