"""Deterministic HTML dashboard card for one date: WHERE the risk is,
WHY (top SHAP drivers), WHAT the tier/score says. No LLM involved -
this is plain templated rendering straight off risk_tools output, so the
numbers on the page always match the saved predictions exactly.

Run: python run.py dashboard 2022-08-27
"""
import sys
from pathlib import Path

from floodwatch import config
from floodwatch.agent.tools import get_combined_briefing

OUT_DIR = config.DASHBOARD_DIR

CARD_TEMPLATE = """
<div class="tier-card tier-{tier}">
  <h3>{title} &mdash; {date}</h3>
  <p class="meta">test-set base rate: {base_rate:.3%}</p>
  <table>
    <tr><th>unit_id</th><th>lon</th><th>lat</th><th>score</th><th>uncertainty (std)</th><th>top drivers</th></tr>
    {rows}
  </table>
</div>
"""

ROW_TEMPLATE = """
    <tr class="{flagclass}">
      <td>{unit_id}</td><td>{lon}</td><td>{lat}</td>
      <td>{score:.3f}</td><td>&plusmn;{uncertainty_std:.3f}</td>
      <td>{drivers}</td>
    </tr>
"""

PAGE_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>FloodWatch Agent &mdash; {date}</title>
<style>
body {{ font-family: sans-serif; margin: 2rem; background: #0f1115; color: #e8e8e8; }}
h1 {{ font-size: 1.3rem; }}
.tier-card {{ border: 1px solid #333; border-radius: 8px; padding: 1rem; margin-bottom: 1.5rem; }}
.tier-watch {{ border-left: 4px solid #3f8f6e; }}
.tier-warning {{ border-left: 4px solid #c45a4a; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem; }}
th, td {{ border-bottom: 1px solid #333; padding: 0.3rem 0.5rem; text-align: left; }}
tr.hit td {{ color: #f2c744; }}
.meta {{ color: #999; font-size: 0.8rem; }}
</style></head>
<body>
<h1>FloodWatch Agent &mdash; {date}</h1>
<p class="meta">Watch = HSP (observed radar, current conditions). Warning = LDAPS (forecast, 03KST issuance).</p>
{watch_card}
{warning_card}
</body></html>
"""


def _render_card(tier: str, title: str, summary: dict) -> str:
    if summary.get("error"):
        return f'<div class="tier-card tier-{tier}"><h3>{title}</h3><p>{summary["error"]}</p></div>'
    rows = []
    for u in summary["units"]:
        drivers = ", ".join(f'{d["feature"]} ({d["shap_value"]:+.3f})' for d in u["top_drivers"])
        rows.append(ROW_TEMPLATE.format(
            flagclass="hit" if u["actually_flooded"] else "",
            unit_id=u["unit_id"], lon=u["lon"], lat=u["lat"],
            score=u["score"], uncertainty_std=u["uncertainty_std"], drivers=drivers,
        ))
    return CARD_TEMPLATE.format(
        tier=tier, title=title, date=summary["date"],
        base_rate=summary["base_rate"], rows="".join(rows),
    )


def build_dashboard(date: str, top_n: int = 10) -> Path:
    briefing = get_combined_briefing(date, top_n=top_n)
    watch_card = _render_card("watch", "Flood Watch (HSP / observed)", briefing["watch"])
    warning_card = _render_card("warning", "Flood Warning (LDAPS / forecast)", briefing["warning"])
    html = PAGE_TEMPLATE.format(date=date, watch_card=watch_card, warning_card=warning_card)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{date}.html"
    out_path.write_text(html)
    return out_path


if __name__ == "__main__":
    date = sys.argv[1]
    path = build_dashboard(date)
    print(f"wrote {path}")
