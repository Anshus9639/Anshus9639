#!/usr/bin/env python3
"""Draw the monochrome contribution panel shown in the profile README.

Reads the last year of the contribution calendar from GitHub's GraphQL API and
writes assets/activity.svg (desktop) and assets/activity-compact.svg (phones).
Standard library only. GitHub Actions runs it daily.

    GITHUB_TOKEN=... python3 scripts/activity.py
    python3 scripts/activity.py --placeholder     # empty "not synced yet" panel
"""
import argparse
import datetime as dt
import json
import os
import urllib.request
from pathlib import Path

LOGIN = os.environ.get("GITHUB_LOGIN", "Anshus9639")
ASSETS = Path(__file__).resolve().parent.parent / "assets"

QUERY = """
query($login: String!) {
  user(login: $login) {
    contributionsCollection {
      contributionCalendar {
        totalContributions
        weeks { contributionDays { date contributionCount } }
      }
    }
  }
}
"""

BG, EDGE, RULE = "#070708", "#28282c", "#1e1e22"
WHITE, SILVER, MUTED = "#f4f4f5", "#b4b4bb", "#7c7c85"
LEVELS = ["#151518", "#34343a", "#62626a", "#a2a2aa", "#f4f4f5"]
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def fetch_weeks():
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise SystemExit("GITHUB_TOKEN is not set.")
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": {"login": LOGIN}}).encode(),
        headers={"Authorization": f"bearer {token}", "User-Agent": "profile-activity"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    # Fail loudly so a bad response never overwrites a good panel.
    if payload.get("errors") or not (payload.get("data") or {}).get("user"):
        raise SystemExit(f"GitHub API error: {payload.get('errors') or payload}")
    calendar = payload["data"]["user"]["contributionsCollection"]["contributionCalendar"]
    weeks = [
        [(dt.date.fromisoformat(d["date"]), d["contributionCount"])
         for d in week["contributionDays"]]
        for week in calendar["weeks"]
    ]
    return weeks, calendar["totalContributions"]


def blank_weeks(today):
    start = today - dt.timedelta(days=364)
    start -= dt.timedelta(days=(start.weekday() + 1) % 7)  # back to Sunday
    days = [(start + dt.timedelta(days=i), 0) for i in range((today - start).days + 1)]
    return [days[i:i + 7] for i in range(0, len(days), 7)]


def streaks(days):
    """Return (current, longest). A quiet today does not break the current streak."""
    longest = run = 0
    for _, count in days:
        run = run + 1 if count else 0
        longest = max(longest, run)
    tail = days[:-1] if days and days[-1][1] == 0 else days
    current = 0
    for _, count in reversed(tail):
        if not count:
            break
        current += 1
    return current, longest


def level_for(count, ranked):
    if not count:
        return 0
    cuts = [ranked[int((len(ranked) - 1) * q)] for q in (0.25, 0.50, 0.75)]
    return 1 + sum(count > cut for cut in cuts)


def text(x, y, content, size=11, fill=MUTED, family=MONO, extra=""):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'fill="{fill}" {extra}>{content}</text>')


def panel(weeks, total, synced, compact):
    days = [day for week in weeks for day in week]
    current, longest = streaks(days)
    active = sum(1 for _, count in days if count)
    ranked = sorted(count for _, count in days if count)

    if compact:
        width, pad, shown, cell, gap = 420, 22, weeks[-26:], 12, 3
        columns, metric_gap_y, grid_y, number = 2, 68, 208, 30
    else:
        width, pad, shown, cell, gap = 840, 32, weeks[-53:], 11, 3
        columns, metric_gap_y, grid_y, number = 4, 0, 144, 34

    pitch = cell + gap
    grid_width = len(shown) * pitch - gap
    grid_x = (width - grid_width) / 2
    chart_top = grid_y + 7 * pitch + 34
    chart_height = 52
    height = chart_top + chart_height + 44

    def show(value):
        return "—" if synced is None else f"{value:,}"

    metrics = [
        (show(total), "CONTRIBUTIONS / YEAR"),
        (show(active), "ACTIVE DAYS"),
        (show(current), "CURRENT STREAK"),
        (show(longest), "LONGEST / YEAR"),
    ]
    label = ("Contribution panel awaiting its first sync" if synced is None else
             f"{total} contributions in the last year, {active} active days, "
             f"current streak {current} days, longest streak {longest} days")

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{label}">',
        f'<rect x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="12" '
        f'fill="{BG}" stroke="{EDGE}"/>',
    ]

    column_width = (width - 2 * pad) / columns
    for i, (value, caption) in enumerate(metrics):
        x = grid_x + (i % columns) * column_width
        y = 56 + (i // columns) * metric_gap_y
        out.append(text(round(x, 1), y, value, number, WHITE, SANS,
                        'font-weight="300" letter-spacing="-0.5"'))
        out.append(text(round(x, 1), y + 20, caption, 10, MUTED, MONO, 'letter-spacing="1.2"'))

    out.append(f'<path d="M{pad} {grid_y - 40}H{width - pad}" stroke="{RULE}"/>')

    last_label_column = -4
    previous_month = shown[0][0][0].month
    for column, week in enumerate(shown):
        x = round(grid_x + column * pitch, 1)
        month = week[-1][0].month
        if month != previous_month and column - last_label_column >= 3 and column < len(shown) - 2:
            out.append(text(x, grid_y - 12, MONTHS[month - 1], 10))
            last_label_column = column
        previous_month = month
        for date, count in week:
            row = (date.weekday() + 1) % 7
            out.append(
                f'<rect x="{x}" y="{grid_y + row * pitch}" width="{cell}" height="{cell}" '
                f'rx="2.5" fill="{LEVELS[level_for(count, ranked)]}"/>')

    # Weekly activity line, aligned with the calendar columns above it.
    sums = [sum(count for _, count in week) for week in shown]
    peak = max(max(sums), 1)
    base = chart_top + chart_height
    points = [(grid_x + i * pitch + cell / 2, base - value / peak * (chart_height - 8))
              for i, value in enumerate(sums)]
    line = " L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    out.append(text(round(grid_x, 1), chart_top - 8, "WEEKLY ACTIVITY", 10, MUTED, MONO,
                    'letter-spacing="1.2"'))
    out.append(
        '<defs><linearGradient id="fade" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#fff" stop-opacity=".16"/>'
        '<stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient></defs>')
    out.append(f'<path d="M{points[0][0]:.1f} {base} L{line} L{points[-1][0]:.1f} {base}Z" '
               'fill="url(#fade)"/>')
    out.append(f'<path d="M{line}" fill="none" stroke="{SILVER}" stroke-width="1.4" '
               'stroke-linejoin="round" stroke-linecap="round"/>')
    out.append(f'<path d="M{grid_x:.1f} {base + .5}H{grid_x + grid_width:.1f}" stroke="{RULE}"/>')
    if synced is not None:
        out.append(f'<circle cx="{points[-1][0]:.1f}" cy="{points[-1][1]:.1f}" r="2.8" fill="{WHITE}"/>')

    span = "LAST 26 WEEKS SHOWN" if compact else "LAST 12 MONTHS"
    status = "AWAITING FIRST SYNC" if synced is None else f"SYNCED {synced.isoformat()}"
    out.append(text(round(grid_x, 1), base + 24, span, 10, MUTED, MONO, 'letter-spacing="1.2"'))
    out.append(text(round(grid_x + grid_width, 1), base + 24, status, 10, MUTED, MONO,
                    'letter-spacing="1.2" text-anchor="end"'))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placeholder", action="store_true")
    args = parser.parse_args()
    today = dt.datetime.now(dt.timezone.utc).date()
    if args.placeholder:
        weeks, total, synced = blank_weeks(today), 0, None
    else:
        weeks, total = fetch_weeks()
        synced = today
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, compact in (("activity.svg", False), ("activity-compact.svg", True)):
        (ASSETS / name).write_text(panel(weeks, total, synced, compact), encoding="utf-8")
        print("wrote", ASSETS / name)


if __name__ == "__main__":
    main()
