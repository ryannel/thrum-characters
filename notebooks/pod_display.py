"""Small, dependency-free pod summary shared by the startup preview and live controls."""
from datetime import datetime
import html


def esc(value):
    return html.escape(str(value), quote=True)


def clock(stamp):
    return datetime.fromisoformat(stamp).astimezone().strftime("%d %b %H:%M:%S %Z")


def banner(ledger, *, offline=False, demo=False):
    mode = "Simulation · " if demo else "Offline · " if offline else ""
    rows = []
    cost = ""
    if "error" in ledger:
        rows.append(("Check rental receipts", esc(ledger["error"]), "#ffce88"))
    else:
        cost = f'Orla experiment · USD {ledger["remainingUSD"]:.2f} left of {ledger["capUSD"]:.2f}'
        for row in ledger.get("open", ()):
            status = "Check stop" if row["expired"] else row["state"].capitalize()
            name = "Orla" if row["notebook"] else esc(row["job"])
            owner = "This studio" if row["notebook"] else "Busy elsewhere · read only"
            headline = f'{status}　 {esc(row["gpu"].removeprefix("NVIDIA "))} · {name}　 <span style="font-size:12px">{owner}</span>'
            checked = ("Live" if row["live"] else "Saved") + " check " + clock(row["checked"])
            stop = "Stops " + clock(row["stopAt"]) if row.get("stopAt") else "No active timer"
            detail = (f'{esc(row["region"])}　·　USD {row["estimate"]:.3f} so far at {row["hourly"]:.3f}/h　·　'
                      f'{checked}　·　{stop}')
            if row["warning"]:
                detail += '<br><b style="color:#ffd898">' + esc(row["warning"]) + '</b>'
            rows.append((headline, detail, "#ffce88" if row["warning"] else "#81e8be"))
        if not rows:
            last = ledger.get("latest")
            detail = ("No saved rental history" if not last else
                      f'Last pod · {esc(last["gpu"].removeprefix("NVIDIA "))} · {esc(last["job"])} · '
                      f'deleted {clock(last["checked"])} · USD {last["estimate"]:.3f} estimated')
            rows.append(("No active Thrum pod", detail, "#9cd6fa"))
    return "".join(
        '<div style="background:#102e36;color:#f7fbfa;padding:12px 16px;border-radius:9px;'
        'line-height:1.55;white-space:normal;overflow-wrap:anywhere;font-family:inherit">'
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:4px;flex-wrap:wrap">'
        f'<strong style="font-size:16px"><span style="color:{color}">●</span>　{mode}{title}</strong>'
        f'<span style="font-size:13px;font-weight:600;color:#d4ede9">{cost}</span></div>'
        f'<div style="font-size:12px;color:#c5dddf">{message}</div></div>' for title, message, color in rows)
