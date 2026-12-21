"""Public cost estimates from private one-shot receipts. No account data."""

from pathlib import Path
import json

BANK = Path(__file__).resolve().parents[2] / ".cache/references82"


def price(usage):
    inputs = usage["total_input_tokens"]
    images = sum(
        v["tokens"]
        for v in usage["output_tokens_by_modality"]
        if v["modality"] == "image"
    )
    other = usage["total_tokens"] - inputs - images
    return (inputs * 1.50 + images * 30 + other * 7.50) / 1e6


def ledger():
    rows = []
    for path in sorted((BANK / "inputs").glob("*/*/*/submission.json")):
        name, role, attempt = path.parts[-4:-1]
        d = json.loads(path.read_text())
        result = path.with_name("outcome.json")
        outcome = json.loads(result.read_text()) if result.exists() else {}
        usage = outcome.get("usage")
        rows.append(
            dict(
                name=name,
                role=role,
                attempt=attempt,
                forecast=d["forecastUSD"],
                status=outcome.get("status", "unresolved"),
                seconds=outcome.get("seconds"),
                model=outcome.get("model", d["model"]),
                size=d["config"]["image_size"],
                usd=price(usage) if usage else None,
                sha256=outcome.get("sha256"),
            )
        )
    return dict(
        attempts=rows,
        requests=len(rows),
        unpriced=sum(r["usd"] is None for r in rows),
        seconds=round(sum(r["seconds"] or 0 for r in rows), 3),
        usd=round(sum(r["usd"] or 0 for r in rows), 6),
        rates="https://aistudio.google.com/docs/pricing#gemini-nano-banana-3",
    )


if __name__ == "__main__":
    print(json.dumps(ledger(), indent=2))
