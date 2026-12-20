"""Summarise the local attempt ledger without publishing prompts or captures."""

from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1] / ".cache/sculpt81"


def ledger():
    rows = []
    for group in ("lost", "inputs"):
        for file in sorted((BANK / group).glob("*/*-outcome.json")):
            data = json.loads(file.read_text())
            usage = data["usage"]
            inputs = usage["total_input_tokens"]
            images = sum(
                i["tokens"]
                for i in usage["output_tokens_by_modality"]
                if i["modality"] == "image"
            )
            other = usage["total_tokens"] - inputs - images
            cost = (inputs * 1.50 + images * 30 + other * 7.50) / 1e6
            rows.append(
                dict(
                    subject=file.parent.name,
                    role=file.name.split("-")[0],
                    status=data["status"],
                    seconds=data["seconds"],
                    sha256=data.get("sha256"),
                    model=data["revision"],
                    inputs=inputs,
                    images=images,
                    other=other,
                    estimatedUSD=cost,
                )
            )
    return dict(
        attempts=rows,
        requests=len(rows),
        saved=sum(r["status"] == "received" for r in rows),
        estimatedUSD=round(sum(r["estimatedUSD"] for r in rows), 6),
        pricing="https://aistudio.google.com/docs/pricing#gemini-nano-banana-3",
    )


if __name__ == "__main__":
    print(json.dumps(ledger(), indent=2))
