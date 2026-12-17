"""Stage reports stay local. Each table has an adjacent machine-readable record."""
from datetime import datetime
from pathlib import Path

from rolls.common import write


def table(header, rows):
    header = list(header)
    def line(xs):
        return "| " + " | ".join(str(v).replace("|", "｜") if v is not None else "NA" for v in xs) + " |"
    return "\n".join([line(header), line(["---"]*len(header))] + [line(row) for row in rows])


def fmt(n, digits=4):
    return "NA" if n is None else f"{n:.{digits}f}"


def report(root, gate, title, status, body, evidence):
    root = Path(root) / "reports"
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    write(root / (gate + ".json"), dict(time=date, status=status, results=evidence))
    write(root / (gate + ".md"), f"# {gate}　{title}\n\n**{status}**　{date}\n\n" + body.strip()
          + f"\n\n[原始记录]({gate}.json)\n")
    print(gate, status, root / (gate + ".md"), flush=True)
