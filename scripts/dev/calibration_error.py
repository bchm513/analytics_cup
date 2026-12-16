"""Average calibration error of the pass model, from data/outputs/pass_model_report.md."""
import re
raw = open("data/outputs/pass_model_report.md", "rb").read()
try:
    text = raw.decode("utf-8")
except UnicodeDecodeError:          # written on Windows in its default encoding (cp1252)
    text = raw.decode("cp1252", errors="replace")
part = text.split("Calibration on real passes")[1].split("Choosing")[0]
rows = []
for line in part.splitlines():
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) == 4 and re.fullmatch(r"\d+", cells[1]):
        rows.append((int(cells[1]), float(cells[2]), float(cells[3])))
n = sum(r[0] for r in rows)
ece = sum(k * abs(p - c) for k, p, c in rows) / n
worst = max(rows, key=lambda r: abs(r[1] - r[2]))
print(f"{len(rows)} bins, {n:,} passes")
print(f"average gap (weighted by passes): {ece:.1%}")
print(f"largest gap: predicted {worst[1]:.0%}, completed {worst[2]:.0%} ({worst[0]:,} passes)")