import pathlib, difflib, sys
sys.path.insert(0, ".")
from src.tools.text_cleaning import clean_text
rows = []
for p in sorted(pathlib.Path("data/text_inputs").rglob("*.txt")):
    if "blind_ranking" in str(p): continue
    t = p.read_text(encoding="utf-8"); c = clean_text(t)
    a, b = t.split(), c.split()
    gone = [w for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] in ("delete", "replace") for w in a[op[1]:op[2]]]
    rows.append((len(a) - len(b), p.relative_to("data/text_inputs"), len(a), gone))
rows.sort(key=lambda r: -r[0])
for d, p, n, gone in rows:
    if d: print(f"{d:4d} of {n:4d} words  {p}  e.g. {' '.join(gone[:12])}")
print("texts changed at all:", sum(1 for p in pathlib.Path('data/text_inputs').rglob('*.txt') if 'blind' not in str(p) and clean_text(p.read_text(encoding='utf-8')) != p.read_text(encoding='utf-8')))
