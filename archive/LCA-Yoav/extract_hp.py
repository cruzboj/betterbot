"""Extract one ~700-word excerpt from the middle of each Harry Potter book in
harrypotter.pdf -> texts/creative_hp<N>.txt (local copy only, not redistributed).

The PDF text layer uses tabs for spaces, U+FFFD for curly quotes/apostrophes and
hyphenates across lines; clean() undoes that.
"""
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).parent
N_WORDS = 700
BOOK_STARTS = [11, 281, 572, 948, 1569, 2414, 2975]  # 0-based pages of "CHAPTER ONE"


def clean(t):
    t = t.replace("\t", " ")
    t = re.sub(r"(?<=[A-Za-z])�(?=[A-Za-z])", "'", t)  # I�m -> I'm
    t = t.replace("�", '"')
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)  # de-hyphenate line breaks
    t = re.sub(r"\n\s*\d+\s*\n", "\n", t)  # bare page numbers
    return re.sub(r"\s+", " ", t).strip()


def excerpt(reader, start, end, share=0.5):
    """~N_WORDS words starting at a sentence, `share` of the way through the book (0.5 = the middle)."""
    mid = start + int(share * (end - start))
    text = clean(" ".join(reader.pages[p].extract_text() or "" for p in range(mid, mid + 6)))
    first = re.search(r"(?<=[.!?\"]) (?=[A-Z\"])", text)  # begin at a sentence start
    words = text[first.end() if first else 0:].split()
    cut = " ".join(words[:N_WORDS])
    return cut[:max(cut.rfind(". "), cut.rfind('." ')) + 1] or cut


PART_SHARES = [0.1, 0.3, 0.5, 0.7, 0.9]   # --parts: where in each book the excerpts start


def write_parts(reader, out_dir):
    """--parts: one excerpt per share of PART_SHARES per book -> out_dir/creative_hp<book>_p<percent>.txt"""
    out_dir.mkdir(parents=True, exist_ok=True)
    bounds = BOOK_STARTS + [len(reader.pages)]
    for book, (s, e) in enumerate(zip(bounds, bounds[1:]), 1):
        for share in PART_SHARES:
            out = out_dir / f"creative_hp{book}_p{round(share * 100):02d}.txt"
            out.write_text(excerpt(reader, s, e, share), encoding="utf-8")
            print(out.name, len(out.read_text(encoding="utf-8").split()), "words")


if __name__ == "__main__":
    import sys
    reader = PdfReader(ROOT / "harrypotter.pdf")
    if "--parts" in sys.argv:
        write_parts(reader, ROOT.parents[1] / "data" / "text_inputs" / "hp_parts")
        sys.exit()
    bounds = BOOK_STARTS + [len(reader.pages)]
    for book, (s, e) in enumerate(zip(bounds, bounds[1:]), 1):
        out = ROOT / "texts" / f"creative_hp{book}.txt"
        out.write_text(excerpt(reader, s, e), encoding="utf-8")
        print(out.name, len(out.read_text(encoding="utf-8").split()), "words")
