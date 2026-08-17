"""A minimal, dependency-free PDF writer.

Why hand-write a PDF writer instead of adding `reportlab`: the generated packets are used
as *ground truth* for benchmarking, so what ends up on the page has to be exactly what the
test intends -- font size, position, and nothing else. A layout engine would silently
reflow content and make the ground truth approximate. It also keeps the runtime
dependency list honest: this is test scaffolding, not part of the shipped pipeline.

Supports what the fixtures actually need: multiple pages, three base-14 fonts, arbitrary
font sizes, absolute text placement, and horizontal rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PAGE_W, PAGE_H = 612.0, 792.0     # US Letter in points
FONTS = {"regular": "Helvetica", "bold": "Helvetica-Bold", "mono": "Courier"}


def _esc(s: str) -> str:
    out = []
    for ch in s:
        if ch in "()\\":
            out.append("\\" + ch)
        elif ord(ch) < 32:
            out.append(" ")
        elif ord(ch) < 127:
            out.append(ch)
        else:                          # keep the writer to WinAnsi-safe ASCII
            out.append({"€": "EUR", "–": "-", "—": "-", "’": "'", "“": '"', "”": '"'}
                       .get(ch, "?"))
    return "".join(out)


@dataclass
class Page:
    """One page as a list of draw commands, built top-down in reading order."""

    ops: list[str] = field(default_factory=list)
    cursor: float = PAGE_H - 72.0     # 1 inch top margin

    def text(self, s: str, size: float = 11.0, font: str = "regular",
             x: float = 72.0, y: float | None = None, leading: float | None = None):
        """Place one line of text. Advances the cursor unless `y` is given explicitly."""
        if y is None:
            y = self.cursor
            self.cursor -= (leading if leading is not None else size * 1.45)
        self.ops.append(
            f"BT /{font} {size:.1f} Tf 1 0 0 1 {x:.1f} {y:.1f} Tm ({_esc(s)}) Tj ET"
        )
        return self

    def gap(self, pts: float = 12.0):
        self.cursor -= pts
        return self

    def rule(self, y: float | None = None, x0: float = 72.0, x1: float = 540.0,
             w: float = 0.7):
        if y is None:
            y = self.cursor + 6
            self.cursor -= 10
        self.ops.append(f"{w:.2f} w {x0:.1f} {y:.1f} m {x1:.1f} {y:.1f} l S")
        return self

    def columns(self, cells: list[str], xs: list[float], size: float = 10.0,
                font: str = "regular"):
        """One table row: cells at fixed x positions sharing a baseline.

        Column alignment is the *only* thing that makes a table recoverable from a PDF --
        there is no table object in the format -- so fixtures place cells at exact,
        repeated x offsets, which is what real generated documents do too.
        """
        y = self.cursor
        for cell, x in zip(cells, xs):
            if cell:
                self.text(cell, size=size, font=font, x=x, y=y)
        self.cursor -= size * 1.5
        return self

    def content(self) -> bytes:
        return "\n".join(self.ops).encode("latin-1", "replace")


class PdfBuilder:
    def __init__(self):
        self.pages: list[Page] = []

    def new_page(self) -> Page:
        p = Page()
        self.pages.append(p)
        return p

    def save(self, path: str | Path) -> Path:
        objects: list[bytes] = []

        def add(body: bytes) -> int:
            objects.append(body)
            return len(objects)          # object numbers are 1-indexed

        font_ids = {}
        for key, base in FONTS.items():
            font_ids[key] = add(
                f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} "
                f"/Encoding /WinAnsiEncoding >>".encode()
            )
        font_res = " ".join(f"/{k} {v} 0 R" for k, v in font_ids.items())

        pages_id = add(b"__PAGES__")     # patched once the kids are known
        page_ids, content_ids = [], []
        for pg in self.pages:
            stream = pg.content()
            cid = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream
                      + b"\nendstream")
            pid = add(
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 {PAGE_W:.0f} {PAGE_H:.0f}] "
                f"/Resources << /Font << {font_res} >> >> "
                f"/Contents {cid} 0 R >>".encode()
            )
            content_ids.append(cid)
            page_ids.append(pid)

        kids = " ".join(f"{i} 0 R" for i in page_ids)
        objects[pages_id - 1] = (
            f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
        )
        catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

        out = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
        offsets = []
        for i, body in enumerate(objects, start=1):
            offsets.append(sum(len(c) for c in out))
            out.append(b"%d 0 obj\n" % i + body + b"\nendobj\n")

        xref_pos = sum(len(c) for c in out)
        n_obj = len(objects) + 1
        xref = [f"xref\n0 {n_obj}\n".encode(), b"0000000000 65535 f \n"]
        xref += [b"%010d 00000 n \n" % o for o in offsets]
        out += xref
        out.append(
            f"trailer\n<< /Size {n_obj} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n".encode()
        )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(out))
        return path
