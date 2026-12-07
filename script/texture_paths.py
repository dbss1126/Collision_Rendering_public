"""Resolve relocated asset textures without guessing between materials."""

from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tga", ".bmp", ".tif", ".tiff", ".webp", ".exr"}


def resolve_texture_path(reference, directories):
    """Prefer an existing path, then a unique local filename (jpg/jpeg equivalent)."""
    reference = str(reference).replace("\\", "/")
    path = Path(reference).expanduser()
    roots = list(dict.fromkeys(Path(directory).resolve() for directory in directories))
    for root in roots:
        candidate = root / path
        if candidate.is_file():
            return candidate.resolve()
    candidates = set()
    for root in roots:
        if not root.is_dir():
            continue
        # Asset-root files and nested texture folders cover common FBX bundles.
        candidates.update(p.resolve() for p in root.iterdir()
                          if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        texture_dir = root / "textures"
        if texture_dir.is_dir():
            candidates.update(p.resolve() for p in texture_dir.rglob("*")
                              if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    matches = {p for p in candidates if p.name.casefold() == path.name.casefold()}
    if not matches and path.suffix.lower() in {".jpg", ".jpeg"}:
        matches = {p for p in candidates if p.stem.casefold() == path.stem.casefold()
                   and p.suffix.lower() in {".jpg", ".jpeg"}}
    if len(matches) > 1:
        raise ValueError(f"Ambiguous texture reference {reference!r}: " + ", ".join(map(str, sorted(matches))))
    if matches:
        return matches.pop()
    return (roots[0] / path).resolve()
