"""Import image/annotation pairs and load reproducible, locally stored inputs."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from PIL import Image

from .contracts import DatasetEntry, Manifest, Receipt, digest

FORMATS = ("PNG", "JPEG", "WEBP")
MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "MPO": "image/jpeg", "WEBP": "image/webp"}
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Sample:
    entry: DatasetEntry
    data: bytes
    ground_truth: Receipt | None
    reference_sha256: str | None


def read_label(path: Path) -> Receipt:
    """Validate an existing annotation without assigning it reviewed status."""
    return Receipt.model_validate_json(path.read_text(encoding="utf-8-sig"))


def contained(root: Path, relative: Path) -> Path:
    """Keep file references relative to the private dataset directory."""
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Dataset path must be relative to the manifest: {relative}.")
    return path


def image_metadata(data: bytes) -> dict:
    """Read and validate the metadata of the exact image bytes to submit."""
    if len(data) > 10_000_000:
        raise ValueError("An image exceeds the backend's 10 MB limit.")
    with Image.open(BytesIO(data), formats=FORMATS) as image:
        image.verify()
        if image.width * image.height > 25_000_000:
            raise ValueError("An image exceeds the backend's 25 megapixel limit.")
        return {"width": image.width, "height": image.height, "size_bytes": len(data),
                "sha256": sha256(data).hexdigest(), "mime": MIME[image.format]}


def load_dataset(path: Path, split: str, selected: set[str], limit: int | None = None) -> tuple[str, list[Sample]]:
    """Validate manifest and on-disk hashes, using only reviewed labels for accuracy."""
    manifest = Manifest.model_validate_json(path.read_bytes())
    known = {entry.id for entry in manifest.entries}
    if selected - known:
        raise ValueError(f"Unknown ticket IDs: {', '.join(sorted(selected - known))}.")
    entries = [entry for entry in manifest.entries if (split == "all" or entry.split == split)
               and (not selected or entry.id in selected)]
    samples = []
    for entry in entries[:limit]:
        data = contained(path.parent, entry.image).read_bytes()
        info = image_metadata(data)
        if any(getattr(entry, key) != value for key, value in info.items()):
            raise ValueError(f"Image {entry.id} does not match the manifest; import it as a new version.")
        reference = read_label(contained(path.parent, entry.ground_truth)) if entry.ground_truth else None
        if reference is not None and entry.product_count not in (None, len(reference.items)):
            raise ValueError(f"Product count does not match labels for {entry.id}.")
        reference_hash = digest(reference.model_dump(mode="json")) if reference is not None else None
        samples.append(Sample(entry, data, reference if entry.reviewed else None, reference_hash))
    if not samples:
        raise ValueError("No tickets match the dataset selection.")
    all_label_hashes = {
        entry.id: sha256(contained(path.parent, entry.ground_truth).read_bytes()).hexdigest()
        for entry in manifest.entries if entry.ground_truth is not None
    }
    return digest([manifest.model_dump(mode="json"), all_label_hashes]), samples


def import_pairs(source: Path, path: Path, split: str, reviewed: bool, country: str | None,
                 currency: str | None, provenance: str | None, *, variant: str = "original",
                 original: str | None = None) -> list[DatasetEntry]:
    """Copy local files into the central dataset; leave supplied labels unreviewed by default."""
    if not source.is_dir():
        raise ValueError("Dataset source must be a directory.")
    manifest = Manifest.model_validate_json(path.read_bytes()) if path.exists() else Manifest(entries=[])
    originals = {entry.id: entry for entry in manifest.entries if entry.variant == "original"}
    parent = originals.get(original) if original else None
    if (variant == "original" and original) or (variant != "original" and parent is None):
        raise ValueError("A normalized or robustness import requires the existing original ticket ID.")
    if parent is not None and parent.split != split:
        raise ValueError("An image variant must use its original ticket's split.")
    hashes = {entry.sha256 for entry in manifest.entries}
    pending = []
    for image_path in sorted(source.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in SUFFIXES:
            continue
        data = image_path.read_bytes()
        info = image_metadata(data)
        if info["sha256"] in hashes:
            continue
        hashes.add(info["sha256"])
        slug = re.sub(r"[^a-z0-9-]+", "-", image_path.stem.lower()).strip("-") or "ticket"
        ticket_id = f"{slug}-{info['sha256'][:10]}"
        incoming_label = image_path.with_suffix(".json")
        reference = read_label(incoming_label) if incoming_label.is_file() else None
        label = Path("ground_truth") / f"{ticket_id}.json" if reference is not None else None
        entry = DatasetEntry(id=ticket_id, group_id=parent.group_id if parent else ticket_id, split=split,
                             variant=variant, reviewed=reviewed and label is not None,
                             image=Path("images") / f"{ticket_id}{image_path.suffix.lower()}", ground_truth=label,
                             supermarket=reference.purchase_location if reference is not None else None,
                             product_count=len(reference.items) if reference is not None else None,
                             country=country, currency=currency, source=provenance, **info)
        pending.append((entry, data, incoming_label.read_bytes() if label else None))
    next_manifest = Manifest(entries=[*manifest.entries, *(record[0] for record in pending)])
    if pending:
        for entry, content, label in pending:
            image = path.parent / entry.image
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(content)
            if entry.ground_truth is not None:
                annotation = path.parent / entry.ground_truth
                annotation.parent.mkdir(parents=True, exist_ok=True)
                annotation.write_bytes(label)
        write_manifest(path, next_manifest)
    return [record[0] for record in pending]


def write_manifest(path: Path, manifest: Manifest) -> None:
    """Publish the validated manifest after all referenced files are available."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def review_labels(path: Path, tickets: set[str]) -> int:
    """Record the operator's attestation after validating every selected annotation."""
    manifest = Manifest.model_validate_json(path.read_bytes())
    by_id = {entry.id: entry for entry in manifest.entries}
    if unknown := tickets - by_id.keys():
        raise ValueError(f"Unknown ticket IDs: {', '.join(sorted(unknown))}.")
    for ticket in tickets:
        entry = by_id[ticket]
        if entry.ground_truth is None:
            raise ValueError(f"Ticket {ticket} has no annotation file.")
        reference = read_label(contained(path.parent, entry.ground_truth))
        entry.product_count = len(reference.items)
        entry.supermarket = reference.purchase_location
        entry.reviewed = True
    write_manifest(path, Manifest(entries=manifest.entries))
    return len(tickets)
