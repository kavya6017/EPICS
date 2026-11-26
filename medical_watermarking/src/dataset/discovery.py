"""Automatic recursive discovery of already-extracted medical image datasets."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence, Set


SUPPORTED_IMAGE_EXTENSIONS: Set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tiff",
    ".tif",
    ".bmp",
}


@dataclass(frozen=True)
class DiscoveredImage:
    """Metadata record for a single discovered image file."""

    image_id: str
    class_label: str
    filename: str
    extension: str
    relative_path: str
    absolute_path: str


@dataclass
class DatasetCandidate:
    """Candidate root directory containing discovered images."""

    root_path: Path
    image_count: int
    subfolders: List[str] = field(default_factory=list)


@dataclass
class DiscoveryResult:
    """Result of automatic dataset discovery."""

    selected_root: Path | None
    candidates: List[DatasetCandidate]
    images: List[DiscoveredImage]
    requires_user_confirmation: bool
    message: str


def _is_excluded(path: Path, excluded_names: Set[str]) -> bool:
    """Return True if any path segment matches an excluded directory name."""
    return any(part in excluded_names for part in path.parts)


def _scan_images_recursive(
    root: Path,
    supported_exts: Set[str],
    excluded_names: Set[str],
) -> List[Path]:
    """Recursively find all supported image files under root, sorted deterministically."""
    discovered: List[Path] = []
    if not root.exists() or not root.is_dir():
        return discovered

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts[:-1]
        if any(part in excluded_names for part in rel_parts):
            continue
        if path.suffix.lower() in supported_exts:
            discovered.append(path)
    return discovered


def find_dataset_candidates(
    project_root: Path,
    search_roots: Sequence[str],
    excluded_dirs: Iterable[str],
    supported_extensions: Iterable[str] | None = None,
) -> List[DatasetCandidate]:
    """Locate candidate dataset directories without extracting archives or touching originals."""
    exts = {e.lower() for e in (supported_extensions or SUPPORTED_IMAGE_EXTENSIONS)}
    excluded_names = set(excluded_dirs) | {project_root.name}

    candidates_by_path: dict[Path, DatasetCandidate] = {}

    for rel_root in search_roots:
        base = (project_root / rel_root).resolve()
        if not base.exists() or not base.is_dir():
            continue

        # Check direct image files inside the search root itself (e.g. data/raw/*.png)
        direct_images = [
            p
            for p in sorted(base.iterdir())
            if p.is_file() and p.suffix.lower() in exts
        ]
        if direct_images:
            all_imgs = _scan_images_recursive(base, exts, excluded_names)
            subfolders = sorted(
                {
                    p.parent.relative_to(base).as_posix()
                    for p in all_imgs
                    if p.parent != base
                }
            )
            candidates_by_path[base] = DatasetCandidate(
                root_path=base,
                image_count=len(all_imgs),
                subfolders=subfolders,
            )
            continue

        # Otherwise inspect immediate subdirectories as candidate dataset roots
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            if child.name in excluded_names or _is_excluded(child, excluded_names):
                continue
            child_images = _scan_images_recursive(child, exts, excluded_names)
            if child_images:
                subfolders = sorted(
                    {
                        p.parent.relative_to(child).as_posix()
                        for p in child_images
                        if p.parent != child
                    }
                )
                candidates_by_path[child] = DatasetCandidate(
                    root_path=child,
                    image_count=len(child_images),
                    subfolders=subfolders,
                )

    return sorted(candidates_by_path.values(), key=lambda c: str(c.root_path))


def discover_dataset(
    project_root: Path,
    search_roots: Sequence[str],
    excluded_dirs: Iterable[str],
    supported_extensions: Iterable[str] | None = None,
    explicit_dataset_dir: Path | str | None = None,
) -> DiscoveryResult:
    """Discover dataset images, automatically selecting a unique candidate root."""
    exts = {e.lower() for e in (supported_extensions or SUPPORTED_IMAGE_EXTENSIONS)}
    excluded_names = set(excluded_dirs) | {project_root.name}

    if explicit_dataset_dir is not None:
        chosen = Path(explicit_dataset_dir).resolve()
        if not chosen.exists() or not chosen.is_dir():
            raise FileNotFoundError(f"Explicit dataset directory not found: {chosen}")
        raw_files = _scan_images_recursive(chosen, exts, excluded_names)
        candidates = [
            DatasetCandidate(
                root_path=chosen,
                image_count=len(raw_files),
                subfolders=sorted(
                    {
                        p.parent.relative_to(chosen).as_posix()
                        for p in raw_files
                        if p.parent != chosen
                    }
                ),
            )
        ]
    else:
        candidates = find_dataset_candidates(
            project_root=project_root,
            search_roots=search_roots,
            excluded_dirs=excluded_dirs,
            supported_extensions=exts,
        )

    if not candidates:
        return DiscoveryResult(
            selected_root=None,
            candidates=[],
            images=[],
            requires_user_confirmation=False,
            message="No extracted image dataset found in configured search roots.",
        )

    if len(candidates) > 1:
        paths_summary = "\n".join(
            f"  - {c.root_path} ({c.image_count} images)" for c in candidates
        )
        return DiscoveryResult(
            selected_root=None,
            candidates=candidates,
            images=[],
            requires_user_confirmation=True,
            message=(
                "Multiple candidate dataset folders were found. "
                "Please confirm which folder to use via --dataset-dir:\n"
                f"{paths_summary}"
            ),
        )

    selected = candidates[0].root_path
    image_paths = _scan_images_recursive(selected, exts, excluded_names)

    records: List[DiscoveredImage] = []
    seen_ids: dict[str, int] = {}
    for img_path in image_paths:
        rel_path = img_path.relative_to(selected).as_posix()
        rel_parent = img_path.parent.relative_to(selected).as_posix()
        class_label = "unlabeled" if rel_parent == "." else rel_parent.replace("/", "__")

        base_id = f"{class_label}__{img_path.stem}"
        count = seen_ids.get(base_id, 0)
        seen_ids[base_id] = count + 1
        image_id = base_id if count == 0 else f"{base_id}_{count}"

        records.append(
            DiscoveredImage(
                image_id=image_id,
                class_label=class_label,
                filename=img_path.name,
                extension=img_path.suffix.lower(),
                relative_path=rel_path,
                absolute_path=str(img_path.resolve()),
            )
        )

    return DiscoveryResult(
        selected_root=selected,
        candidates=candidates,
        images=records,
        requires_user_confirmation=False,
        message=f"Discovered {len(records)} images under {selected}.",
    )
