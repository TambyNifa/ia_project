"""Importation et harmonisation reproductibles du dataset X-FACT."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from app.core.labels import Label
from app.ml.data.validation import validate_dataframe

X_FACT_REPOSITORY = "https://github.com/utahnlp/x-fact"
X_FACT_DATASET = "https://huggingface.co/datasets/utahnlp/x-fact"
X_FACT_BASE_URL = "https://huggingface.co/datasets/utahnlp/x-fact/resolve/main"
TRAINING_SPLITS = ("train", "dev", "test")
ZERO_SHOT_SPLIT = "fr_zeroshot"
SPLIT_PRIORITY = ("test", "dev", "train")
DEDUPLICATION_COLUMNS = ("text", "original_language", "label")

LABEL_MAPPING = {
    "true": Label.PROBABLEMENT_FIABLE.name,
    "false": Label.SUSPECT.name,
}
REQUIRED_SOURCE_COLUMNS = {"language", "site", "claim", "label"}


@dataclass(frozen=True)
class SplitSource:
    """Source distante d'un split X-FACT."""

    name: str
    url: str
    output_name: str


def split_sources() -> tuple[SplitSource, ...]:
    """Retourne les quatre sources autorisées pour X-FACT V1."""
    return (
        SplitSource(
            "train",
            f"{X_FACT_BASE_URL}/all_languages/train-00000-of-00001.csv",
            "train.csv",
        ),
        SplitSource(
            "dev",
            f"{X_FACT_BASE_URL}/all_languages/dev-00000-of-00001.csv",
            "dev.csv",
        ),
        SplitSource(
            "test",
            f"{X_FACT_BASE_URL}/all_languages/test-00000-of-00001.csv",
            "test.csv",
        ),
        SplitSource(
            ZERO_SHOT_SPLIT,
            f"{X_FACT_BASE_URL}/fr/zeroshot-00000-of-00001.csv",
            "fr_zeroshot.csv",
        ),
    )


def map_label(label: object) -> str | None:
    """Mappe uniquement les deux labels explicitement approuvés."""
    return LABEL_MAPPING.get(str(label).strip().lower())


def source_label_report(dataframe: pd.DataFrame) -> list[dict[str, object]]:
    """Décrit chaque label original et l'action appliquée."""
    counts = dataframe["label"].value_counts(dropna=False)
    return [
        {
            "original_label": str(original),
            "count": int(count),
            "action": "mapped" if map_label(original) else "excluded",
            "final_label": map_label(original),
            "reason": (
                "Mapping explicitement validé pour X-FACT V1."
                if map_label(original)
                else "Label non approuvé pour éviter un mapping automatique ambigu."
            ),
        }
        for original, count in counts.items()
    ]


def harmonize_split(dataframe: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Convertit un split source en schéma interne sans inventer de titre."""
    missing = REQUIRED_SOURCE_COLUMNS - set(dataframe.columns)
    if missing:
        raise ValueError(f"Colonnes X-FACT absentes : {sorted(missing)}")

    return pd.DataFrame(
        {
            "id": [f"x-fact-{split_name}-{index}" for index in range(len(dataframe))],
            "title": None,
            "text": dataframe["claim"],
            "language": dataframe["language"].where(
                dataframe["language"].isin({"fr", "mg", "mixed", "unknown"}),
                "unknown",
            ),
            "original_language": dataframe["language"],
            "source": dataframe["site"],
            "publication_date": dataframe.get("claimDate"),
            "label": dataframe["label"].map(map_label),
            "created_at": datetime.now(UTC),
        }
    )

    


def _remove_cross_split_duplicates(
    splits: dict[str, pd.DataFrame],
) -> dict[str, int]:
    """Supprime les doublons entre les splits en respectant leur priorité."""
    seen: set[tuple[object, ...]] = set()
    removed: dict[str, int] = {}

    for split_name in SPLIT_PRIORITY:
        if split_name not in splits:
            continue

        dataframe = splits[split_name]
        keys = dataframe[list(DEDUPLICATION_COLUMNS)].itertuples(
            index=False, name=None
        )
        duplicate_mask = [key in seen for key in keys]

        removed[split_name] = sum(duplicate_mask)
        splits[split_name] = dataframe.loc[
            ~pd.Series(duplicate_mask, index=dataframe.index)
        ].copy()

        retained_keys = splits[split_name][
            list(DEDUPLICATION_COLUMNS)
        ].itertuples(index=False, name=None)
        seen.update(retained_keys)

    return removed


def import_sources(
    sources: tuple[SplitSource, ...],
    output_directory: Path,
    external_directory: Path | None = None,
    *,
    reader: Callable[[str], pd.DataFrame] = pd.read_csv,
) -> dict[str, object]:
    """Importe les splits, les sauvegarde séparément et retourne un rapport."""
    output_directory.mkdir(parents=True, exist_ok=True)

    if external_directory is not None:
        external_directory.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {
        "source": X_FACT_DATASET,
        "splits": {},
        "errors": [],
        "prepared_at": datetime.now(UTC).isoformat(),
    }

    harmonized_splits: dict[str, pd.DataFrame] = {}
    split_reports: dict[str, dict[str, object]] = {}

    for source in sources:
        try:
            raw = reader(source.url)

            if external_directory is not None:
                raw.to_csv(external_directory / source.output_name, index=False)

            split_report: dict[str, object] = {
                "raw_rows": len(raw),
                "languages": sorted(raw["language"].dropna().unique().tolist()),
                "source_label_report": source_label_report(raw),
            }

            harmonized = harmonize_split(raw, source.name)

            mapped = harmonized.loc[harmonized["label"].notna()].copy()
            mapped = mapped.loc[
                mapped["text"].fillna("").astype(str).str.strip().ne("")
            ]

            duplicate_count = int(
                mapped.duplicated(subset=list(DEDUPLICATION_COLUMNS)).sum()
            )
            mapped = mapped.drop_duplicates(subset=list(DEDUPLICATION_COLUMNS))

            harmonized_splits[source.name] = mapped
            split_reports[source.name] = {
                **split_report,
                "imported_rows": len(mapped),
                "excluded_rows": len(harmonized) - len(mapped),
                "duplicates_removed": duplicate_count,
            }

        except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
            report["errors"].append({"split": source.name, "error": str(error)})

    available_training_splits = {
        name: harmonized_splits[name]
        for name in SPLIT_PRIORITY
        if name in harmonized_splits
    }

    cross_split_duplicates = _remove_cross_split_duplicates(available_training_splits)

    for split_name, dataframe in harmonized_splits.items():
        if split_name in available_training_splits:
            dataframe = available_training_splits[split_name]
            split_reports[split_name]["cross_split_duplicates_removed"] = (
                cross_split_duplicates[split_name]
            )
        else:
            split_reports[split_name]["cross_split_duplicates_removed"] = 0

        validation = validate_dataframe(dataframe)
        output_path = output_directory / next(
            source.output_name for source in sources if source.name == split_name
        )
        dataframe.to_csv(output_path, index=False)

        split_reports[split_name].update(
            {
                "imported_rows": len(dataframe),
                "validation": validation,
                "output": str(output_path),
            }
        )
        report["splits"][split_name] = split_reports[split_name]

    return report
