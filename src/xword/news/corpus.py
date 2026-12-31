"""DayCorpus persistence (gitignored) and CorpusManifest persistence (committed)."""

from __future__ import annotations

from pathlib import Path

from xword.models import CorpusManifest, DayCorpus


def corpus_path(news_date: str, data_dir: Path) -> Path:
    """Return path to gitignored full-body DayCorpus file."""
    return data_dir / "corpora" / f"{news_date}.json"


def manifest_path(news_date: str, runs_dir: Path) -> Path:
    """Return path to lightweight committed CorpusManifest file."""
    return runs_dir / "manifests" / f"{news_date}.json"


def save_corpus_and_manifest(
    corpus: DayCorpus,
    manifest: CorpusManifest,
    data_dir: Path,
    runs_dir: Path,
) -> tuple[Path, Path]:
    """Persist full bodies to data/ and lightweight metadata to runs/."""
    c_path = corpus_path(corpus.news_date, data_dir)
    m_path = manifest_path(corpus.news_date, runs_dir)
    c_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    c_path.write_text(corpus.model_dump_json(indent=2), encoding="utf-8")
    m_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return c_path, m_path


def load_corpus(news_date: str, data_dir: Path) -> DayCorpus:
    """Load a cached DayCorpus from disk."""
    path = corpus_path(news_date, data_dir)
    return DayCorpus.model_validate_json(path.read_text(encoding="utf-8"))


def load_manifest(news_date: str, runs_dir: Path) -> CorpusManifest:
    """Load a cached CorpusManifest from disk."""
    path = manifest_path(news_date, runs_dir)
    return CorpusManifest.model_validate_json(path.read_text(encoding="utf-8"))
