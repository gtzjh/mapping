import itertools
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from data_loader import load_data
from models import run_autogluon

logger = logging.getLogger(__name__)
CONFIG_PATH = Path(__file__).parent / "experiments.yml"


def _setup_logger() -> None:
    """Configure one shared log file for all runs."""
    log_path = Path("Results/log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load experiment configuration from YAML."""
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError("experiments.yml must be a mapping.")
    return config


def _normalize_years(years: Any) -> list[int]:
    """Normalize year set to an integer list."""
    if isinstance(years, int):
        return [years]
    if isinstance(years, list) and years and all(isinstance(y, int) for y in years):
        return years
    raise ValueError(f"Invalid years_set item: {years!r}")


def _normalize_continents(continents: Any) -> list[str] | None:
    """Normalize continent set to string list or None."""
    if continents is None:
        return None
    if isinstance(continents, list) and all(isinstance(c, str) for c in continents):
        return continents
    raise ValueError(f"Invalid continent_set item: {continents!r}")


def _years_key(years: list[int]) -> str:
    """Build stable key for year set."""
    return "y" + "_".join(str(y) for y in years)


def _continent_key(continents: list[str] | None) -> str:
    """Build stable key for continent set."""
    if continents is None:
        return "c_all"
    slug = "_".join(c.lower().replace(" ", "_") for c in continents)
    return f"c_{slug}"


def main() -> None:
    """Run all experiments from cartesian product config."""
    _setup_logger()
    config = _load_config(CONFIG_PATH)

    years_sets_raw = config.get("years_sets", [])
    continent_sets_raw = config.get("continent_sets", [])
    global_params = config.get("global_params", {})

    years_sets = [_normalize_years(item) for item in years_sets_raw]
    continent_sets = [_normalize_continents(item) for item in continent_sets_raw]

    experiments = list(itertools.product(years_sets, continent_sets))
    logger.info("Total experiments: %s", len(experiments))

    for years, continents in experiments:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        run_id = f"{timestamp}__{_years_key(years)}__{_continent_key(continents)}"
        results_dir = Path("Results") / run_id

        logger.info(f"\n\n\n[run_id={run_id}] START years={years} continents={continents}")

        try:
            data = load_data(
                data_path=global_params["data_path"],
                allergen_path=global_params["allergen_path"],
                region_shapefile_path=global_params["region_shapefile_path"],
                filter_region_codes=None,
                filter_continents=continents,
                target_year=years,
                max_uncertainty=float(global_params["max_uncertainty"]),
                exclude_species=bool(global_params["exclude_species"]),
                min_species_records=int(global_params["min_species_records"]),
                sample=bool(global_params["sample"]),
            )

            run_autogluon(
                data,
                results_dir=results_dir,
                y_name=global_params["y_name"],
                random_state=int(global_params["random_state"]),
            )
            logger.info(f"[run_id={run_id}] DONE")

        except Exception as exc:
            logger.exception(f"[run_id={run_id}] FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()