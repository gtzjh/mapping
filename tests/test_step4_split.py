from pathlib import Path
import re
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
STEP4_CLEAN = REPO_ROOT / "DataPreparation" / "step4_clean.R"
STEP4_SPTHIN = REPO_ROOT / "DataPreparation" / "step4_spThin.R"
STEP5_FORMAT = REPO_ROOT / "DataPreparation" / "step5_format.py"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class Step4SplitTest(unittest.TestCase):
    def test_step4_clean_writes_clean_outputs_without_spthin_logic(self) -> None:
        clean_source = read_text(STEP4_CLEAN)

        self.assertIn('OUTPUT_DIR <- "data/GBIF_clean"', clean_source)
        self.assertNotIn("library(spThin)", clean_source)
        self.assertNotIn("spThin::thin", clean_source)
        self.assertNotIn("run_spatial_thinning(", clean_source)

    def test_step4_spthin_reads_clean_outputs_and_writes_thinned_outputs(self) -> None:
        spthin_source = read_text(STEP4_SPTHIN)

        self.assertIn('INPUT_DIR <- "data/GBIF_clean"', spthin_source)
        self.assertIn('OUTPUT_DIR <- "data/GBIF_thinned"', spthin_source)
        self.assertIn("library(spThin)", spthin_source)
        self.assertIn("spThin::thin", spthin_source)
        self.assertIn("run_spatial_thinning(", spthin_source)

    def test_step4_modules_share_default_year_range(self) -> None:
        clean_source = read_text(STEP4_CLEAN)
        spthin_source = read_text(STEP4_SPTHIN)

        for constant_name in ("MIN_YEAR", "MAX_YEAR"):
            clean_match = re.search(rf"^{constant_name} <- (\d+L)", clean_source, re.MULTILINE)
            spthin_match = re.search(rf"^{constant_name} <- (\d+L)", spthin_source, re.MULTILINE)
            self.assertIsNotNone(clean_match)
            self.assertIsNotNone(spthin_match)
            self.assertEqual(clean_match.group(1), spthin_match.group(1))

    def test_step5_reads_thinned_outputs(self) -> None:
        step5_source = read_text(STEP5_FORMAT)

        self.assertIn('"GBIF_thinned"', step5_source)
        self.assertNotIn('"GBIF_cleaned"', step5_source)


if __name__ == "__main__":
    unittest.main()
