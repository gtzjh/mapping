import math
import sys
import unittest
from pathlib import Path

import ee


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PREPARATION_DIR = REPO_ROOT / "datapreparation"
if str(DATA_PREPARATION_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_PREPARATION_DIR))

from step6_sub_gee_composite import sample_composite
from utils.GEE import initialize_gee_client


BUFFER_DEGREES = 0.1
ABS_TOL = 1e-6

# TODO: 把 expected 里的占位值替换成你已经确认过的真实结果。
TEST_CASES = [
    {
        "record_id": "case_01_manaus",
        "longitude": -60.0217,
        "latitude": -3.1190,
        "year": 2020,
        "utm_epsg": 32721,
        "expected": {"A00": 0.008858131244778633, "EVI": 0.06641629338264465, "BAI": 51.967037200927734, "LAND": 6, "DEM": 44},
    },
    {
        "record_id": "case_02_yosemite",
        "longitude": -119.5383,
        "latitude": 37.8651,
        "year": 2021,
        "utm_epsg": 32611,
        "expected": {"A00": 0.13588619232177734, "EVI": 0.1610047072172165, "BAI": 29.165151596069336, "LAND": 7, "DEM": 2621},
    },
    {
        "record_id": "case_03_reykjavik",
        "longitude": -21.8174,
        "latitude": 64.1265,
        "year": 2022,
        "utm_epsg": 32627,
        "expected": {"A00": -0.06299115717411041, "EVI": 0.04225848987698555, "BAI": 31.018178939819336, "LAND": 6, "DEM": -9999},
    },
    {
        "record_id": "case_04_paris",
        "longitude": 2.3522,
        "latitude": 48.8566,
        "year": 2023,
        "utm_epsg": 32631,
        "expected": {"A00": 0.07111111283302307, "EVI": 0.06375804543495178, "BAI": 874.278076171875, "LAND": 6, "DEM": 46},
    },
    {
        "record_id": "case_05_nairobi",
        "longitude": 36.8219,
        "latitude": -1.2921,
        "year": 2024,
        "utm_epsg": 32737,
        "expected": {"A00": 0.1663360297679901, "EVI": 0.12718838453292847, "BAI": 268.842529296875, "LAND": 6, "DEM": 1661},
    },
    {
        "record_id": "case_06_new_delhi",
        "longitude": 77.2090,
        "latitude": 28.6139,
        "year": 2019,
        "utm_epsg": 32643,
        "expected": {"A00": 0.03543252497911453, "EVI": 0.13107220828533173, "BAI": 119.84916687011719, "LAND": 6, "DEM": 214},
    },
    {
        "record_id": "case_07_ulaanbaatar",
        "longitude": 106.9057,
        "latitude": 47.8864,
        "year": 2018,
        "utm_epsg": 32648,
        "expected": {"A00": 0.06698962301015854, "EVI": 0.03885527327656746, "BAI": 337.9043884277344, "LAND": 6, "DEM": 1301},
    },
    {
        "record_id": "case_08_sydney",
        "longitude": 151.2093,
        "latitude": -33.8688,
        "year": 2017,
        "utm_epsg": 32756,
        "expected": {"A00": 0.17937716841697693, "EVI": 0.09239887446165085, "BAI": 26.681259155273438, "LAND": 6, "DEM": 63},
    },
    {
        "record_id": "case_09_atacama",
        "longitude": -68.2013,
        "latitude": -22.9087,
        "year": 2020,
        "utm_epsg": 32719,
        "expected": {"A00": -0.14173009991645813, "EVI": -9999, "BAI": -9999, "LAND": 6, "DEM": 2443},
    },
    {
        "record_id": "case_10_christchurch",
        "longitude": 172.6362,
        "latitude": -43.5321,
        "year": 2021,
        "utm_epsg": 32759,
        "expected": {"A00": 0.09842368215322495, "EVI": -9999, "BAI": -9999, "LAND": 6, "DEM": 15},
    },
]


def _build_chunk_bounds(longitude: float, latitude: float) -> ee.Geometry:
    return ee.Geometry.Rectangle(
        [
            longitude - BUFFER_DEGREES,
            latitude - BUFFER_DEGREES,
            longitude + BUFFER_DEGREES,
            latitude + BUFFER_DEGREES,
        ],
        geodesic=False,
    )


def _build_feature_collection(record_id: str, longitude: float, latitude: float) -> ee.FeatureCollection:
    return ee.FeatureCollection(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [longitude, latitude],
                    },
                    "properties": {"record_id": record_id},
                }
            ],
        }
    )


def _assert_value_close(test_case: unittest.TestCase, actual: object, expected: object, *, label: str) -> None:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        test_case.assertIsNotNone(actual, msg=f"{label} 实际值为 None")
        test_case.assertTrue(
            math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=ABS_TOL),
            msg=f"{label} 不一致: actual={actual}, expected={expected}",
        )
        return
    test_case.assertEqual(actual, expected, msg=f"{label} 不一致: actual={actual}, expected={expected}")


def _format_value(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.12f}"
    return repr(value)


def _print_case_comparison(case: dict[str, object], actual_properties: dict[str, object]) -> None:
    print("\n" + "=" * 80)
    print(
        "CASE:",
        case["record_id"],
        f"year={case['year']}",
        f"lon={case['longitude']}",
        f"lat={case['latitude']}",
        f"utm_epsg={case['utm_epsg']}",
    )
    print("-" * 80)
    print(f"{'band':<8} {'expected':>18} {'actual':>18} {'delta':>18}")

    expected_values = case["expected"]
    for band_name, expected_value in expected_values.items():
        actual_value = actual_properties.get(band_name, "<missing>")
        if (
            isinstance(expected_value, (int, float))
            and not isinstance(expected_value, bool)
            and isinstance(actual_value, (int, float))
            and not isinstance(actual_value, bool)
        ):
            delta_text = f"{float(actual_value) - float(expected_value):.12f}"
        else:
            delta_text = "N/A"
        print(
            f"{band_name:<8} "
            f"{_format_value(expected_value):>18} "
            f"{_format_value(actual_value):>18} "
            f"{delta_text:>18}"
        )
    print("=" * 80, flush=True)


class TestStep6SubGeeCompositeRealEE(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        initialize_gee_client()

    def test_sample_composite_matches_expected_values(self) -> None:
        for case in TEST_CASES:
            with self.subTest(record_id=case["record_id"], year=case["year"]):
                result = sample_composite(
                    chunk_bounds=_build_chunk_bounds(case["longitude"], case["latitude"]),
                    feature_collection=_build_feature_collection(
                        case["record_id"],
                        case["longitude"],
                        case["latitude"],
                    ),
                    year=case["year"],
                    utm_epsg=case["utm_epsg"],
                    tile_scale=4,
                )

                features = result.get("features", [])
                self.assertEqual(len(features), 1, msg=f"{case['record_id']} 返回 feature 数异常")
                actual_properties = features[0]["properties"]
                self.assertEqual(
                    actual_properties.get("record_id"),
                    case["record_id"],
                    msg=f"{case['record_id']} 的 record_id 不一致",
                )
                _print_case_comparison(case, actual_properties)

                for band_name, expected_value in case["expected"].items():
                    self.assertIn(
                        band_name,
                        actual_properties,
                        msg=f"{case['record_id']} 缺少波段 {band_name}",
                    )
                    _assert_value_close(
                        self,
                        actual_properties[band_name],
                        expected_value,
                        label=f"{case['record_id']}:{band_name}",
                    )

                for terrain_band_name, lower_bound, upper_bound in (
                    ("SLOPE", 0.0, 90.0),
                    ("ASPECT", 0.0, 360.0),
                ):
                    self.assertIn(
                        terrain_band_name,
                        actual_properties,
                        msg=f"{case['record_id']} 缺少波段 {terrain_band_name}",
                    )
                    terrain_value = actual_properties[terrain_band_name]
                    if terrain_value == -9999:
                        continue
                    self.assertTrue(
                        lower_bound <= float(terrain_value) <= upper_bound,
                        msg=(
                            f"{case['record_id']}:{terrain_band_name} 超出范围: "
                            f"{terrain_value}"
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
