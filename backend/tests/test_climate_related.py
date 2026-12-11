"""Which hazard layers are climate hazards.

The Bank's climate and disaster risk screening and its results indicators keep
climate hazards (flood, cyclone wind, drought, rain-triggered landslides) apart
from geophysical ones (earthquakes, earthquake-triggered landslides). The
catalogue says so in its `climate_related` column; the two socioeconomic layers
are exposure, not hazards, and leave it empty. No network.

Run from backend/ with the repo's venv:  python -m unittest discover -s tests
"""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from app.api import hazards  # noqa: E402
from app.assistant import conversations, domain, guides, tools  # noqa: E402

tools.load()

from app.assistant.tools import query  # noqa: E402

# family -> (climate_related, layers in the catalogue)
FAMILIES = {
    "Flood hazard": (True, 9),
    "Tropical cyclone": (True, 6),
    "Drought": (True, 5),
    "Landslides, precipitation": (True, 3),
    "Landslides, earthquakes": (False, 1),
    "Earthquakes": (False, 3),
    "Socioeconomic": (None, 2),
}


def catalogue() -> dict[str, dict]:
    with mock.patch.object(hazards, "_hazards_cache", None):
        return hazards.load_hazards_dict()


def family(h: dict) -> str:
    if h["category"] == "Landslides":
        return "Landslides, earthquakes" if "Earthquakes" in h["hazard"] else "Landslides, precipitation"
    return h["category"]


class Parser(unittest.TestCase):
    def test_true_and_false_in_any_case(self):
        for text, expected in (("true", True), ("false", False), ("True", True),
                               ("FALSE", False), (" true ", True)):
            with self.subTest(text=text):
                self.assertIs(hazards.climate_related({"climate_related": text}), expected)

    def test_a_boolean_that_pandas_made_of_the_text(self):
        self.assertIs(hazards.climate_related({"climate_related": True}), True)
        self.assertIs(hazards.climate_related({"climate_related": False}), False)

    def test_anything_else_is_unknown(self):
        for hazard in (None, {}, {"climate_related": None}, {"climate_related": ""},
                       {"climate_related": "nan"}, {"climate_related": "yes"}, {"climate_related": "1"}):
            with self.subTest(hazard=hazard):
                self.assertIsNone(hazards.climate_related(hazard))


class Catalogue(unittest.TestCase):
    def test_every_row_has_a_valid_value(self):
        with open(hazards.settings.HAZARD_LAYERS_CSV, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            self.assertIn("climate_related", reader.fieldnames)
            rows = list(reader)
        self.assertEqual(len(rows), 29)
        for row in rows:
            with self.subTest(hazard=row["hazard"]):
                self.assertIn(row["climate_related"], ("true", "false", ""))
                # only the exposure layers are left empty
                self.assertEqual(row["climate_related"] == "", row["category"] == "Socioeconomic")

    def test_the_families_hold_their_class(self):
        by_family: dict[str, list] = {}
        for h in catalogue().values():
            by_family.setdefault(family(h), []).append(hazards.climate_related(h))
        self.assertEqual(set(by_family), set(FAMILIES))
        for name, (expected, count) in FAMILIES.items():
            with self.subTest(family=name):
                self.assertEqual(by_family[name], [expected] * count)


class Surfaces(unittest.TestCase):
    """Every place that lists a hazard's fields carries the tag."""

    def test_the_brief_carries_it(self):
        for h in catalogue().values():
            with self.subTest(hazard=h["hazard_id"]):
                brief = domain.hazard_brief(h)
                self.assertIn("climate_related", brief)
                self.assertIs(brief["climate_related"], hazards.climate_related(h))

    def test_the_api_lists_and_describes_it(self):
        client = TestClient(main.app)
        listed = {h["id"]: h for h in client.get("/api/hazards").json()["hazards"]}
        self.assertEqual(len(listed), 29)
        for hazard_id, h in catalogue().items():
            with self.subTest(hazard=hazard_id):
                expected = hazards.climate_related(h)
                self.assertIn("climate_related", listed[hazard_id])
                self.assertIs(listed[hazard_id]["climate_related"], expected)
                one = client.get(f"/api/hazards/{hazard_id}").json()
                self.assertIs(one["climate_related"], expected)

    def test_list_hazards_filters_on_it(self):
        conv = conversations.Conversation(id="test-climate", created=0.0)
        everything = query.list_hazards(conv)
        self.assertEqual(everything["count"], 29)

        climate = query.list_hazards(conv, climate_related=True)
        self.assertEqual(climate["count"], 23)
        self.assertTrue(all(h["climate_related"] is True for h in climate["hazards"]))
        self.assertEqual(
            climate["categories"], ["Drought", "Flood hazard", "Landslides", "Tropical cyclone"]
        )

        geophysical = query.list_hazards(conv, climate_related=False)
        self.assertEqual(geophysical["count"], 4)
        self.assertTrue(all(h["climate_related"] is False for h in geophysical["hazards"]))
        self.assertEqual(geophysical["categories"], ["Earthquakes", "Landslides"])

        # the exposure layers are neither
        self.assertEqual(everything["count"], climate["count"] + geophysical["count"] + 2)

        one = query.list_hazards(conv, category="Landslides", climate_related=False)
        self.assertEqual([h["name"] for h in one["hazards"]],
                         ["Susceptibility Class of Landslides Triggered By Earthquakes"])

    def test_get_hazard_carries_it(self):
        conv = conversations.Conversation(id="test-climate", created=0.0)
        for ref, expected in (
            ("flood_hazard_100_years_existing_climate", True),
            ("peak_ground_acceleration_pga_475_years", False),
            ("population_distribution_ghsl_2020", None),
        ):
            with self.subTest(hazard=ref):
                self.assertIs(query.get_hazard(conv, ref)["climate_related"], expected)


class Documented(unittest.TestCase):
    def test_the_tool_and_the_guide_name_the_field(self):
        props = tools.REGISTRY["list_hazards"].params["properties"]
        self.assertEqual(props["climate_related"]["type"], "boolean")
        self.assertIn("climate_related", tools.REGISTRY["list_hazards"].description)
        self.assertIn("`climate_related`", guides.MULTI_HAZARD)


if __name__ == "__main__":
    unittest.main()
