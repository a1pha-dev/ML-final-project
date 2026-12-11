"""Regression tests for the temporal holdout in the stage-four feature pipeline."""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage4_data as data


def example_tables():
    schema = data.checkpoint_features()
    events, vehicles = [], []
    for year in range(2018, 2026):
        # The archive computes KNN features using up to 64 points from two years.
        for i in range(40):
            key = {"collision_index": f"{year}-{i:02}", "collision_year": year}
            event = dict.fromkeys(schema.COLLISION, 1)
            event.update(key, date=f"{i % 28 + 1:02}/04/{year}", time="12:30",
                         latitude=52, longitude=-2, location_easting_osgr=1000 + i * 40,
                         location_northing_osgr=2000 + i, speed_limit=30,
                         pedestrian_crossing=13 if i % 2 else -1,
                         carriageway_hazards=11 if i % 2 else -1,
                         collision_severity=2 if i % 4 == 0 else 3)
            vehicle = dict.fromkeys(schema.VEHICLE, 1)
            vehicle.update(key, generic_make_model="Future" if year == 2025 else "Historic")
            events.append(event)
            vehicles.append(vehicle)
    return pd.DataFrame(events), pd.DataFrame(vehicles)


class TemporalHoldoutTest(unittest.TestCase):
    def test_future_observations_and_labels_leave_features_unchanged(self):
        events, vehicles = example_tables()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            events.loc[events.collision_year <= 2023].to_csv(folder / data.HISTORY_FILE, index=False)

            def write_recent(year):
                for name, table in [("collision", events), ("vehicle", vehicles)]:
                    table.loc[table.collision_year.between(2021, year)].to_csv(
                        folder / data.RECENT[name], index=False
                    )

            write_recent(2024)
            before, _, _ = data.build_matrices(folder, 2024)
            write_recent(2025)
            after, labels, _ = data.build_matrices(folder, 2025)
            pd.testing.assert_frame_equal(before, after.loc[before.index])

            future = events.collision_year.eq(2025)
            events.loc[future, "collision_severity"] = events.loc[future, "collision_severity"].map({2: 3, 3: 2})
            write_recent(2025)
            changed, new_labels, _ = data.build_matrices(folder, 2025)
            future_ids = events.loc[future, "collision_index"]
            self.assertTrue(labels.loc[future_ids, "y"].ne(new_labels.loc[future_ids, "y"]).all())
            pd.testing.assert_frame_equal(after, changed)


if __name__ == "__main__":
    unittest.main()
