"""The weather ability (brain/weather.py), with a made-up Open-Meteo."""
import unittest
from unittest import mock

from brain import weather

HOME = {"location": "Pittsburgh, Pennsylvania, United States", "lat": 40.44062, "lon": -79.99589, "units": "f"}
ANSWER = {"current": {"temperature_2m": 31.6, "apparent_temperature": 24.2, "weather_code": 3, "wind_speed_10m": 9.7},
          "hourly": {"weather_code": [3, 2, 71], "precipitation_probability": [0, None, 40]},
          "daily": {"time": ["2026-12-30", "2026-12-31", "2027-01-01"], "weather_code": [3, 73, 0],
                    "temperature_2m_max": [36.4, 33.0, 40.1], "temperature_2m_min": [27.5, 25.0, 30.0],
                    "precipitation_probability_max": [5, 80, None]}}
PLACES = [{"label": "Springfield, Missouri, United States", "lat": 37.2, "lon": -93.3, "country_code": "US"},
          {"label": "Springfield, Illinois, United States", "lat": 39.8, "lon": -89.64, "country_code": "US"}]


class WeatherTests(unittest.TestCase):
    def setUp(self):
        weather.configure(HOME)
        weather._kept.clear()
        self.ask = mock.patch.object(weather.settings, "open_meteo", return_value=ANSWER).start()
        self.find = mock.patch.object(weather.settings, "geocode", return_value=PLACES).start()
        self.addCleanup(mock.patch.stopall)

    def test_home(self):
        for args in ({}, {"town": "Pittsburg"}, {"town": "Pittsburg", "region": "Pennsylvania"},
                     {"town": "Pittsburgh, Pennsylvania"}):
            text = weather.look_up(args)
            self.assertIn("Pittsburgh, Pennsylvania", text, args)
            self.assertIn("32 degrees, overcast", text)
            self.assertIn("Next 12 hours: light snow at worst, 40% chance", text)
            self.assertIn("Tomorrow: snow, high 33, low 25, 80% chance", text)
            self.assertIn("Friday: clear sky", text)
        self.find.assert_not_called()
        self.ask.assert_called_once()                       # the rest came from what he kept
        sent = self.ask.call_args.args[1]
        self.assertEqual((sent["latitude"], sent["longitude"]), ("40.44", "-80.00"))    # rounded

    def test_he_knows_his_town(self):
        self.assertIn("You live in Pittsburgh and", weather.tool()["function"]["description"])
        weather.configure({**HOME, "lat": None, "lon": None})
        self.assertIs(weather.tool(), weather.TOOL)

    def test_elsewhere(self):
        self.assertIn("Missouri", weather.look_up({"town": "Springfield"}))
        self.assertIn("Illinois", weather.look_up({"town": "Springfield", "region": "Illinois"}))
        self.assertIn("no place called", weather.look_up({"town": "Springfield", "region": "France"}))

    def test_what_goes_wrong(self):
        weather.configure({**HOME, "lat": None, "lon": None})
        self.assertIn("Ask them for the town", weather.look_up({}))
        weather.configure(HOME)
        self.ask.side_effect = OSError("no route")
        self.assertIn("did not answer", weather.look_up({}))
        self.ask.side_effect, self.ask.return_value = None, {"error": True}
        self.assertIn("did not answer", weather.look_up({}))


if __name__ == "__main__":
    unittest.main()
