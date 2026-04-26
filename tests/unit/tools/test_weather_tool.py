"""
Test suite for the weather tool.

This module provides a set of unit tests for the weather tool, including:
- Test that WeatherTool returns valid forecast on success.
- Test that WeatherTool returns an error when the API call fails.
- Test that WeatherTool returns an error when the API call times out.
- Test that WeatherTool returns an error when the API call fails.
"""

from unittest.mock import patch, MagicMock
from app.tools.weather_tool import WeatherTool


class TestWeatherTool:
    @patch("app.tools.weather_tool.requests.get")
    def test_run_successful_response(self, mock_get):
        """Test that WeatherTool returns valid forecast on success."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "current": {
                "temperature_2m": 24.5,
                "relative_humidity_2m": 60,
                "wind_speed_10m": 12,
                "weather_code": 1,
            },
            "current_units": {
                "temperature_2m": "°C",
                "relative_humidity_2m": "%",
                "wind_speed_10m": "km/h",
            },
            "daily": {
                "time": ["2025-04-30"],
                "weather_code": [1],
                "temperature_2m_max": [30],
                "temperature_2m_min": [20],
                "precipitation_sum": [0.5],
            },
            "daily_units": {
                "temperature_2m_max": "°C",
                "precipitation_sum": "mm",
            },
        }
        mock_get.return_value = mock_response

        tool = WeatherTool()
        result = tool._run(
            latitude=30.05, longitude=31.25, location_name="Cairo", days=1
        )
        assert "Weather for Cairo" in result
        assert "Current Conditions" in result
        assert "Temperature: 24.5°C" in result
        assert "Condition: Mainly clear" in result

    @patch("app.tools.weather_tool.requests.get", side_effect=Exception("Boom"))
    def test_run_unexpected_exception(self, mock_get):
        """Test that unexpected exception is handled gracefully."""
        tool = WeatherTool()
        result = tool._run(latitude=30.05, longitude=31.25)
        assert "Sorry, I couldn't get the weather information" in result
        assert "Boom" in result

    @patch("app.tools.weather_tool.requests.get", side_effect=TimeoutError("Timeout"))
    def test_run_timeout_exception(self, mock_get):
        """Test that timeout exception is handled gracefully."""
        tool = WeatherTool()
        result = tool._run(latitude=30.05, longitude=31.25)
        assert "Sorry, I couldn't get the weather information" in result
        assert "Error: Timeout" in result

    @patch("app.tools.weather_tool.requests.get")
    def test_run_error_status_code(self, mock_get):
        """Test non-200 status codes are handled as failures."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_get.return_value = mock_response

        tool = WeatherTool()
        result = tool._run(latitude=30.05, longitude=31.25)
        assert "weather information" in result
        assert "500" in result

    def test_weather_description_mapping(self):
        """Test known weather codes return correct descriptions."""
        tool = WeatherTool()
        assert tool._get_weather_description(0) == "Clear sky"
        assert tool._get_weather_description(63) == "Moderate rain"
        assert tool._get_weather_description(999) == "Unknown"
