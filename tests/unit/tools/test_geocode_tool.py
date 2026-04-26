"""
Test suite for the geocode tool.

This module provides a set of unit tests for the geocode tool, including:
- Test that GeocodeTool correctly geocodes a valid location.
- Test that GeocodeTool returns an error when the location is invalid.
- Test that GeocodeTool returns an error when the API call fails.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
import requests

from app.tools.geocode_tool import GeocodeTool


class TestGeocodeTool:
    @pytest.fixture
    def tool(self):
        return GeocodeTool()

    @patch("app.tools.geocode_tool.requests.get")
    def test_successful_geocode(self, mock_get, tool):
        """
        Test that GeocodeTool correctly geocodes a valid location.
        """
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "lat": "30.0444",
                "lon": "31.2357",
                "display_name": "Cairo, Egypt",
            }
        ]
        mock_get.return_value = mock_response

        output = tool._run("Cairo")
        result = json.loads(output)

        assert result["found"] is True
        assert result["latitude"] == pytest.approx(30.0444)
        assert result["longitude"] == pytest.approx(31.2357)
        assert result["resolved_location"] == "Cairo, Egypt"

    @patch("app.tools.geocode_tool.requests.get")
    def test_geocode_no_results(self, mock_get, tool):
        """
        Test that GeocodeTool returns an error when the location is invalid.
        """
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = []
        mock_get.return_value = mock_response

        output = tool._run("InvalidPlaceXYZ")
        result = json.loads(output)

        assert result["found"] is False
        assert "error" in result

    @patch("app.tools.geocode_tool.requests.get")
    def test_geocode_api_error(self, mock_get, tool):
        """
        Test that GeocodeTool returns an error when the API call fails.
        """
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_get.return_value = mock_response

        output = tool._run("Cairo")
        result = json.loads(output)

        assert result["found"] is False
        assert "Geocoding service returned status code" in result["error"]

    @patch(
        "app.tools.geocode_tool.requests.get", side_effect=requests.exceptions.Timeout
    )
    def test_geocode_timeout(self, mock_get, tool):
        """
        Test that GeocodeTool returns an error when the API call times out.
        """
        output = tool._run("Cairo")
        result = json.loads(output)

        assert result["found"] is False
        assert result["error"] == "Geocoding service timed out"

    @patch(
        "app.tools.geocode_tool.requests.get",
        side_effect=requests.exceptions.RequestException("Network down"),
    )
    def test_geocode_network_error(self, mock_get, tool):
        """
        Test that GeocodeTool returns an error when the API call fails.
        """
        output = tool._run("Cairo")
        result = json.loads(output)

        assert result["found"] is False
        assert "Network error" in result["error"]

    @patch(
        "app.tools.geocode_tool.requests.get", side_effect=Exception("Unknown failure")
    )
    def test_geocode_unexpected_error(self, mock_get, tool):
        """
        Test that GeocodeTool returns an error when the API call fails.
        """
        output = tool._run("Cairo")
        result = json.loads(output)

        assert result["found"] is False
        assert "Failed to geocode location" in result["error"]
