import numpy as np

from data.geo import haversine_km, to_latlon, to_xyz


def test_round_trip():
    lat = np.array([0.0, 45.0, -33.9, 89.0])
    lon = np.array([0.0, -179.9, 151.2, 10.0])
    lat2, lon2 = to_latlon(to_xyz(lat, lon))
    assert np.allclose(lat, lat2) and np.allclose(lon, lon2)


def test_known_distance():
    # Paris to London is about 344 km
    d = haversine_km(48.8566, 2.3522, 51.5074, -0.1278)
    assert abs(d - 344) < 5


def test_date_line_is_close_in_3d():
    a, b = to_xyz(0.0, 179.9), to_xyz(0.0, -179.9)
    assert np.linalg.norm(a - b) < 0.01
