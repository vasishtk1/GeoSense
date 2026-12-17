"""Geometry helpers for working with latitude and longitude."""

import numpy as np

EARTH_RADIUS_KM = 6371.0


def to_xyz(lat, lon):
    """Convert degrees of latitude and longitude to points on the unit sphere.

    Clustering in 3D avoids the seam at longitude +180 / -180, where two
    nearby points would otherwise look far apart.
    """
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        axis=-1,
    )


def to_latlon(xyz):
    """Convert points in 3D (any length) back to degrees of latitude and longitude."""
    xyz = np.asarray(xyz, dtype=np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    lat = np.degrees(np.arcsin(np.clip(xyz[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometers between two sets of points."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
