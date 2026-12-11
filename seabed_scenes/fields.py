"""Random fields, smoothing and the scene grid."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal


def stage_rng(seed: int, stage: str) -> np.random.Generator:
    """Independent, reproducible RNG per (scene seed, stage name)."""
    return np.random.default_rng([seed, zlib.crc32(stage.encode())])


@dataclass(frozen=True)
class Grid:
    """Square raster centred on the origin. Local ENU metres; row 0 is the northern edge."""

    size_m: float
    res_m: float

    @property
    def n(self) -> int:
        return int(round(self.size_m / self.res_m))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.n)

    @property
    def half(self) -> float:
        return self.size_m / 2.0

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        """X (east) and Y (north) of pixel centres, each shape (n, n)."""
        c = -self.half + (np.arange(self.n, dtype=np.float32) + 0.5) * self.res_m
        X, Y = np.meshgrid(c, c[::-1])
        return X, Y

    def to_pixel(self, x, y):
        """World (x, y) -> integer (row, col), clipped to the grid."""
        col = np.floor((np.asarray(x) + self.half) / self.res_m).astype(int)
        row = np.floor((self.half - np.asarray(y)) / self.res_m).astype(int)
        return np.clip(row, 0, self.n - 1), np.clip(col, 0, self.n - 1)

    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(-self.half, self.half, self.res_m, self.res_m)


def grf(rng: np.random.Generator, shape: tuple[int, int], res_m: float, corr_m: float) -> np.ndarray:
    """Periodic Gaussian random field, zero mean, unit variance.

    White noise filtered by a Gaussian kernel of standard deviation corr_m (done in Fourier space).
    """
    white = rng.standard_normal(shape)
    k0 = np.fft.fftfreq(shape[0], d=res_m)
    k1 = np.fft.rfftfreq(shape[1], d=res_m)
    k2 = k0[:, None] ** 2 + k1[None, :] ** 2
    filt = np.exp(-2.0 * np.pi**2 * corr_m**2 * k2)
    f = np.fft.irfft2(np.fft.rfft2(white) * filt, s=shape)
    f -= f.mean()
    f /= f.std() + 1e-12
    return f.astype(np.float32)


def gaussian_smooth(z: np.ndarray, sigma_m: float, res_m: float) -> np.ndarray:
    return ndimage.gaussian_filter(z, sigma=sigma_m / res_m, mode="reflect")


def disk_mean(z: np.ndarray, radius_m: float, res_m: float) -> np.ndarray:
    """Mean of z within a disk of the given radius (reflect-padded edges)."""
    r = int(round(radius_m / res_m))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    k = (xx**2 + yy**2 <= r * r).astype(np.float32)
    k /= k.sum()
    zp = np.pad(z, r, mode="reflect")
    return signal.fftconvolve(zp, k, mode="valid").astype(np.float32)


def slope_deg(z: np.ndarray, res_m: float, scale_m: float) -> np.ndarray:
    """Slope in degrees after smoothing the DEM at scale_m."""
    zs = gaussian_smooth(z, scale_m / 2.0, res_m)
    gy, gx = np.gradient(zs, res_m)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    """Downsample the last two axes by an integer factor f."""
    *lead, h, w = a.shape
    return a.reshape(*lead, h // f, f, w // f, f).mean(axis=(-3, -1))
