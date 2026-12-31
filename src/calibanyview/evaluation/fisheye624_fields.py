"""Render perspective fields using camera projection and unprojection."""
from __future__ import annotations

import torch


def lat_field(camera, g_cam, H, W):
    """Return latitude (H, W) in radians."""
    cam = camera.unsqueeze(0) if len(camera.shape) == 0 else camera
    uv1, _ = cam.image2world(cam.pixel_coordinates())
    rays = cam.pixel_bearing_many(uv1)
    g = torch.as_tensor(g_cam, dtype=rays.dtype, device=rays.device)
    g = g / torch.linalg.norm(g)
    lat = torch.einsum("...Nj,j->...N", rays, g)
    eps = 1e-6
    return torch.asin(lat.clamp(-1 + eps, 1 - eps)).reshape(H, W)


def up_field(camera, g_cam, H, W, eps: float = 1e-3):
    """Return image-coordinate up (2, H, W) by finite differences with x right and y down."""
    cam = camera.unsqueeze(0) if len(camera.shape) == 0 else camera
    px = cam.pixel_coordinates()                             # (1,N,2)
    d, valid = cam.image2world(px)
    d = cam.pixel_bearing_many(d)

    g = torch.as_tensor(g_cam, dtype=d.dtype, device=d.device)
    g = g / torch.linalg.norm(g)
    u = g.reshape(1, 1, 3).expand_as(d)

    up3 = u - (u * d).sum(-1, keepdim=True) * d
    n = torch.linalg.norm(up3, dim=-1, keepdim=True)
    up3 = up3 / n.clamp(min=1e-12)

    def _proj(b):
        p, _ = cam.project(b)
        p, _ = cam.distort(p)
        return cam.denormalize(p)

    dp = (d + eps * up3)
    dm = (d - eps * up3)
    dp = dp / torch.linalg.norm(dp, dim=-1, keepdim=True)
    dm = dm / torch.linalg.norm(dm, dim=-1, keepdim=True)

    duv = _proj(dp) - _proj(dm)
    nn = torch.linalg.norm(duv, dim=-1, keepdim=True)
    duv = duv / nn.clamp(min=1e-12)
    return duv.reshape(H, W, 2).permute(2, 0, 1).contiguous()


def verify_against_siclib(tol_deg: float = 0.5, n: int = 64):
    """Compare the projection-based fields to siclib on SimpleRadial and EUCM."""
    import math
    from ..geometry.eucm_geocalib_adapter import EUCMCamera
    from siclib.geometry.gravity import Gravity
    from siclib.geometry.perspective_fields import get_up_field, get_latitude_field
    from geocalib.camera import SimpleRadial

    out = []
    for name, cam in (
        ("pinhole ", SimpleRadial(torch.tensor(
            [[float(n), float(n), 0.9 * n, 0.9 * n, n / 2, n / 2, 0.0]],
            dtype=torch.float64))),
        ("radial:1", SimpleRadial(torch.tensor(
            [[float(n), float(n), 0.9 * n, 0.9 * n, n / 2, n / 2, -0.25]],
            dtype=torch.float64))),
        ("eucm    ", EUCMCamera(torch.tensor(
            [float(n), float(n), 0.9 * n, 0.9 * n, n / 2, n / 2, 0.62, 1.15],
            dtype=torch.float64))),
    ):
        for roll, pitch in ((0.0, 0.0), (12.0, -25.0), (-30.0, 40.0)):
            grav = Gravity.from_rp(
                torch.tensor([math.radians(roll)], dtype=torch.float64),
                torch.tensor([math.radians(pitch)], dtype=torch.float64))
            g3 = grav.vec3d.reshape(3)

            up_ref = get_up_field(cam, grav).reshape(n, n, 2).permute(2, 0, 1)
            up_new = up_field(cam, g3, n, n)
            cos = (up_ref * up_new).sum(0).clamp(-1, 1)
            ang = torch.rad2deg(torch.arccos(cos))
            yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            m = torch.hypot(xx - n / 2.0, yy - n / 2.0) > 3
            a_med = float(ang[m].median()); a_p95 = float(ang[m].quantile(0.95))

            lat_ref = get_latitude_field(cam, grav).reshape(n, n)
            lat_new = lat_field(cam, g3, n, n)
            l_max = float(torch.rad2deg((lat_ref - lat_new).abs()).max())

            ok = a_med < tol_deg and l_max < 1e-6
            out.append(ok)
            print(f"  {name} roll={roll:+6.1f} pitch={pitch:+6.1f} | "
                  f"up Δ med={a_med:6.3f}° p95={a_p95:7.3f}° | "
                  f"lat Δ max={l_max:.2e}°  {'OK' if ok else 'FAIL'}")
    return all(out)


if __name__ == "__main__":
    import sys
    print("Comparing against siclib get_up_field and get_latitude_field.")
    ok = verify_against_siclib()
    print("\n" + ("Perspective-field checks passed."
                  if ok else "FAILED"))
    sys.exit(0 if ok else 1)
