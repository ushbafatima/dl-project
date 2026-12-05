"""build a SimConfig from plain json-style dicts, with families given by name."""

from __future__ import annotations

from dataclasses import asdict

from .families import Family
from .halo_prior import HaloPrior
from .observe import ObservationConfig
from .simulate import SimConfig


def sim_config_from_dict(d: dict | None) -> SimConfig:
    d = dict(d or {})
    halo = dict(d.pop("halo", {}))
    if "families" in halo:
        halo["families"] = tuple(Family[name.upper()] for name in halo["families"])
    if "family_weights" in halo:
        halo["family_weights"] = tuple(halo["family_weights"])
    obs = ObservationConfig(**d.pop("observation", {}))
    return SimConfig(halo=HaloPrior(**halo), observation=obs, **d)


def sim_config_to_dict(cfg: SimConfig) -> dict:
    d = asdict(cfg)
    d["halo"]["families"] = [Family(f).name.lower() for f in cfg.halo.families]
    return d
