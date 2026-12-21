"""One-command CLI converter from PhysX/Isaac USD, Newton/Warp, URDF, SDF, or MJCF into Chrono (`chrono-convert`).

Usage:
  chrono-convert robot.usda --from physx --out robot_chrono.xml
  chrono-convert newton_export.json --from newton --out robot_chrono.xml
  chrono-convert robot.urdf --out robot_chrono.xml --gen-script train_chrono.py --gpu l4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .importers import convert_to_mjcf
from .studio import generate_translated_pipeline, inspect_mjcf


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert PhysX/Isaac USD, Newton/Warp, URDF, SDF, or MJCF assets into Chrono."
    )
    ap.add_argument("input", help="Path to source asset (.usda/.usd, .json Newton export, .urdf, .sdf, .xml)")
    ap.add_argument(
        "--from",
        dest="src_fmt",
        default="auto",
        choices=["auto", "physx", "newton", "urdf", "sdf", "mjcf"],
        help="Source simulator / schema format (default: auto)",
    )
    ap.add_argument("--out", default="", help="Output Chrono MJCF XML path (default: <stem>_chrono.xml)")
    ap.add_argument("--fixed-base", action="store_true", help="Import root as fixed-base instead of floating-base")
    ap.add_argument("--no-floor", action="store_true", help="Do not inject default floor plane")
    ap.add_argument("--gen-script", default="", help="Optional path to emit a hardware-tuned Chrono training script")
    ap.add_argument("--gpu", default="l4", help="Target GPU preset for --gen-script (e.g. rtx_pro_6000, h100, l4, t4, amd_rx_6800s)")
    args = ap.parse_args(argv)

    in_p = Path(args.input)
    out_p = Path(args.out) if args.out else in_p.with_name(f"{in_p.stem}_chrono.xml")
    xml, pcfg, meta = convert_to_mjcf(
        in_p,
        fmt=args.src_fmt,
        floating_base=not args.fixed_base,
        add_floor=not args.no_floor,
        out_path=out_p,
    )
    insp = inspect_mjcf(xml_text=xml)
    print(f"[chrono-convert] {in_p.name} ({args.src_fmt}) -> {out_p}")
    print(
        f"  Model: {meta['model_name']} | NB={insp['nb']} NQ={insp['nq']} NV={insp['nv']} NU={insp['nu']} "
        f"| mode=--{pcfg.mode} | stribeck={pcfg.contact.stribeck_ratio:.2f}"
    )
    print(f"  Mapped: {', '.join(meta['mapped_features'])}")
    if meta["warnings"]:
        for w in meta["warnings"]:
            print(f"  Warning: {w}")

    if args.gen_script:
        fw_map = {"physx": "physx_isaac", "newton": "newton", "urdf": "gym", "sdf": "gym", "mjcf": "mjlab"}
        fw = fw_map.get(args.src_fmt, "physx_isaac" if in_p.suffix.lower() in (".usd", ".usda") else "rsl_rl")
        tr = generate_translated_pipeline({
            "framework": fw,
            "gpu": args.gpu,
            "xml_path": str(out_p),
            "obs_dim": max(insp["nq"] + insp["nv"], 12),
            "act_dim": max(insp["nu"], 1),
        })
        Path(args.gen_script).write_text(tr["script"], encoding="utf-8")
        print(f"  Generated Chrono training script -> {args.gen_script} (launch: {tr['bash_cmd']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
