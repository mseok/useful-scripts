#!/usr/bin/env python3
"""
Align a multi-state trajectory mmCIF to state 1 and rebuild bond display
from the last state geometry.

Examples
--------
1. Inside PyMOL
   PyMOL> run align_traj_cif.py
   PyMOL> load 8oko-seed1-baseline-trace-traj-s0.cif, traj
   PyMOL> align_traj_cif traj

2. From the shell
   pymol -cq align_traj_cif.py -- 8oko-seed1-baseline-trace-traj-s0.cif

3. Batch preprocess all CIFs into PyMOL sessions
   pymol -cq align_traj_cif.py -- *.cif --output-dir aligned_pse --save-format pse

Notes
-----
- PyMOL states are 1-based. The user's "0th image" corresponds to `state 1`.
- The bond topology is shared across states in PyMOL, so this script removes
  the current topology and recreates it from the last state's coordinates.
- Connectivity is rebuilt conservatively: same-residue covalent bonds,
  peptide C-N links between adjacent amino acids, and CYS SG-SG disulfides.
- In batch mode, each input is processed and saved independently so memory
  usage does not grow across many trajectories.
"""

import argparse
import os
import re
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from pymol import cmd
except ImportError as exc:
    raise SystemExit(
        "PyMOL Python API not found. Run this script with PyMOL, for example:\n"
        "  pymol -cq align_traj_cif.py -- your_traj.cif"
    ) from exc


AA_RESIDUES = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}

METAL_ELEMENTS = {
    "LI",
    "NA",
    "K",
    "RB",
    "CS",
    "MG",
    "CA",
    "SR",
    "BA",
    "ZN",
    "FE",
    "CU",
    "MN",
    "CO",
    "NI",
    "CD",
    "HG",
}

COVALENT_RADII = {
    "H": 0.31,
    "B": 0.85,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "SE": 1.20,
    "BR": 1.20,
    "I": 1.39,
    "ZN": 1.22,
}


def _object_name_from_path(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^A-Za-z0-9_]+", "_", stem)


def _normalize_element(atom) -> str:
    raw = (getattr(atom, "symbol", "") or getattr(atom, "elem", "") or "").strip()
    if not raw:
        letters = re.sub(r"[^A-Za-z]", "", getattr(atom, "name", ""))
        if not letters:
            return "C"
        upper = letters.upper()
        if len(upper) >= 2 and upper[:2] in COVALENT_RADII:
            return upper[:2]
        return upper[:1]

    upper = raw.upper()
    if len(upper) >= 2 and upper[:2] in COVALENT_RADII:
        return upper[:2]
    return upper[:1]


def _resi_number(atom) -> Optional[int]:
    match = re.search(r"-?\d+", getattr(atom, "resi", ""))
    if not match:
        return None
    return int(match.group(0))


def _residue_key(atom) -> Tuple[str, str, str, str]:
    return (
        getattr(atom, "segi", "").strip(),
        getattr(atom, "chain", "").strip(),
        getattr(atom, "resi", "").strip(),
        getattr(atom, "resn", "").strip().upper(),
    )


def _distance_sq(atom_a, atom_b) -> float:
    ax, ay, az = atom_a.coord
    bx, by, bz = atom_b.coord
    dx = ax - bx
    dy = ay - by
    dz = az - bz
    return dx * dx + dy * dy + dz * dz


def _bond_cutoff(atom_a, atom_b, max_cutoff: float = 2.30) -> float:
    elem_a = _normalize_element(atom_a)
    elem_b = _normalize_element(atom_b)
    radius_a = COVALENT_RADII.get(elem_a, 0.77)
    radius_b = COVALENT_RADII.get(elem_b, 0.77)

    cutoff = 1.18 * (radius_a + radius_b) + 0.08
    if "S" in (elem_a, elem_b):
        cutoff += 0.12
    return min(cutoff, max_cutoff)


def _within_covalent_cutoff(atom_a, atom_b, max_cutoff: float = 2.30) -> bool:
    min_distance_sq = 0.50 * 0.50
    cutoff = _bond_cutoff(atom_a, atom_b, max_cutoff=max_cutoff)
    distance_sq = _distance_sq(atom_a, atom_b)
    return min_distance_sq <= distance_sq <= cutoff * cutoff


def _infer_bonds_from_last_state(obj_name: str, state: int) -> List[Tuple[int, int]]:
    model = cmd.get_model(obj_name, state=state)
    residues: Dict[Tuple[str, str, str, str], List[object]] = defaultdict(list)
    bonds: Set[Tuple[int, int]] = set()

    for atom in model.atom:
        residues[_residue_key(atom)].append(atom)

    for atoms_in_residue in residues.values():
        for idx, atom_a in enumerate(atoms_in_residue):
            elem_a = _normalize_element(atom_a)
            if elem_a == "H" or elem_a in METAL_ELEMENTS:
                continue
            for atom_b in atoms_in_residue[idx + 1 :]:
                elem_b = _normalize_element(atom_b)
                if elem_b == "H" or elem_b in METAL_ELEMENTS:
                    continue
                if _within_covalent_cutoff(atom_a, atom_b):
                    bonds.add(tuple(sorted((atom_a.index, atom_b.index))))

    polymer_residues: Dict[Tuple[str, str], Dict[int, Dict[str, object]]] = defaultdict(dict)
    cysteine_sg_atoms: List[object] = []

    for residue_atoms in residues.values():
        first_atom = residue_atoms[0]
        resn = getattr(first_atom, "resn", "").strip().upper()
        segi = getattr(first_atom, "segi", "").strip()
        chain = getattr(first_atom, "chain", "").strip()
        resi_num = _resi_number(first_atom)

        if resn in AA_RESIDUES and resi_num is not None:
            atoms_by_name = {}
            for atom in residue_atoms:
                atom_name = getattr(atom, "name", "").strip()
                if atom_name and atom_name not in atoms_by_name:
                    atoms_by_name[atom_name] = atom
            polymer_residues[(segi, chain)][resi_num] = atoms_by_name

        if resn == "CYS":
            sg_atom = next(
                (
                    atom
                    for atom in residue_atoms
                    if getattr(atom, "name", "").strip() == "SG"
                    and _normalize_element(atom) == "S"
                ),
                None,
            )
            if sg_atom is not None:
                cysteine_sg_atoms.append(sg_atom)

    for residues_by_number in polymer_residues.values():
        for resi_num in sorted(residues_by_number):
            next_residue = residues_by_number.get(resi_num + 1)
            if next_residue is None:
                continue

            atom_c = residues_by_number[resi_num].get("C")
            atom_n = next_residue.get("N")
            if atom_c is None or atom_n is None:
                continue

            if _within_covalent_cutoff(atom_c, atom_n, max_cutoff=1.80):
                bonds.add(tuple(sorted((atom_c.index, atom_n.index))))

    for idx, atom_a in enumerate(cysteine_sg_atoms):
        for atom_b in cysteine_sg_atoms[idx + 1 :]:
            if _residue_key(atom_a) == _residue_key(atom_b):
                continue
            if _distance_sq(atom_a, atom_b) <= 2.30 * 2.30:
                bonds.add(tuple(sorted((atom_a.index, atom_b.index))))

    return sorted(bonds)


def _pick_align_selection(obj_name: str, requested: str) -> str:
    candidates = [
        requested,
        "polymer.protein and name CA",
        "polymer.protein and not hydro",
        "not hydro",
        "all",
    ]
    seen: Set[str] = set()

    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        selection = "({}) and ({})".format(obj_name, candidate)
        if cmd.count_atoms(selection) > 0:
            return candidate

    raise ValueError("No atoms available for alignment in object '{}'".format(obj_name))


def _rebuild_bonds(obj_name: str, bonds: Iterable[Tuple[int, int]]) -> None:
    cmd.unbond(obj_name, obj_name)

    for idx_a, idx_b in bonds:
        sel_a = "({}) and index {}".format(obj_name, idx_a)
        sel_b = "({}) and index {}".format(obj_name, idx_b)
        cmd.bond(sel_a, sel_b)

    cmd.rebuild(obj_name)


def process_object(
    obj_name: str,
    align_selection: str = "polymer.protein and name CA",
    representation: str = "sticks",
) -> None:
    if obj_name not in cmd.get_object_list("all"):
        raise ValueError("Object '{}' is not loaded in PyMOL.".format(obj_name))

    state_count = cmd.count_states(obj_name)
    if state_count < 1:
        raise ValueError("Object '{}' does not contain any states.".format(obj_name))

    resolved_selection = _pick_align_selection(obj_name, align_selection)

    if state_count > 1:
        cmd.intra_fit("({}) and ({})".format(obj_name, resolved_selection), 1)

    bonds = _infer_bonds_from_last_state(obj_name, state_count)
    _rebuild_bonds(obj_name, bonds)

    cmd.show(representation, "({}) and not hydro".format(obj_name))
    print(
        "[align_traj_cif] object={} states={} align_selection='{}' bond_source_state={} bonds={}".format(
            obj_name,
            state_count,
            resolved_selection,
            state_count,
            len(bonds),
        )
    )


def _build_output_path(input_path: str, output_dir: str, save_format: str) -> str:
    stem = os.path.splitext(os.path.basename(input_path))[0]
    filename = "{}_aligned_lastbond.{}".format(stem, save_format)
    return os.path.join(output_dir, filename)


def _save_processed_object(obj_name: str, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cmd.save(output_path, obj_name)
    print("[align_traj_cif] saved '{}'".format(output_path))


def _get_molecular_object_names(min_states: int = 1) -> List[str]:
    object_names = []
    for name in cmd.get_object_list("all"):
        if cmd.get_type(name) != "object:molecule":
            continue
        if cmd.count_states(name) < min_states:
            continue
        object_names.append(name)
    return object_names


def align_traj_cif(
    obj_name: str = "all",
    align_selection: str = "polymer.protein and name CA",
    representation: str = "sticks",
) -> None:
    if obj_name == "all":
        object_names = _get_molecular_object_names()
    else:
        object_names = [obj_name]

    if not object_names:
        raise ValueError("No molecular objects available in the current PyMOL session.")

    for name in object_names:
        process_object(name, align_selection=align_selection, representation=representation)


def align_all_traj_cif(
    align_selection: str = "polymer.protein and name CA",
    representation: str = "sticks",
) -> None:
    object_names = _get_molecular_object_names(min_states=2)
    if not object_names:
        raise ValueError("No multi-state molecular trajectory objects available in the current PyMOL session.")

    for name in object_names:
        process_object(name, align_selection=align_selection, representation=representation)

    print(
        "[align_all_traj_cif] processed {} trajectory object(s): {}".format(
            len(object_names), ", ".join(object_names)
        )
    )


cmd.extend("align_traj_cif", align_traj_cif)
cmd.extend("align_all_traj_cif", align_all_traj_cif)
if hasattr(cmd, "auto_arg") and hasattr(cmd, "object_sc"):
    # Complete the first argument against loaded object names instead of files.
    cmd.auto_arg[0]["align_traj_cif"] = [cmd.object_sc, "object", ", "]


def _parse_cli_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align trajectory mmCIF states to state 1 and rebuild bonds from the last state."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="trajectory mmCIF files to load into PyMOL before processing",
    )
    parser.add_argument(
        "--object",
        dest="object_name",
        default=None,
        help="PyMOL object name to use; only valid when a single input is provided",
    )
    parser.add_argument(
        "--align-selection",
        default="polymer.protein and name CA",
        help="PyMOL selection used for state-to-state alignment",
    )
    parser.add_argument(
        "--representation",
        default="sticks",
        help="representation shown after bond rebuilding (default: sticks)",
    )
    parser.add_argument(
        "--save-session",
        default=None,
        help="optional output .pse path",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="batch output directory; saves one processed file per input trajectory",
    )
    parser.add_argument(
        "--save-format",
        default="pse",
        help="output format for --output-dir, for example pse, pdb, or cif (default: pse)",
    )
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    args = _parse_cli_args(argv)
    cmd.set("retain_order", 1)

    if args.output_dir and args.save_session:
        raise SystemExit("--output-dir and --save-session cannot be used together.")

    if args.inputs:
        if args.object_name and len(args.inputs) != 1:
            raise SystemExit("--object can only be used with a single input file.")

        for path in args.inputs:
            obj_name = args.object_name or _object_name_from_path(path)
            print("[align_traj_cif] loading '{}' as '{}'".format(path, obj_name))
            cmd.load(path, obj_name)
            process_object(
                obj_name,
                align_selection=args.align_selection,
                representation=args.representation,
            )

            if args.output_dir:
                output_path = _build_output_path(path, args.output_dir, args.save_format)
                _save_processed_object(obj_name, output_path)
                cmd.delete(obj_name)
    else:
        target = args.object_name or "all"
        align_traj_cif(
            target,
            align_selection=args.align_selection,
            representation=args.representation,
        )

    if args.save_session:
        cmd.save(args.save_session)
        print("[align_traj_cif] saved session to '{}'".format(args.save_session))

    return 0


if __name__ == "__main__":
    cli_args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    raise SystemExit(main(cli_args))
