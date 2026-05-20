#!/usr/bin/env python3
"""
Render x0hat trajectory mmCIF files to MP4 movies with PyMOL.

Designed for large trajectory CIFs:
- load one CIF at a time;
- render states to sequential PNG frames;
- encode frames with ffmpeg;
- delete the PyMOL object and temporary frames after each movie.

PyMOL examples
--------------
PyMOL> x0hat_movie 8gl0-sample0-x0hat-traj.cif
PyMOL> x0hat_movie 8gl0-sample0-x0hat-traj.cif, output=movies/8gl0-s0.mp4, stride=2
PyMOL> x0hat_movie_batch *.cif, output_dir=movies, fps=24

Shell example on this macOS install
-----------------------------------
/Applications/PyMOL.app/Contents/MacOS/PyMOL -cq pymol_x0hat_movie.py -- "*.cif" --output-dir movies
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable, List, Optional, Sequence

try:
    from pymol import cmd
except ImportError as exc:
    raise SystemExit(
        "PyMOL Python API not found. Run with PyMOL, for example:\n"
        "  /Applications/PyMOL.app/Contents/MacOS/PyMOL -cq pymol_x0hat_movie.py -- your_traj.cif"
    ) from exc


DEFAULT_ALIGN_SELECTION = "polymer.protein and name CA"
DEFAULT_REPRESENTATION = "sticks"
DEFAULT_STYLE = "auto"
DEFAULT_OUTPUT_DIR = "movies"
DEFAULT_FFMPEG = "ffmpeg"


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text not in {"", "0", "false", "no", "off", "none"}


def _as_int(value, default: int) -> int:
    if value is None or str(value).strip() == "":
        return default
    return int(float(value))


def _as_float(value, default: float) -> float:
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def _natkey(path: str) -> List[object]:
    base = os.path.basename(path)
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", base)]


def _object_name_from_path(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    name = re.sub(r"[^A-Za-z0-9_]+", "_", stem)
    if not name:
        name = "traj"
    if name[0].isdigit():
        name = "traj_" + name
    return name


def _expand_files(patterns: Sequence[str]) -> List[str]:
    paths: List[str] = []
    for pattern in patterns:
        expanded = os.path.expanduser(pattern)
        matches = glob.glob(expanded)
        if matches:
            paths.extend(matches)
        else:
            paths.append(expanded)

    unique_paths = sorted({os.path.abspath(path) for path in paths}, key=_natkey)
    return [path for path in unique_paths if os.path.isfile(path)]


def _format_rate(value) -> str:
    number = float(value)
    if number <= 0:
        raise ValueError("fps must be positive.")
    if number.is_integer():
        return str(int(number))
    return str(number)


def _selected_states(state_count: int, start, stop, stride) -> List[int]:
    first = max(_as_int(start, 1), 1)
    last_arg = _as_int(stop, 0)
    step = max(_as_int(stride, 1), 1)
    last = state_count if last_arg <= 0 else min(last_arg, state_count)
    if first > last:
        raise ValueError(
            "No states selected: start={} stop={} state_count={}".format(first, last, state_count)
        )
    return list(range(first, last + 1, step))


def _default_output_path(input_path: str, output_dir: str) -> str:
    stem = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.abspath(os.path.join(os.path.expanduser(output_dir), stem + ".mp4"))


def _resolve_ffmpeg(ffmpeg: str) -> Optional[str]:
    candidates = []
    if ffmpeg:
        candidates.append(os.path.expanduser(ffmpeg))
    candidates.extend([DEFAULT_FFMPEG, "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"])

    for candidate in candidates:
        if os.path.isabs(candidate) and os.path.exists(candidate):
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _encode_mp4(
    frame_dir: str,
    output_path: str,
    fps,
    ffmpeg: str,
    overwrite,
    codec: str,
    crf,
    preset: str,
) -> None:
    ffmpeg_path = _resolve_ffmpeg(ffmpeg)
    if ffmpeg_path is None:
        raise RuntimeError(
            "ffmpeg was not found. Install ffmpeg or pass ffmpeg=/path/to/ffmpeg."
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    input_pattern = os.path.join(frame_dir, "frame_%05d.png")
    command = [
        ffmpeg_path,
        "-y" if _as_bool(overwrite) else "-n",
        "-framerate",
        _format_rate(fps),
        "-i",
        input_pattern,
        "-vf",
        "format=yuv420p",
        "-c:v",
        codec,
        "-preset",
        preset,
        "-crf",
        str(_as_int(crf, 18)),
        "-movflags",
        "+faststart",
        output_path,
    ]
    print("[x0hat_movie] encoding {}".format(output_path))
    subprocess.run(command, check=True)


def _command_registered(name: str) -> bool:
    return hasattr(cmd, "keyword") and name in getattr(cmd, "keyword")


def _run_existing_align_helper(obj_name: str, align_selection: str, representation: str) -> bool:
    if not _command_registered("align_traj_cif"):
        return False

    command = "align_traj_cif {}, {}, {}".format(obj_name, align_selection, representation)
    print("[x0hat_movie] using existing align_traj_cif helper")
    try:
        cmd.do(command)
    except Exception as exc:
        print("[x0hat_movie] align_traj_cif failed; falling back to intra_fit: {}".format(exc))
        return False
    return True


def _pick_align_selection(obj_name: str, requested: str) -> str:
    candidates = [
        requested,
        "polymer.protein and name CA",
        "polymer.protein and not hydro",
        "not hydro",
        "all",
    ]
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        selection = "({}) and ({})".format(obj_name, candidate)
        if cmd.count_atoms(selection) > 0:
            return candidate
    raise ValueError("No atoms available for alignment in object '{}'.".format(obj_name))


def _align_states(obj_name: str, align_selection: str) -> None:
    state_count = cmd.count_states(obj_name)
    if state_count < 2:
        return

    resolved = _pick_align_selection(obj_name, align_selection)
    print("[x0hat_movie] intra_fit states to state 1 using '{}'".format(resolved))
    cmd.intra_fit("({}) and ({})".format(obj_name, resolved), 1)


def _apply_style(obj_name: str, style: str, representation: str, background: str) -> None:
    obj_sel = "({})".format(obj_name)
    visible_sel = "{} and not hydro".format(obj_sel)
    style = (style or DEFAULT_STYLE).strip().lower()
    representation = (representation or DEFAULT_REPRESENTATION).strip()

    cmd.bg_color(background)
    cmd.hide("everything", obj_sel)

    if style == "auto":
        protein_sel = "{} and polymer.protein".format(obj_sel)
        if cmd.count_atoms(protein_sel) > 0:
            cmd.show("cartoon", protein_sel)
            cmd.set("cartoon_transparency", 0.65, protein_sel)
            cmd.color("gray80", protein_sel)
            cmd.show("sticks", visible_sel)
            try:
                cmd.util.cnc(visible_sel)
            except Exception:
                pass
        else:
            cmd.show(representation, visible_sel)
            try:
                cmd.util.cnc(visible_sel)
            except Exception:
                pass
    else:
        cmd.show(style, visible_sel)
        try:
            cmd.util.cnc(visible_sel)
        except Exception:
            pass

    cmd.hide("everything", "{} and hydro".format(obj_sel))
    cmd.set("orthoscopic", 1)
    cmd.set("antialias", 2)
    cmd.set("stick_radius", 0.16)
    cmd.rebuild()


def _prepare_view(obj_name: str, use_current_view, buffer) -> None:
    if _as_bool(use_current_view):
        return

    selection = "({}) and not hydro".format(obj_name)
    cmd.orient(selection)
    cmd.zoom(selection, buffer=_as_float(buffer, 8.0))


def _render_frames(
    obj_name: str,
    frame_dir: str,
    states: Iterable[int],
    width,
    height,
    ray,
    quiet,
) -> int:
    width_i = _as_int(width, 1600)
    height_i = _as_int(height, 1200)
    ray_i = 1 if _as_bool(ray) else 0
    quiet_b = _as_bool(quiet)
    states = list(states)

    if not states:
        raise ValueError("No states to render.")

    cmd.mset("1 -{}".format(max(states)))
    os.makedirs(frame_dir, exist_ok=True)

    for frame_index, state in enumerate(states, 1):
        cmd.frame(state)
        cmd.refresh()
        frame_path = os.path.join(frame_dir, "frame_{:05d}.png".format(frame_index))
        cmd.png(frame_path, width=width_i, height=height_i, ray=ray_i, quiet=1)
        if not quiet_b and (frame_index == 1 or frame_index == len(states) or frame_index % 10 == 0):
            print(
                "[x0hat_movie] rendered frame {}/{} from state {}".format(
                    frame_index, len(states), state
                )
            )

    return len(states)


def x0hat_movie(
    input_path,
    output="",
    output_dir=DEFAULT_OUTPUT_DIR,
    obj="",
    fps=24,
    width=1600,
    height=1200,
    start=1,
    stop=0,
    stride=1,
    align=1,
    align_selection=DEFAULT_ALIGN_SELECTION,
    fix_bonds=1,
    representation=DEFAULT_REPRESENTATION,
    style=DEFAULT_STYLE,
    background="white",
    use_current_view=0,
    buffer=8.0,
    ray=0,
    keep_frames=0,
    frame_dir="",
    ffmpeg=DEFAULT_FFMPEG,
    overwrite=1,
    codec="libx264",
    crf=18,
    preset="medium",
    quiet=0,
    delete_after=1,
):
    """Render one multi-state trajectory CIF to an MP4 movie."""

    path = os.path.abspath(os.path.expanduser(str(input_path)))
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    output_path = os.path.abspath(os.path.expanduser(output)) if output else _default_output_path(path, output_dir)
    obj_name = str(obj).strip() or _object_name_from_path(path)
    state_count = 0

    ffmpeg_path = _resolve_ffmpeg(ffmpeg)
    if ffmpeg_path is None:
        raise RuntimeError(
            "ffmpeg was not found. Install ffmpeg or pass ffmpeg=/path/to/ffmpeg."
        )

    if frame_dir:
        frames_path = os.path.abspath(os.path.expanduser(frame_dir))
        os.makedirs(frames_path, exist_ok=True)
        remove_frames = False
    else:
        parent_dir = os.path.dirname(output_path) or os.getcwd()
        os.makedirs(parent_dir, exist_ok=True)
        frames_path = tempfile.mkdtemp(
            prefix=os.path.splitext(os.path.basename(output_path))[0] + "_frames_",
            dir=parent_dir,
        )
        remove_frames = not _as_bool(keep_frames)

    try:
        cmd.set("retain_order", 1)
        cmd.set("defer_builds_mode", 3)
        cmd.delete(obj_name)

        print("[x0hat_movie] loading {}".format(path))
        cmd.load(path, obj_name, quiet=1)
        state_count = cmd.count_states(obj_name)
        states = _selected_states(state_count, start, stop, stride)
        print(
            "[x0hat_movie] object={} states={} selected_frames={}".format(
                obj_name, state_count, len(states)
            )
        )

        used_helper = False
        if _as_bool(fix_bonds):
            used_helper = _run_existing_align_helper(
                obj_name,
                str(align_selection),
                str(representation),
            )

        if _as_bool(align) and not used_helper:
            _align_states(obj_name, str(align_selection))

        _apply_style(obj_name, str(style), str(representation), str(background))
        _prepare_view(obj_name, use_current_view, buffer)
        frame_count = _render_frames(
            obj_name,
            frames_path,
            states,
            width,
            height,
            ray,
            quiet,
        )
        _encode_mp4(
            frames_path,
            output_path,
            fps,
            ffmpeg_path,
            overwrite,
            str(codec),
            crf,
            str(preset),
        )
        print("[x0hat_movie] wrote {} from {} frame(s)".format(output_path, frame_count))
        return output_path
    finally:
        if _as_bool(delete_after):
            cmd.delete(obj_name)
        if remove_frames:
            shutil.rmtree(frames_path, ignore_errors=True)
        elif state_count:
            print("[x0hat_movie] kept frames in {}".format(frames_path))


def x0hat_movie_batch(
    pattern="*.cif",
    output_dir=DEFAULT_OUTPUT_DIR,
    fps=24,
    width=1600,
    height=1200,
    start=1,
    stop=0,
    stride=1,
    align=1,
    align_selection=DEFAULT_ALIGN_SELECTION,
    fix_bonds=1,
    representation=DEFAULT_REPRESENTATION,
    style=DEFAULT_STYLE,
    background="white",
    use_current_view=0,
    buffer=8.0,
    ray=0,
    keep_frames=0,
    ffmpeg=DEFAULT_FFMPEG,
    overwrite=1,
    codec="libx264",
    crf=18,
    preset="medium",
    quiet=0,
):
    """Render every CIF matching pattern to one MP4 per CIF."""

    files = _expand_files([str(pattern)])
    if not files:
        raise FileNotFoundError("No files matched pattern '{}'.".format(pattern))

    output_paths = []
    for index, path in enumerate(files, 1):
        output_path = _default_output_path(path, output_dir)
        print("[x0hat_movie_batch] {}/{} {}".format(index, len(files), path))
        result = x0hat_movie(
            path,
            output=output_path,
            fps=fps,
            width=width,
            height=height,
            start=start,
            stop=stop,
            stride=stride,
            align=align,
            align_selection=align_selection,
            fix_bonds=fix_bonds,
            representation=representation,
            style=style,
            background=background,
            use_current_view=use_current_view,
            buffer=buffer,
            ray=ray,
            keep_frames=keep_frames,
            ffmpeg=ffmpeg,
            overwrite=overwrite,
            codec=codec,
            crf=crf,
            preset=preset,
            quiet=quiet,
            delete_after=1,
        )
        output_paths.append(result)

    print("[x0hat_movie_batch] wrote {} movie(s) to {}".format(len(output_paths), output_dir))
    return output_paths


cmd.extend("x0hat_movie", x0hat_movie)
cmd.extend("x0hat_movie_batch", x0hat_movie_batch)


def _parse_cli_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render multi-state x0hat trajectory CIF files to MP4 movies."
    )
    parser.add_argument("inputs", nargs="*", help="CIF files or glob patterns")
    parser.add_argument("-o", "--output", default="", help="output MP4 path; only valid with one input")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="directory for batch MP4 outputs")
    parser.add_argument("--fps", default=24, type=float)
    parser.add_argument("--width", default=1600, type=int)
    parser.add_argument("--height", default=1200, type=int)
    parser.add_argument("--start", default=1, type=int, help="first PyMOL state to render, 1-based")
    parser.add_argument("--stop", default=0, type=int, help="last state to render; 0 means all states")
    parser.add_argument("--stride", default=1, type=int)
    parser.add_argument("--align", dest="align", action="store_true", default=True)
    parser.add_argument("--no-align", dest="align", action="store_false")
    parser.add_argument("--align-selection", default=DEFAULT_ALIGN_SELECTION)
    parser.add_argument("--fix-bonds", dest="fix_bonds", action="store_true", default=True)
    parser.add_argument("--no-fix-bonds", dest="fix_bonds", action="store_false")
    parser.add_argument("--representation", default=DEFAULT_REPRESENTATION)
    parser.add_argument("--style", default=DEFAULT_STYLE, help="auto, cartoon, sticks, spheres, lines, ...")
    parser.add_argument("--background", default="white")
    parser.add_argument("--use-current-view", action="store_true")
    parser.add_argument("--buffer", default=8.0, type=float)
    parser.add_argument("--ray", action="store_true", help="use PyMOL ray tracing for each frame")
    parser.add_argument("--keep-frames", action="store_true")
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    parser.add_argument("--no-overwrite", dest="overwrite", action="store_false", default=True)
    parser.add_argument("--codec", default="libx264")
    parser.add_argument("--crf", default=18, type=int)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    args = _parse_cli_args(argv)
    patterns = args.inputs or ["*.cif"]
    files = _expand_files(patterns)
    if not files:
        raise SystemExit("No CIF files matched: {}".format(", ".join(patterns)))

    if args.output and len(files) != 1:
        raise SystemExit("--output can only be used when exactly one input CIF is selected.")

    if len(files) == 1:
        x0hat_movie(
            files[0],
            output=args.output,
            output_dir=args.output_dir,
            fps=args.fps,
            width=args.width,
            height=args.height,
            start=args.start,
            stop=args.stop,
            stride=args.stride,
            align=args.align,
            align_selection=args.align_selection,
            fix_bonds=args.fix_bonds,
            representation=args.representation,
            style=args.style,
            background=args.background,
            use_current_view=args.use_current_view,
            buffer=args.buffer,
            ray=args.ray,
            keep_frames=args.keep_frames,
            ffmpeg=args.ffmpeg,
            overwrite=args.overwrite,
            codec=args.codec,
            crf=args.crf,
            preset=args.preset,
            quiet=args.quiet,
        )
    else:
        for path in files:
            x0hat_movie(
                path,
                output=_default_output_path(path, args.output_dir),
                fps=args.fps,
                width=args.width,
                height=args.height,
                start=args.start,
                stop=args.stop,
                stride=args.stride,
                align=args.align,
                align_selection=args.align_selection,
                fix_bonds=args.fix_bonds,
                representation=args.representation,
                style=args.style,
                background=args.background,
                use_current_view=args.use_current_view,
                buffer=args.buffer,
                ray=args.ray,
                keep_frames=args.keep_frames,
                ffmpeg=args.ffmpeg,
                overwrite=args.overwrite,
                codec=args.codec,
                crf=args.crf,
                preset=args.preset,
                quiet=args.quiet,
            )

    return 0


if __name__ == "__main__":
    cli_args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    raise SystemExit(main(cli_args))
