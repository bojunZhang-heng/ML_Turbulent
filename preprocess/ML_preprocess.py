"""Convert OpenFOAM cell fields into aligned point-cloud text files.

The generated files contain one row per cell:

    <time>_position  : x y z
    <time>_pressure  : p
    <time>_velocity  : Ux Uy Uz

The script deliberately checks the FoamFile ``format`` entry for every mesh
and field file.  Mesh files may be ASCII or binary, and scalar/vector fields
may be ASCII or binary.  Cell coordinates are calculated as the average of
the face centres belonging to each cell, which keeps the coordinate and field
ordering identical without requiring OpenFOAM to be installed on Windows.
"""

from __future__ import annotations

import argparse
import mmap
import os
import re
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Iterator, Optional, Sequence


#DEFAULT_CASE_DIR = Path(r"E:\OpenFOAM\run_3")
#DEFAULT_OUTPUT_DIR = Path(r"E:\OpenFOAM\run_3\ML_output")
DEFAULT_CASE_DIR = "/work/mae-zhangbj/OpenFOAM/mae-zhangbj-v2212/run/car/DrivAerML_car/run_3"
DEFAULT_OUTPUT_DIR = "/work/mae-zhangbj/OpenFOAM/mae-zhangbj-v2212/run/car/DrivAerML_car/ML_output"
DEFAULT_MESH_DIR = DEFAULT_CASE_DIR
HEADER_BYTES = 128 * 1024


class PreprocessError(RuntimeError):
    pass


def read_header(path: Path) -> str:
    with path.open("rb") as stream:
        return stream.read(HEADER_BYTES).decode("latin-1")


def file_format(path: Path) -> str:
    header = read_header(path)
    match = re.search(r"\bformat\s+(ascii|binary)\s*;", header, re.IGNORECASE)
    if not match:
        raise PreprocessError(f"{path}: FoamFile.format is missing or unsupported")
    return match.group(1).lower()


def header_number(path: Path, pattern: str, description: str) -> int:
    header = read_header(path)
    match = re.search(pattern, header, re.MULTILINE)
    if not match:
        raise PreprocessError(f"{path}: cannot find {description}")
    return int(match.group(1))


def header_arch(path: Path) -> tuple[str, int, int]:
    header = read_header(path)
    arch = re.search(r"\barch\s+\"([^\"]+)\"\s*;", header)
    arch_text = arch.group(1) if arch else "LSB;label=32;scalar=64"
    endian = "<" if "LSB" in arch_text.upper() else ">"
    label_match = re.search(r"label\s*=\s*(32|64)", arch_text)
    scalar_match = re.search(r"scalar\s*=\s*(32|64)", arch_text)
    label_bytes = int(label_match.group(1)) // 8 if label_match else 4
    scalar_bytes = int(scalar_match.group(1)) // 8 if scalar_match else 8
    return endian, label_bytes, scalar_bytes


def list_data_start(path: Path) -> tuple[int, int]:
    """Return (element count, byte offset immediately after the opening '(')."""
    with path.open("rb") as stream:
        data = stream.read(HEADER_BYTES)
    text = data.decode("latin-1")
    matches = list(re.finditer(r"(?m)^\s*(\d+)\s*\(", text))
    if not matches:
        raise PreprocessError(f"{path}: cannot locate OpenFOAM list data")
    match = matches[-1]
    return int(match.group(1)), match.end()


def compact_face_layout(path: Path, label_bytes: int) -> tuple[int, int, int, int]:
    """Return actual face count and the two lists in a binary faceCompactList.

    OpenFOAM stores this type as two consecutive lists:

        (nFaces + 1 offsets) ) (nLabels vertex labels)

    The closing delimiter, second count, and opening delimiter between the
    lists are ASCII even when the labels themselves are binary.
    """
    offset_count, offsets_start = list_data_start(path)
    if offset_count < 2:
        raise PreprocessError(f"{path}: invalid faceCompactList offset count {offset_count}")
    separator_start = offsets_start + offset_count * label_bytes
    with path.open("rb") as stream:
        stream.seek(separator_start)
        separator = stream.read(128)
    match = re.match(rb"\)\s*(\d+)\s*\(", separator)
    if not match:
        raise PreprocessError(f"{path}: cannot locate vertex-label list in binary faceCompactList")
    label_count = int(match.group(1))
    labels_start = separator_start + match.end()
    face_count = offset_count - 1
    return face_count, offsets_start, labels_start, label_count


class TokenReader:
    def __init__(self, stream: BinaryIO, chunk_size: int = 1024 * 1024):
        self.stream = stream
        self.chunk_size = chunk_size
        self.buffer = b""
        self.eof = False

    def _fill(self) -> bool:
        chunk = self.stream.read(self.chunk_size)
        if chunk:
            self.buffer += chunk
            return True
        self.eof = True
        return False

    def next(self) -> str:
        while True:
            match = re.match(rb"\s*(\(|\)|[^\s()]+)", self.buffer)
            if match:
                token = match.group(1)
                self.buffer = self.buffer[match.end():]
                return token.decode("ascii")
            if self.eof:
                raise PreprocessError("unexpected end of an ASCII OpenFOAM list")
            self._fill()


def number(token: str) -> float:
    try:
        return float(token)
    except ValueError as exc:
        raise PreprocessError(f"invalid numeric token in ASCII field: {token!r}") from exc


def read_scalar_or_vector_ascii(
    reader: TokenReader, components: int
) -> tuple[float, ...]:
    if components == 1:
        return (number(reader.next()),)
    opening = reader.next()
    if opening != "(":
        raise PreprocessError(f"expected '(' for vector value, got {opening!r}")
    values = tuple(number(reader.next()) for _ in range(components))
    closing = reader.next()
    if closing != ")":
        raise PreprocessError(f"expected ')' for vector value, got {closing!r}")
    return values


def binary_format(endian: str, scalar_bytes: int) -> str:
    if scalar_bytes == 4:
        return endian + "f"
    if scalar_bytes == 8:
        return endian + "d"
    raise PreprocessError(f"unsupported OpenFOAM scalar width: {scalar_bytes * 8}")


def label_format(endian: str, label_bytes: int) -> str:
    if label_bytes == 4:
        return endian + "i"
    if label_bytes == 8:
        return endian + "q"
    raise PreprocessError(f"unsupported OpenFOAM label width: {label_bytes * 8}")


def iter_field_values(path: Path, components: int, expected_count: int) -> Iterator[tuple[float, ...]]:
    fmt = file_format(path)
    endian, _, scalar_bytes = header_arch(path)
    count, data_start = list_data_start(path)
    if count != expected_count:
        raise PreprocessError(
            f"{path}: contains {count} values, but the mesh contains {expected_count} cells"
        )
    if fmt == "ascii":
        with path.open("rb") as stream:
            stream.seek(data_start)
            reader = TokenReader(stream)
            for _ in range(count):
                yield read_scalar_or_vector_ascii(reader, components)
        return

    item_format = binary_format(endian, scalar_bytes)
    item_size = struct.calcsize(item_format)
    value_format = endian + ("" if components == 1 else "") + ("d" if scalar_bytes == 8 else "f")
    with path.open("rb") as stream:
        stream.seek(data_start)
        for _ in range(count):
            if components == 1:
                raw = stream.read(item_size)
                if len(raw) != item_size:
                    raise PreprocessError(f"{path}: binary scalar list ended early")
                yield (struct.unpack(item_format, raw)[0],)
            else:
                raw = stream.read(item_size * components)
                if len(raw) != item_size * components:
                    raise PreprocessError(f"{path}: binary vector list ended early")
                yield struct.unpack(endian + ("f" if scalar_bytes == 4 else "d") * components, raw)


def create_zero_mmap(path: Path, count: int, item_size: int) -> tuple[BinaryIO, mmap.mmap]:
    stream = path.open("w+b")
    stream.truncate(count * item_size)
    return stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_WRITE)


def map_array_value(mapped: mmap.mmap, offset: int, fmt: str) -> float:
    return struct.unpack_from(fmt, mapped, offset)[0]


def add_array_value(mapped: mmap.mmap, offset: int, fmt: str, value: float) -> None:
    struct.pack_into(fmt, mapped, offset, map_array_value(mapped, offset, fmt) + value)


def read_label(mapped: mmap.mmap, index: int, start: int, fmt: str) -> int:
    return struct.unpack_from(fmt, mapped, start + index * struct.calcsize(fmt))[0]


def parse_mesh_counts(mesh_dir: Path) -> tuple[Path, Path, Path, Path, int, int]:
    poly_mesh = mesh_dir / "constant" / "polyMesh"
    points = poly_mesh / "points"
    faces = poly_mesh / "faces"
    owner = poly_mesh / "owner"
    neighbour = poly_mesh / "neighbour"
    for path in (points, faces, owner, neighbour):
        if not path.is_file():
            raise PreprocessError(f"mesh file does not exist: {path}")
        print(f"[format] {path.name}: {file_format(path)}")

    owner_count = header_number(owner, r"(?m)^\s*(\d+)\s*\(", "owner count")
    cell_match = re.search(r"\bnCells\s*:\s*(\d+)", read_header(owner))
    if not cell_match:
        raise PreprocessError(f"{owner}: cannot find nCells in FoamFile.note")
    cell_count = int(cell_match.group(1))
    if file_format(faces) == "binary":
        face_count, _, _, _ = compact_face_layout(faces, header_arch(faces)[1])
    else:
        face_count, _ = list_data_start(faces)
    if owner_count != face_count:
        raise PreprocessError(
            f"mesh owner has {owner_count} entries, but faces has {face_count} faces"
        )
    return points, faces, owner, neighbour, cell_count, face_count


def map_points(path: Path, temp_dir: Path) -> tuple[BinaryIO, mmap.mmap, int, int, str, int]:
    fmt = file_format(path)
    endian, label_bytes, scalar_bytes = header_arch(path)
    count, data_start = list_data_start(path)
    if fmt == "ascii":
        cache_path = temp_dir / "points.bin"
        cache_stream, cache_map = create_zero_mmap(cache_path, count * 3, 8)
        try:
            with path.open("rb") as source:
                source.seek(data_start)
                reader = TokenReader(source)
                for point_index in range(count):
                    point = read_scalar_or_vector_ascii(reader, 3)
                    for component, value in enumerate(point):
                        struct.pack_into("<d", cache_map, (point_index * 3 + component) * 8, value)
        finally:
            cache_map.flush()
            cache_map.close()
            cache_stream.close()
        stream = cache_path.open("rb")
        mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        return stream, mapped, count, 0, "<", 8
    stream = path.open("rb")
    mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    return stream, mapped, count, data_start, endian, scalar_bytes


def point_value(mapped: mmap.mmap, data_start: int, index: int, component: int, endian: str, scalar_bytes: int) -> float:
    value_fmt = binary_format(endian, scalar_bytes)
    return struct.unpack_from(value_fmt, mapped, data_start + (index * 3 + component) * scalar_bytes)[0]


def process_geometry(
    points_path: Path,
    faces_path: Path,
    owner_path: Path,
    neighbour_path: Path,
    cell_count: int,
    face_count: int,
    temp_dir: Path,
) -> Path:
    point_stream, point_map, point_count, point_start, point_endian, point_scalar_bytes = map_points(points_path, temp_dir)
    owner_fmt_endian, owner_label_bytes, _ = header_arch(owner_path)
    owner_fmt = label_format(owner_fmt_endian, owner_label_bytes)
    owner_format = file_format(owner_path)
    neighbour_format = file_format(neighbour_path)
    owner_count, owner_start = list_data_start(owner_path)
    neighbour_count, neighbour_start = list_data_start(neighbour_path)
    owner_stream = owner_path.open("rb")
    neighbour_stream = neighbour_path.open("rb")
    owner_map = mmap.mmap(owner_stream.fileno(), 0, access=mmap.ACCESS_READ) if owner_format == "binary" else None
    neighbour_map = mmap.mmap(neighbour_stream.fileno(), 0, access=mmap.ACCESS_READ) if neighbour_format == "binary" else None
    owner_reader = None
    neighbour_reader = None
    if owner_format == "ascii":
        owner_stream.seek(owner_start)
        owner_reader = TokenReader(owner_stream)
    if neighbour_format == "ascii":
        neighbour_stream.seek(neighbour_start)
        neighbour_reader = TokenReader(neighbour_stream)
    sum_streams = []
    sum_maps = []
    try:
        for axis in "xyz":
            stream, mapped = create_zero_mmap(temp_dir / f"sum_{axis}.bin", cell_count, 8)
            sum_streams.append(stream)
            sum_maps.append(mapped)
        count_stream, count_map = create_zero_mmap(temp_dir / "face_count.bin", cell_count, 8)
        sum_fmt = "<d"
        count_fmt = "<d"
        face_endian, face_label_bytes, _ = header_arch(faces_path)
        face_fmt = label_format(face_endian, face_label_bytes)
        faces_fmt = file_format(faces_path)
        if faces_fmt == "binary":
            binary_face_count, face_offsets_start, face_labels_start, label_count = compact_face_layout(
                faces_path, face_label_bytes
            )
            if binary_face_count != face_count:
                raise PreprocessError(
                    f"{faces_path}: face count changed while opening file"
                )
            face_stream = faces_path.open("rb")
            face_map = mmap.mmap(face_stream.fileno(), 0, access=mmap.ACCESS_READ)
        else:
            face_stream = faces_path.open("rb")
            face_stream.seek(faces_start)
            face_reader = TokenReader(face_stream)
            face_map = None

        def add_cell(cell_index: int, center: tuple[float, float, float]) -> None:
            if cell_index < 0 or cell_index >= cell_count:
                raise PreprocessError(f"mesh cell index out of range: {cell_index}")
            cell_offset = cell_index * 8
            for axis in range(3):
                add_array_value(sum_maps[axis], cell_offset, sum_fmt, center[axis])
            add_array_value(count_map, cell_offset, count_fmt, 1.0)

        try:
            for face_index in range(face_count):
                if faces_fmt == "binary":
                    begin = read_label(face_map, face_index, face_offsets_start, face_fmt)
                    end = read_label(face_map, face_index + 1, face_offsets_start, face_fmt)
                    vertices = [
                        read_label(face_map, begin + vertex, face_labels_start, face_fmt)
                        for vertex in range(end - begin)
                    ]
                else:
                    vertex_count = int(face_reader.next())
                    vertices = [int(face_reader.next()) for _ in range(vertex_count)]
                if not vertices:
                    raise PreprocessError(f"empty face at index {face_index}")
                center = tuple(
                    sum(point_value(point_map, point_start, point_index, axis, point_endian, point_scalar_bytes) for point_index in vertices)
                    / len(vertices)
                    for axis in range(3)
                )
                if owner_format == "binary":
                    owner_index = read_label(owner_map, face_index, owner_start, owner_fmt)
                else:
                    owner_index = int(owner_reader.next())
                add_cell(owner_index, center)
                if face_index < neighbour_count:
                    if neighbour_format == "binary":
                        neighbour_index = read_label(neighbour_map, face_index, neighbour_start, owner_fmt)
                    else:
                        neighbour_index = int(neighbour_reader.next())
                    add_cell(neighbour_index, center)
                if face_index and face_index % 1_000_000 == 0:
                    print(f"[geometry] {face_index:,}/{face_count:,} faces")
        finally:
            if face_map is not None:
                face_map.close()
            face_stream.close()

        position_path = temp_dir / "positions.bin"
        position_stream = position_path.open("w+b")
        position_stream.truncate(cell_count * 24)
        position_map = mmap.mmap(position_stream.fileno(), 0, access=mmap.ACCESS_WRITE)
        try:
            for cell_index in range(cell_count):
                offset = cell_index * 8
                face_total = map_array_value(count_map, offset, count_fmt)
                if face_total <= 0:
                    raise PreprocessError(f"cell {cell_index} has no faces")
                for axis in range(3):
                    coordinate = map_array_value(sum_maps[axis], offset, sum_fmt) / face_total
                    struct.pack_into("<d", position_map, cell_index * 24 + axis * 8, coordinate)
        finally:
            position_map.flush()
            position_map.close()
            position_stream.close()
        return position_path
    finally:
        for mapped in sum_maps:
            mapped.flush()
            mapped.close()
        count_map.flush()
        count_map.close()
        for stream in sum_streams:
            stream.close()
        count_stream.close()
        if owner_map is not None:
            owner_map.close()
        if neighbour_map is not None:
            neighbour_map.close()
        owner_stream.close()
        neighbour_stream.close()
        point_map.close()
        point_stream.close()


def write_positions(path: Path, position_path: Path, cell_count: int) -> None:
    with position_path.open("rb") as source, path.open("w", encoding="ascii", newline="\n") as target:
        position_map = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for cell_index in range(cell_count):
                x, y, z = struct.unpack_from("<ddd", position_map, cell_index * 24)
                target.write(f"{x:.12g} {y:.12g} {z:.12g}\n")
        finally:
            position_map.close()


def write_field(path: Path, values: Iterator[tuple[float, ...]]) -> None:
    with path.open("w", encoding="ascii", newline="\n") as target:
        for value in values:
            target.write(" ".join(f"{item:.12g}" for item in value) + "\n")


def numeric_time_directories(case_dir: Path) -> list[Path]:
    directories = []
    for path in case_dir.iterdir():
        if path.is_dir():
            try:
                float(path.name)
            except ValueError:
                continue
            directories.append(path)
    return sorted(directories, key=lambda item: float(item.name))


def choose_field(time_dir: Path, names: Sequence[str]) -> Optional[Path]:
    for name in names:
        candidate = time_dir / name
        if candidate.is_file():
            return candidate
    return None


def process_time(
    time_dir: Path,
    output_dir: Path,
    position_path: Path,
    cell_count: int,
    pressure_names: Sequence[str],
    velocity_names: Sequence[str],
) -> None:
    pressure = choose_field(time_dir, pressure_names)
    velocity = choose_field(time_dir, velocity_names)
    if pressure is None or velocity is None:
        missing = []
        if pressure is None:
            missing.append("pressure (tried: " + ", ".join(pressure_names) + ")")
        if velocity is None:
            missing.append("velocity (tried: " + ", ".join(velocity_names) + ")")
        raise PreprocessError(f"{time_dir}: missing " + "; ".join(missing))
    print(f"[format] {pressure}: {file_format(pressure)}")
    print(f"[format] {velocity}: {file_format(velocity)}")
    time_name = time_dir.name
    write_positions(output_dir / f"{time_name}_position", position_path, cell_count)
    write_field(output_dir / f"{time_name}_pressure", iter_field_values(pressure, 1, cell_count))
    write_field(output_dir / f"{time_name}_velocity", iter_field_values(velocity, 3, cell_count))


def has_cell_list(path: Path) -> bool:
    try:
        list_data_start(path)
    except PreprocessError:
        return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--time", nargs="*", help="specific time directories; default: all numeric times")
    parser.add_argument("--pressure", nargs="+", default=["p", "staticP"])
    parser.add_argument("--velocity", nargs="+", default=["U", "velocity"])
    parser.add_argument("--check-only", action="store_true", help="check files and counts without converting data")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        points, faces, owner, neighbour, cell_count, face_count = parse_mesh_counts(args.mesh_dir)
        times = numeric_time_directories(args.case_dir)
        if args.time:
            wanted = set(args.time)
            times = [path for path in times if path.name in wanted]
        if not times:
            raise PreprocessError(f"no numeric time directories found in {args.case_dir}")

        usable_times = []
        for time_dir in times:
            pressure = choose_field(time_dir, args.pressure)
            velocity = choose_field(time_dir, args.velocity)
            if pressure is None or velocity is None:
                continue
            print(f"[format] {pressure}: {file_format(pressure)}")
            print(f"[format] {velocity}: {file_format(velocity)}")
            if not has_cell_list(pressure) or not has_cell_list(velocity):
                print(f"[skip] {time_dir.name}: uniform field, no per-cell list")
                continue
            p_count, _ = list_data_start(pressure)
            u_count, _ = list_data_start(velocity)
            if p_count != cell_count or u_count != cell_count:
                raise PreprocessError(
                    f"{time_dir}: field count mismatch; mesh cells={cell_count}, p={p_count}, U={u_count}"
                )
            usable_times.append(time_dir)
        times = usable_times
        if not times:
            raise PreprocessError("no time directory contains nonuniform per-cell p and U fields")

        print(f"[mesh] cells={cell_count:,}, faces={face_count:,}")
        if args.check_only:
            print("[check] input files and counts are valid")
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = args.output_dir / ".ML_preprocess_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        position_path = process_geometry(points, faces, owner, neighbour, cell_count, face_count, temp_dir)
        for time_dir in times:
            process_time(time_dir, args.output_dir, position_path, cell_count, args.pressure, args.velocity)
        print(f"[done] output directory: {args.output_dir}")
        return 0
    except (OSError, PreprocessError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
