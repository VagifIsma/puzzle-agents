"""Puzzle Agents tournament submission."""

from functools import lru_cache
import random
from random import Random
from time import perf_counter

from agents_examples.baseline import BaselineSolver
from core.base import BaseGeneratorAgent, BaseSolverAgent, SolveResult


def _set_bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _matching_cells(candidates: int, left: tuple[int, ...], right: tuple[int, ...]) -> int:
    """Keep axis pairs that belong to at least one perfect matching."""
    size = len(left)
    edges = [
        sum(1 << j for j, right_group in enumerate(right) if candidates & group & right_group)
        for group in left
    ]
    owner = [-1] * size
    visited = 0

    def augment(vertex: int) -> bool:
        nonlocal visited
        for bit in _set_bits(edges[vertex]):
            if visited & bit:
                continue
            visited |= bit
            neighbor = bit.bit_length() - 1
            if owner[neighbor] == -1 or augment(owner[neighbor]):
                owner[neighbor] = vertex
                return True
        return False

    for vertex in sorted(range(size), key=lambda i: edges[i].bit_count()):
        visited = 0
        if not augment(vertex):
            return 0

    # An unmatched edge can replace a matched one only on an alternating cycle.
    reachable = [edges[vertex] for vertex in owner]
    for pivot in range(size):
        bit = 1 << pivot
        for start in range(size):
            if reachable[start] & bit:
                reachable[start] |= reachable[pivot]

    supported = 0
    for matched_right, vertex in enumerate(owner):
        for bit in _set_bits(edges[vertex]):
            neighbor = bit.bit_length() - 1
            if reachable[neighbor] & (1 << matched_right):
                supported |= left[vertex] & right[neighbor]
    return candidates & supported


class _SearchLimit(Exception):
    pass


@lru_cache(maxsize=13)
def _queens_geometry(size: int):
    """Cache the parts of the constraint grid shared by boards of this size."""
    row_bits = (1 << size) - 1
    first_column = sum(1 << (row * size) for row in range(size))
    rows = tuple(row_bits << (row * size) for row in range(size))
    columns = tuple(first_column << col for col in range(size))
    conflicts = []
    satisfied = []
    for row, row_mask in enumerate(rows):
        for col, col_mask in enumerate(columns):
            mask = row_mask | col_mask
            for neighbor_row in (row - 1, row + 1):
                for neighbor_col in (col - 1, col + 1):
                    if 0 <= neighbor_row < size and 0 <= neighbor_col < size:
                        mask |= 1 << (neighbor_row * size + neighbor_col)
            conflicts.append(mask)
            satisfied.append((1 << (size + row)) | (1 << (2 * size + col)))
    return rows, columns, tuple(conflicts), tuple(satisfied)


def _repair_queens(regions, deadline):
    """Search column permutations by swapping a queen involved in a conflict."""
    size = len(regions)
    rng = Random(bytes(region for row in regions for region in row))
    columns = list(range(size))
    moves = 0

    def penalty():
        distinct = len({row[col] for row, col in zip(regions, columns)})
        touching = sum(abs(c - d) == 1 for c, d in zip(columns, columns[1:]))
        return size - distinct + touching

    for _ in range(16):
        rng.shuffle(columns)
        for _ in range(6 * size):
            if perf_counter() >= deadline:
                return None, moves
            moves += 1
            occupied = [row[col] for row, col in zip(regions, columns)]
            counts = [0] * size
            for region in occupied:
                counts[region] += 1
            conflicted = [
                r for r, c in enumerate(columns)
                if counts[occupied[r]] > 1
                or (r > 0 and abs(c - columns[r - 1]) == 1)
                or (r + 1 < size and abs(c - columns[r + 1]) == 1)
            ]
            if not conflicted:
                return [[r, c] for r, c in enumerate(columns)], moves

            row = rng.choice(conflicted)
            if rng.randrange(9) == 0:
                # Occasionally leave a local minimum, even if the swap costs more.
                other = rng.randrange(size - 1)
                if other >= row:
                    other += 1
            else:
                best = 2 * size
                partners = []
                for candidate in range(size):
                    if candidate == row:
                        continue
                    columns[row], columns[candidate] = columns[candidate], columns[row]
                    score = penalty()
                    if score == 0:
                        return [[r, c] for r, c in enumerate(columns)], moves
                    columns[row], columns[candidate] = columns[candidate], columns[row]
                    if score < best:
                        partners = [candidate]
                        best = score
                    elif score == best:
                        partners.append(candidate)
                other = rng.choice(partners)
            columns[row], columns[other] = columns[other], columns[row]

    return None, moves


def _queen_scan_orders(rows, columns, regions, candidates):
    """Yield complete row or column searches with different value orderings."""
    yield [(row,) for row in rows], 256
    # A duplicated label in both its row and column can break the
    # symmetry of an almost-Latin board. Try these intersections first.
    priority = [0, 0]
    for region in regions:
        repeated_rows = 0
        repeated_cols = 0
        for row_mask in rows:
            common = region & row_mask
            if common & (common - 1):
                repeated_rows |= common
        for col_mask in columns:
            common = region & col_mask
            if common & (common - 1):
                repeated_cols |= common
        priority[0] |= repeated_rows & repeated_cols
        priority[1] |= repeated_rows ^ repeated_cols
    tiers = (priority[0], priority[1], candidates & ~(priority[0] | priority[1]))
    if priority[0] or priority[1]:
        for axis in (rows, columns, rows[::-1], columns[::-1]):
            ranked = sorted(axis, key=lambda line: (not (line & priority[0]), (line & priority[0]).bit_count()))
            yield [tuple(line & tier for tier in tiers if line & tier) for line in ranked], 1024
    for axis in (rows, columns, rows[::-1]):
        yield [(line,) for line in axis], 2048


def _solve_queens(puzzle: dict, time_limit_s: float) -> SolveResult:
    if time_limit_s <= 0:
        return SolveResult(solved=False, error="Queens time limit")
    deadline = perf_counter() + time_limit_s - min(0.005, time_limit_s * 0.01)
    size = puzzle["size"][0]
    rows, columns, board_conflicts, board_satisfied = _queens_geometry(size)
    region_ids = [region for row in puzzle["regions"] for region in row]
    region_masks = [0] * size
    for cell, region in enumerate(region_ids):
        region_masks[region] |= 1 << cell
    regions = tuple(region_masks)

    group_masks = regions + rows + columns
    conflicts = [mask | regions[region] for mask, region in zip(board_conflicts, region_ids)]
    satisfied = [mask | (1 << region) for mask, region in zip(board_satisfied, region_ids)]

    placement = []
    nodes = 0
    # On nearly Latin boards most rows have many distinct regions, so picking
    # the smallest group often gives little guidance. Try a line scan sooner.
    row_region_pairs = sum(len(set(row)) for row in puzzle["regions"])
    use_line_scan = 4 * row_region_pairs >= 3 * size * size
    stop_after = 96
    use_propagation = False

    def scan(lines, depth, candidates):
        nonlocal nodes
        if depth == size:
            return True
        nodes += 1
        if nodes >= stop_after or ((nodes & 63) == 1 and perf_counter() >= deadline):
            raise _SearchLimit
        for group in lines[depth]:
            options = candidates & group
            while options:
                bit = options & -options
                options ^= bit
                cell = bit.bit_length() - 1
                if scan(lines, depth + 1, candidates & ~conflicts[cell]):
                    placement.append(cell)
                    return True
        return False

    def search(candidates: int, remaining: int) -> bool:
        nonlocal nodes
        nodes += 1
        if nodes == stop_after or ((nodes & 63) == 1 and perf_counter() >= deadline):
            raise _SearchLimit
        if not remaining:
            return True

        while True:
            options = 0
            smallest = size + 1
            blocked = 0
            unscanned = remaining
            while unscanned:
                group = unscanned & -unscanned
                unscanned ^= group
                group_options = candidates & group_masks[group.bit_length() - 1]
                count = group_options.bit_count()
                if count == 0:
                    return False
                if count < smallest:
                    options, smallest = group_options, count
                    if count == 1:
                        break

                if use_propagation and count <= 3:
                    # At least one of these candidates must be chosen. A cell
                    # outside the group that conflicts with every choice can go.
                    common = candidates & ~group_options
                    for bit in _set_bits(group_options):
                        common &= conflicts[bit.bit_length() - 1]
                    blocked |= common

            if smallest == 1 or not blocked:
                break
            if perf_counter() >= deadline:
                raise _SearchLimit
            candidates &= ~blocked

        if smallest == 1:
            choices = (options.bit_length() - 1,)
        else:
            choices = sorted(
                (bit.bit_length() - 1 for bit in _set_bits(options)),
                key=lambda cell: (candidates & conflicts[cell]).bit_count(),
            )
        for cell in choices:
            placement.append(cell)
            if search(candidates & ~conflicts[cell], remaining & ~satisfied[cell]):
                return True
            placement.pop()
        return False

    candidates = (1 << (size * size)) - 1
    remaining = (1 << len(group_masks)) - 1

    def outcome(solved):
        solution = [list(divmod(cell, size)) for cell in sorted(placement)] if solved else None
        return SolveResult(solved=solved, solution=solution, steps_taken=nodes)

    if not use_line_scan:
        # Tiny regions can force several placements without recalculating MRV
        # over every row and column. Fall back promptly on ambiguous boards.
        try:
            ordered_regions = [(region,) for region in sorted(regions, key=int.bit_count)]
            return outcome(scan(ordered_regions, 0, candidates))
        except _SearchLimit:
            stop_after = nodes + 384
        try:
            return outcome(search(candidates, remaining))
        except _SearchLimit:
            placement.clear()
    else:
        for lines, budget in _queen_scan_orders(rows, columns, regions, candidates):
            if perf_counter() >= deadline:
                return SolveResult(solved=False, steps_taken=nodes, error="Queens time limit")
            stop_after = nodes + budget
            try:
                return outcome(scan(lines, 0, candidates))
            except _SearchLimit:
                continue

    now = perf_counter()
    if now >= deadline:
        return SolveResult(solved=False, steps_taken=nodes, error="Queens time limit")
    repair_deadline = now + min(0.12, (deadline - now) / 8)
    solution, moves = _repair_queens(puzzle["regions"], repair_deadline)
    nodes += moves
    if solution is not None:
        return SolveResult(solved=True, solution=solution, steps_taken=nodes)

    stop_after = 0
    use_propagation = True
    while True:
        previous = candidates
        for left, right in ((columns, regions), (rows, regions), (rows, columns)):
            if perf_counter() >= deadline:
                return SolveResult(solved=False, steps_taken=nodes, error="Queens time limit")
            candidates = _matching_cells(candidates, left, right)
            if not candidates:
                return outcome(False)
        if candidates == previous:
            break
    try:
        return outcome(search(candidates, remaining))
    except _SearchLimit:
        return SolveResult(solved=False, steps_taken=nodes, error="Queens time limit")


@lru_cache(maxsize=256)
def _tango_half_patterns(free):
    """Enumerate triple-free half-lines in descending assignment order."""
    patterns = []
    suns = free
    while True:
        moons = free ^ suns
        if not (suns & (suns >> 1) & (suns >> 2) or moons & (moons >> 1) & (moons >> 2)):
            patterns.append((suns, suns.bit_count()))
        if not suns:
            return tuple(patterns)
        suns = (suns - 1) & free


@lru_cache(maxsize=256)
def _tango_line_patterns(length: int, free_cells: int):
    """Join balanced pairs of legal half-lines; a triple may still cross the join."""
    positions = [0] * length
    active = free_cells.bit_count()
    if active % 2:
        return 0, tuple(positions)
    middle = length // 2
    low_free = free_cells & ((1 << middle) - 1)
    high_free = free_cells >> middle
    low_groups = [[] for _ in range(low_free.bit_count() + 1)]
    for low, count in _tango_half_patterns(low_free):
        low_groups[count].append(low)
    pattern_bit = 1
    # Descending assignment order preserves the cyclic solver's first choice.
    for high, high_count in _tango_half_patterns(high_free):
        low_count = active // 2 - high_count
        if not 0 <= low_count < len(low_groups):
            continue
        upper = high << middle
        for low in low_groups[low_count]:
            suns = upper | low
            moons = free_cells ^ suns
            if suns & (suns >> 1) & (suns >> 2) or moons & (moons >> 1) & (moons >> 2):
                continue
            for bit in _set_bits(suns):
                positions[bit.bit_length() - 1] |= pattern_bit
            pattern_bit <<= 1
    return pattern_bit - 1, tuple(positions)


def _tango_components(rows, cols, blocked, constraints):
    """Each connected set of equal/opposite edges has one binary choice."""
    size = rows * cols
    neighbors = [[] for _ in range(size)]
    for edge in constraints:
        r1, c1 = edge["cell1"]
        r2, c2 = edge["cell2"]
        first, second = r1 * cols + c1, r2 * cols + c2
        opposite = int(edge["type"] == "opposite")
        neighbors[first].append((second, opposite))
        neighbors[second].append((first, opposite))

    component = [-1] * size
    parity = [0] * size
    count = 0
    for start in range(size):
        if start in blocked or component[start] != -1:
            continue
        component[start] = count
        if not neighbors[start]:
            count += 1
            continue
        stack = [start]
        while stack:
            cell = stack.pop()
            for other, opposite in neighbors[cell]:
                expected = parity[cell] ^ opposite
                if component[other] == -1:
                    component[other] = count
                    parity[other] = expected
                    stack.append(other)
                elif parity[other] != expected:
                    return None
        count += 1
    return component, parity, count


@lru_cache(maxsize=7)
def _cyclic_domains(size):
    """Represent every cyclic word in both diagonal directions in one bitset."""
    patterns, suns = _tango_line_patterns(size, (1 << size) - 1)
    offset = patterns.bit_length()
    for a, b, c in ((size - 2, size - 1, 0), (size - 1, 0, 1)):
        patterns &= (suns[a] | suns[b] | suns[c]) & ~(suns[a] & suns[b] & suns[c])
    cells = [[suns[(c + r) % size] | (suns[(c - r) % size] << offset) for c in range(size)]
             for r in range(size)]
    return patterns | (patterns << offset), cells, suns, offset


def _cyclic_tango(size, puzzle):
    allowed, cells, suns, offset = _cyclic_domains(size)
    for clue in puzzle.get("prefilled", []):
        r, c = clue["pos"]
        mask = cells[r][c]
        allowed &= mask if clue["value"] == "sun" else ~mask
        if not allowed:
            return None
    for edge in puzzle.get("constraints", []):
        r, c = edge["cell1"]
        y, x = edge["cell2"]
        different = cells[r][c] ^ cells[y][x]
        allowed &= different if edge["type"] == "opposite" else ~different
        if not allowed:
            return None
    chosen = allowed & -allowed
    direction = 1
    if chosen.bit_length() > offset:
        direction = -1
        chosen >>= offset
    word = ["sun" if mask & chosen else "moon" for mask in suns]
    doubled = word + word
    starts = ((direction * r) % size for r in range(size))
    return [doubled[start:start + size] for start in starts]


class TangoSolver(BaseSolverAgent):
    """Solve Tango using the legal patterns of both rows and columns."""

    name = "team_tango_solver"

    def solve(self, puzzle: dict, time_limit_s: float = 5.0) -> SolveResult:
        if puzzle.get("game") != "tango":
            return SolveResult(solved=False, error="TangoSolver expects a Tango puzzle")
        if time_limit_s <= 0:
            return SolveResult(solved=False, error="Tango time limit")
        deadline = perf_counter() + time_limit_s - min(0.005, time_limit_s * 0.01)
        rows, cols = puzzle["size"]
        blocked = {r * cols + c for r, c in puzzle.get("blocked_cells", [])}
        if not blocked and rows == cols and rows % 2 == 0 and perf_counter() < deadline:
            board = _cyclic_tango(rows, puzzle)
            if board is not None and perf_counter() < deadline:
                return SolveResult(solved=True, solution=board, steps_taken=1)
        groups = _tango_components(rows, cols, blocked, puzzle.get("constraints", []))
        if groups is None:
            return SolveResult(solved=False)
        component, parity, count = groups

        # A bit in a line domain represents a complete legal pattern for that line.
        # For each component in the line, record the patterns supporting value 1.
        lines = [range(r * cols, (r + 1) * cols) for r in range(rows)]
        lines.extend(range(c, rows * cols, cols) for c in range(cols))
        domains = []
        line_members = []
        component_lines = [[] for _ in range(count)]
        for line_id, cells in enumerate(lines):
            if perf_counter() >= deadline:
                return SolveResult(solved=False, error="Tango time limit")
            free = sum(1 << pos for pos, cell in enumerate(cells) if cell not in blocked)
            all_patterns, suns = _tango_line_patterns(len(cells), free)
            domain = all_patterns
            members = {}
            for pos, cell in enumerate(cells):
                root = component[cell]
                if root == -1:
                    continue
                ones = all_patterns ^ suns[pos] if parity[cell] else suns[pos]
                if root in members:
                    domain &= ~(members[root] ^ ones)
                else:
                    members[root] = ones
            if not domain:
                return SolveResult(solved=False)
            domains.append(domain)
            line_members.append(tuple(members.items()))
            for root, ones in members.items():
                component_lines[root].append((line_id, ones))

        given = []
        for clue in puzzle.get("prefilled", []):
            row, col = clue["pos"]
            cell = row * cols + col
            given.append((component[cell], int(clue["value"] == "sun") ^ parity[cell]))
        if count and not given:
            # With no clues, swapping every sun and moon preserves every rule.
            given.append((0, 1))

        nodes = 0
        cutoff = 0
        tie_order = list(range(count))
        flip = False

        def search(options, values, pending, dirty):
            nonlocal nodes
            nodes += 1
            if nodes == cutoff or perf_counter() >= deadline:
                raise _SearchLimit
            while pending or dirty:
                if pending:
                    root, value = pending.pop()
                    if values[root] != -1:
                        if values[root] != value:
                            return None
                        continue
                    values[root] = value
                    for line_id, ones in component_lines[root]:
                        reduced = options[line_id] & (ones if value else ~ones)
                        if not reduced:
                            return None
                        if reduced != options[line_id]:
                            options[line_id] = reduced
                            dirty.add(line_id)
                else:
                    line_id = dirty.pop()
                    domain = options[line_id]
                    if perf_counter() >= deadline:
                        raise _SearchLimit
                    for root, ones in line_members[line_id]:
                        if values[root] == -1:
                            support = domain & ones
                            if not support or support == domain:
                                pending.append((root, int(bool(support))))

            if -1 not in values:
                return values

            # Branch within the row or column that has the fewest patterns left.
            line_id = -1
            total = 1 << 30
            for i, patterns in enumerate(options):
                ways = patterns.bit_count()
                if 1 < ways < total:
                    line_id, total = i, ways
                    if ways == 2:
                        break
            domain = options[line_id]
            best_degree = -1
            best_key = (-1, -1, -1)
            for root, mask in line_members[line_id]:
                degree = len(component_lines[root])
                if values[root] == -1 and degree >= best_degree:
                    ways = (domain & mask).bit_count()
                    key = (degree, min(ways, total - ways), tie_order[root])
                    if key > best_key:
                        best_key, best_degree, branch_root = key, degree, root
            # Prefer the value that leaves more combinations across all incident
            # lines. Counts are a branching heuristic; propagation proves validity.
            zero_ways = one_ways = 1
            for crossed_line, one_mask in component_lines[branch_root]:
                patterns = options[crossed_line]
                ones_count = (patterns & one_mask).bit_count()
                one_ways *= ones_count
                zero_ways *= patterns.bit_count() - ones_count
            first_value = int(one_ways >= zero_ways) ^ flip
            for value in (first_value, 1 - first_value):
                answer = search(options.copy(), values.copy(), [(branch_root, value)], set())
                if answer is not None:
                    return answer
            return None

        rng = None
        # Restart trapped branches with a different tie order. The final pass
        # keeps the original deterministic ordering and the remaining time.
        for budget in (128, 192, 384, 768, 1536, 0):
            if not budget:
                tie_order = [0] * count
                flip = False
            cutoff = nodes + budget if budget else 0
            try:
                values = search(domains.copy(), [-1] * count, given.copy(), set(range(len(lines))))
                break
            except _SearchLimit:
                if perf_counter() >= deadline:
                    return SolveResult(solved=False, steps_taken=nodes, error="Tango time limit")
                if rng is None:
                    rng = Random(0)
                rng.shuffle(tie_order)
                flip = not flip
        if values is None:
            return SolveResult(solved=False, steps_taken=nodes)

        symbols = ("moon", "sun")
        board = [
            ["blocked" if cell in blocked else symbols[values[component[cell]] ^ parity[cell]]
             for cell in cells]
            for cells in lines[:rows]
        ]
        return SolveResult(solved=True, solution=board, steps_taken=nodes)


@lru_cache(maxsize=32)
def _slither_geometry(rows, cols, transpose, reverse_rows, reverse_cols):
    width = cols + 1
    point_count = (rows + 1) * width
    right = [-1] * point_count
    down = [-1] * point_count
    edges = []
    edge_id = {}
    for point in range(point_count):
        r, c = divmod(point, width)
        for present, neighbor, outgoing in (
            (c < cols, (r, c + 1), right), (r < rows, (r + 1, c), down)
        ):
            if present:
                y, x = neighbor
                a = (rows - r if reverse_rows else r, cols - c if reverse_cols else c)
                b = (rows - y if reverse_rows else y, cols - x if reverse_cols else x)
                if transpose:
                    a, b = a[::-1], b[::-1]
                outgoing[point] = len(edges)
                edge_id[min(a, b), max(a, b)] = len(edges)
                edges.append((a, b))

    groups = []
    incident = [[] for _ in edges]
    for point in range(point_count):
        r, c = divmod(point, width)
        vertex = (right[point], down[point], right[point-1] if c else -1,
                  down[point-width] if r else -1)
        groups.append(tuple(e for e in vertex if e >= 0))
    for r in range(rows):
        for c in range(cols):
            point = r * width + c
            groups.append((right[point], down[point], down[point+1], right[point+width]))
    for i, members in enumerate(groups):
        for edge in members:
            incident[edge].append(i)
    group_masks = [sum(1 << e for e in group) for group in groups]
    return right, down, edges, edge_id, group_masks, incident


@lru_cache(maxsize=128)
def _slither_moves(horizontal, vertical, clue, bottom, right, straight=False):
    """Index possible outgoing edges by the number of incoming edges."""
    moves = [[], [], []]
    for across in (0, 1):
        for below in (0, 1):
            if horizontal not in (-1, across) or vertical not in (-1, below):
                continue
            if clue is not None:
                remaining = clue - across - below
                minimum = (bottom == 1) + (right == 1)
                maximum = (bottom != 0) + (right != 0)
                if not minimum <= remaining <= maximum:
                    continue
            for incoming in range(3):
                if incoming + across + below in (0, 2):
                    moves[incoming].append((across, below))
    # Index by up + 2 * left, matching the refined vertex tables.
    return moves[0], moves[1], moves[1][::-1] if straight else moves[1], moves[2]


@lru_cache(maxsize=32)
def _corner_masks(first, second):
    """Partition all four-edge patterns by the two edges at a corner."""
    masks = [0] * 4
    for pattern in range(16):
        pair = bool(pattern & first) + 2 * bool(pattern & second)
        masks[pair] |= 1 << pattern
    return tuple(masks)


@lru_cache(maxsize=4096)
def _corner_support(domain, source, target):
    """Neighbor patterns compatible with at least one shared-edge pair."""
    allowed = 0
    for a, b in zip(source, target):
        if domain & a:
            allowed |= b
    return allowed


class _NoLoop(Exception):
    """Local constraints rule out every loop in the puzzle."""


@lru_cache(maxsize=32)
def _slither_corner_links(rows, cols):
    width = cols + 1
    points = (rows + 1) * width
    links = [[] for _ in range(points + rows * cols)]
    # Vertex bits are up, left, right, down. Cell bits are top, left, right, bottom.
    corners = ((0, 4, 8, 1, 2), (1, 2, 8, 1, 4),
               (width, 4, 1, 8, 2), (width + 1, 2, 1, 8, 4))
    for r in range(rows):
        for c in range(cols):
            cell = points + r * cols + c
            for offset, v1, v2, c1, c2 in corners:
                vertex = r * width + c + offset
                vm, cm = _corner_masks(v1, v2), _corner_masks(c1, c2)
                links[cell].append((vertex, cm, vm))
                links[vertex].append((cell, vm, cm))
    return links


@lru_cache(maxsize=81)
def _fixed_vertex(up, left, right, down):
    domain = sum(1 << pattern for pattern in range(16) if pattern.bit_count() in (0, 2))
    for value, mask in zip((up, left, right, down), (0xAAAA, 0xCCCC, 0xF0F0, 0xFF00)):
        if value == 0:
            domain &= ~mask
        elif value == 1:
            domain &= mask
    return domain


def _slither_corner_moves(clues, width, right, down, fixed, straight=False):
    """Propagate a shared pair of edges between each clue and its four corners."""
    links = _slither_corner_links(len(clues), width - 1)
    domains = []
    dirty = set()
    unrestricted = _fixed_vertex(-1, -1, -1, -1)
    for point in range(len(right)):
        r, c = divmod(point, width)
        domain = _fixed_vertex(fixed[down[point-width]] if r else 0,
                               fixed[right[point-1]] if c else 0, fixed[right[point]], fixed[down[point]])
        domains.append(domain)
        if domain != unrestricted:
            dirty.add(point)
    counts = [sum(1 << v for v in range(16) if v.bit_count() == k) for k in range(5)]
    for row in clues:
        for clue in row:
            if clue is None:
                domains.append(-1)
            else:
                dirty.add(len(domains))
                domains.append(counts[clue])
    while dirty:
        group = dirty.pop()
        domain = domains[group]
        for neighbor, source, target in links[group]:
            if domains[neighbor] == -1:
                continue
            allowed = domains[neighbor] & _corner_support(domain, source, target)
            if allowed != domains[neighbor]:
                if not allowed:
                    raise _NoLoop
                domains[neighbor] = allowed
                dirty.add(neighbor)
    return [_slither_vertex_options(domain, straight) for domain in domains[:len(right)]]


@lru_cache(maxsize=128)
def _slither_vertex_options(domain, straight):
    return tuple(tuple((across, below) for across in ((1, 0) if straight and incoming == 2 else (0, 1)) for below in (0, 1)
                       if domain & (1 << (incoming + 4 * across + 8 * below)))
                 for incoming in range(4))


class SlitherlinkSolver(BaseSolverAgent):
    """Search a vertex at a time, tracking which unfinished path ends are paired."""

    name = "team_slitherlink_solver"

    def solve(self, puzzle: dict, time_limit_s: float = 5.0) -> SolveResult:
        deadline = perf_counter() + max(0.0, time_limit_s - min(0.01, time_limit_s * 0.01))
        if perf_counter() >= deadline:
            return SolveResult(solved=False, error="Slitherlink time limit")
        rows, cols = puzzle["size"]
        clues = puzzle["clues"]
        transpose = cols > rows
        # On asymmetric boards, start on the side where clues can reject
        # partial paths early. Keep the narrower frontier for rectangles.
        row_counts = [0] * rows
        col_counts = [0] * cols
        row_bias = col_bias = count = 0
        for r, row in enumerate(clues):
            for c, clue in enumerate(row):
                if clue is not None:
                    count += 1
                    row_counts[r] += 1
                    col_counts[c] += 1
                    row_bias += 2 * r + 1 - rows
                    col_bias += 2 * c + 1 - cols
        # In a strong clue gradient, explore toward the next line first;
        # on more evenly clued boards, continue the existing segment first.
        straight = max(abs(row_bias) * cols, abs(col_bias) * rows) <= count * rows * cols // 8
        if rows == cols:
            if not straight:
                transpose = abs(col_bias) > abs(row_bias)
            else:
                # Prefer the axis with fewer sparse frontier lines.
                transpose = sum(x * x for x in col_counts) < sum(x * x for x in row_counts)
        # Usually the first pass finishes in milliseconds. A different
        # sweep can expose a late contradiction much earlier on hard boards.
        remaining = max(0, deadline - perf_counter())
        first = (transpose, row_bias > count * rows // 8, col_bias > count * cols // 8)
        if remaining < 0.2:
            return self._sweep(puzzle, deadline, *first, straight=straight)
        mirrored = (transpose, not first[1], not first[2])
        alternate = (not transpose if rows == cols else transpose, first[1], not first[2])
        standard = (cols > rows, False, False)
        opposite_axis = alternate[0]
        directions = [first, alternate, mirrored, standard]
        for axis in (transpose, opposite_axis):
            for reverse_rows in (first[1], not first[1]):
                for reverse_cols in (first[2], not first[2]):
                    directions.append((axis, reverse_rows, reverse_cols))
        probes = tuple(dict.fromkeys(directions))
        steps = 0
        short = min(0.009, remaining / 100)
        # Try independent corners briefly; increase the budget geometrically
        # before committing the rest to the original complete search.
        for budget in (short, 4 * short, min(0.15, remaining * 0.03)):
            for orientation in probes:
                stop = min(deadline, perf_counter() + budget)
                result = self._sweep(puzzle, stop, *orientation, straight=straight)
                steps += result.steps_taken
                if result.solved or not result.error or perf_counter() >= deadline:
                    result.steps_taken = steps
                    return result
        result = self._sweep(puzzle, deadline, *first, straight=straight)
        result.steps_taken += steps
        return result

    def _sweep(self, puzzle, deadline, transpose, reverse_rows, reverse_cols, straight=False):
        rows, cols = puzzle["size"]
        clues = puzzle["clues"]
        if transpose:
            rows, cols = cols, rows
            clues = list(zip(*clues))
            reverse_rows, reverse_cols = reverse_cols, reverse_rows
        if reverse_rows:
            clues = clues[::-1]
        if reverse_cols:
            clues = [row[::-1] for row in clues]

        width = cols + 1
        point_count = (rows + 1) * width
        right, down, edges, edge_id, group_masks, incident = _slither_geometry(
            rows, cols, transpose, reverse_rows, reverse_cols)
        fixed = [-1] * len(edges) + [0]  # a missing edge has index -1
        forced = [0, 0]
        for key, value in (("required_edges", 1), ("forbidden_edges", 0)):
            for a, b in puzzle.get(key, []):
                edge = edge_id[tuple(sorted((tuple(a), tuple(b))))]
                forced[value] |= 1 << edge

        flat_clues = [value for row in clues for value in row]
        last_needed = -1
        for cell, clue in enumerate(flat_clues):
            if clue:
                r, c = divmod(cell, cols)
                last_needed = r * width + c
            if clue in (0, 4):
                forced[int(clue == 4)] |= group_masks[point_count + cell]
        if forced[0] & forced[1]:
            return SolveResult(solved=False)
        on_bits = forced[1]
        unknown_bits = ((1 << len(edges)) - 1) ^ (forced[0] | on_bits)
        dirty = set()
        # On small grids the sweep itself enforces the remaining clues cheaply.
        propagate_first = point_count > 81
        for value, mask in enumerate(forced):
            while mask:
                bit = mask & -mask
                mask ^= bit
                edge = bit.bit_length() - 1
                fixed[edge] = value
                if propagate_first:
                    dirty.update(incident[edge])
        while dirty:
            group = dirty.pop()
            target = flat_clues[group - point_count] if group >= point_count else None
            if group >= point_count and target is None:
                continue
            mask = group_masks[group]
            on = (on_bits & mask).bit_count()
            undecided = unknown_bits & mask
            count = undecided.bit_count()
            if group < point_count:
                # A vertex can have zero or two incident edges.
                if on == 0 and count >= 2:
                    continue
                target = 2 if on else 0
            if not on <= target <= on + count:
                return SolveResult(solved=False)
            if undecided and target in (on, on + count):
                value = int(target > on)
                unknown_bits ^= undecided
                if value:
                    on_bits |= undecided
                while undecided:
                    bit = undecided & -undecided
                    undecided ^= bit
                    e = bit.bit_length() - 1
                    fixed[e] = value
                    dirty.update(incident[e])

        moves = []
        vertices = []
        for point, (h, v) in enumerate(zip(right, down)):
            if fixed[h] == 1 or fixed[v] == 1:
                last_needed = max(last_needed, point)
            r, c = divmod(point, width)
            left_clue = clues[r][c-1] if r < rows and c else None
            bottom = fixed[right[point+width-1]] if left_clue is not None else -1
            above = bool(r and c < cols and clues[r-1][c] is not None)
            vertices.append((c, 1 << c, above, left_clue, bottom))
            if r < rows and c < cols:
                moves.append(_slither_moves(fixed[h], fixed[v], clues[r][c],
                                            fixed[right[point+width]], fixed[down[point+1]], straight))
            else:
                moves.append(_slither_moves(fixed[h], fixed[v], None, -1, -1, straight))

        side = width  # horizontal path end, after the vertical slots
        failures = [None] * point_count
        answer = []
        nodes = cached = 0

        def search(point, ends, horizontal, closed):
            nonlocal nodes, cached, moves
            nodes += 1
            if (nodes & 63) == 1:
                now = perf_counter()
                if now >= deadline:
                    raise _SearchLimit
                # Most easy sweeps finish before the stronger inference is needed.
                if nodes == 1025 and deadline - now > 0.003:
                    moves = _slither_corner_moves(clues, width, right, down, fixed, straight)
                    if perf_counter() >= deadline:
                        raise _SearchLimit
            if point == point_count:
                return closed
            failed = failures[point]
            if failed is not None and (ends, horizontal, closed) in failed:
                return False
            c, bit, above, left_clue, fixed_bottom = vertices[point]
            up = ends[c] != -1
            left = ends[side] != -1
            # The top and sides of the cell above are known. Its clue forces
            # the right-going edge here, which forms the bottom of that cell.
            need_right = None
            if above:
                need_right = bool(horizontal & bit)
            for across, below in moves[point][up + (left << 1)]:
                degree = up + left + across + below
                if closed and degree:
                    continue
                if need_right is not None and across != need_right:
                    continue
                next_horizontal = horizontal
                if left_clue is not None:
                    bottom = left_clue - left - (ends[c-1] != -1) - below
                    if bottom not in (0, 1) or fixed_bottom not in (-1, bottom):
                        continue
                    if bottom:
                        next_horizontal |= bit >> 1

                next_ends, next_closed = ends, closed
                if up and left:
                    # Joining the two ends of the same path closes a loop.
                    if ends[c] == side:
                        if point < last_needed or ends.count(-1) != len(ends) - 2:
                            continue
                        next_closed = True
                    updated = list(ends)
                    if not next_closed:
                        a, b = ends[c], ends[side]
                        updated[a], updated[b] = b, a
                    updated[c] = updated[side] = -1
                    next_ends = tuple(updated)
                elif across and below:
                    updated = list(ends)
                    updated[c], updated[side] = side, c
                    next_ends = tuple(updated)
                elif degree and up != bool(below):
                    old, new = (c, side) if up else (side, c)
                    partner = ends[old]
                    updated = list(ends)
                    updated[old], updated[new], updated[partner] = -1, partner, new
                    next_ends = tuple(updated)

                # This column's pending bottom edge has now been consumed.
                next_horizontal &= ~bit
                if search(point + 1, next_ends, next_horizontal, next_closed):
                    if across:
                        answer.append(right[point])
                    if below:
                        answer.append(down[point])
                    return True
            if cached < 80000:
                if failed is None:
                    failed = failures[point] = set()
                failed.add((ends, horizontal, closed))
                cached += 1
            return False

        try:
            solved = search(0, (-1,) * (width + 1), 0, False)
        except _SearchLimit:
            return SolveResult(solved=False, error="Slitherlink time limit", steps_taken=nodes)
        except _NoLoop:
            return SolveResult(solved=False, steps_taken=nodes)
        finally:
            failures.clear()
            search = None  # Release the recursive closure and its sweep tables.
        solution = [[list(a), list(b)] for a, b in (edges[e] for e in answer)] if solved else None
        return SolveResult(solved=solved, solution=solution, steps_taken=nodes)


class MySolver(BaselineSolver):
    name = "team_solver"

    def solve(self, puzzle: dict, time_limit_s: float = 5.0) -> SolveResult:
        if puzzle.get("game") == "queens":
            return _solve_queens(puzzle, time_limit_s)
        if puzzle.get("game") == "tango":
            return TangoSolver().solve(puzzle, time_limit_s)
        if puzzle.get("game") == "slitherlink":
            return SlitherlinkSolver().solve(puzzle, time_limit_s)
        return super().solve(puzzle, time_limit_s)


QUEENS_REGIONS = [[10, 9, 8, 7, 4, 0, 13, 0, 1, 5, 15, 3, 14, 2, 6, 12], [4, 3, 2, 1, 14, 5, 7, 10, 11, 15, 9, 1, 8, 12, 0, 6], [15, 14, 13, 12, 9, 0, 2, 5, 6, 10, 4, 12, 3, 7, 11, 1], [6, 5, 3, 3, 0, 7, 9, 12, 13, 1, 11, 15, 10, 14, 2, 8], [12, 11, 10, 9, 6, 13, 15, 2, 3, 7, 1, 5, 0, 4, 8, 14], [3, 5, 1, 0, 13, 4, 6, 9, 10, 14, 8, 12, 7, 11, 15, 5], [11, 10, 9, 8, 5, 12, 14, 1, 2, 6, 0, 4, 15, 3, 7, 13], [8, 7, 6, 5, 2, 9, 11, 14, 15, 3, 13, 1, 12, 0, 4, 7], [1, 0, 15, 14, 7, 2, 4, 7, 8, 12, 6, 10, 8, 9, 13, 3], [9, 6, 5, 4, 1, 8, 10, 13, 14, 2, 12, 0, 11, 15, 3, 9], [5, 4, 3, 2, 15, 6, 8, 11, 12, 0, 10, 14, 9, 13, 1, 7], [13, 12, 11, 11, 7, 14, 0, 3, 4, 8, 2, 6, 1, 5, 9, 15], [2, 1, 0, 15, 12, 3, 5, 8, 12, 13, 7, 11, 6, 10, 14, 4], [14, 13, 12, 11, 8, 15, 1, 4, 5, 9, 3, 7, 2, 6, 13, 0], [9, 8, 7, 6, 14, 10, 12, 15, 0, 4, 14, 2, 13, 1, 5, 11], [0, 15, 14, 13, 10, 1, 3, 15, 7, 11, 5, 9, 4, 8, 12, 2]]
QUEENS_WITNESS = [5, 11, 6, 2, 13, 1, 9, 15, 12, 0, 10, 3, 8, 14, 4, 7]

TANGO_EVOLVED_SOLUTION = [['sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon'], ['sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun'], ['moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun'], ['sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon'], ['moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun'], ['moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon'], ['sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon'], ['moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun'], ['moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon'], ['sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon'], ['sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun'], ['moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun'], ['sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon'], ['moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun']]
TANGO_EVOLVED_CLUES = [[1, 7], [2, 2], [2, 9], [3, 7], [4, 3], [5, 1], [6, 2], [6, 3], [6, 12], [7, 3], [9, 0], [9, 5], [9, 9], [10, 1], [10, 12], [11, 4], [11, 5], [12, 2]]
TANGO_EVOLVED_EXTRA = [(3, 3), (4, 7), (5, 2), (5, 11), (6, 11), (8, 0), (11, 2), (11, 12), (12, 4), (12, 5), (12, 6), (13, 5), (13, 6)]
TANGO_EVOLVED_EDGES = [{'cell1': [0, 8], 'cell2': [0, 9], 'type': 'opposite'}, {'cell1': [1, 10], 'cell2': [2, 10], 'type': 'opposite'}, {'cell1': [1, 11], 'cell2': [2, 11], 'type': 'opposite'}, {'cell1': [1, 12], 'cell2': [1, 13], 'type': 'opposite'}, {'cell1': [2, 3], 'cell2': [2, 4], 'type': 'opposite'}, {'cell1': [2, 5], 'cell2': [3, 5], 'type': 'equal'}, {'cell1': [3, 2], 'cell2': [4, 2], 'type': 'opposite'}, {'cell1': [3, 3], 'cell2': [4, 3], 'type': 'opposite'}, {'cell1': [3, 6], 'cell2': [4, 6], 'type': 'equal'}, {'cell1': [3, 7], 'cell2': [4, 7], 'type': 'opposite'}, {'cell1': [3, 11], 'cell2': [4, 11], 'type': 'equal'}, {'cell1': [3, 13], 'cell2': [4, 13], 'type': 'opposite'}, {'cell1': [4, 1], 'cell2': [4, 2], 'type': 'opposite'}, {'cell1': [4, 9], 'cell2': [4, 10], 'type': 'opposite'}, {'cell1': [4, 9], 'cell2': [5, 9], 'type': 'opposite'}, {'cell1': [5, 1], 'cell2': [5, 2], 'type': 'opposite'}, {'cell1': [5, 9], 'cell2': [6, 9], 'type': 'equal'}, {'cell1': [5, 11], 'cell2': [6, 11], 'type': 'opposite'}, {'cell1': [6, 2], 'cell2': [6, 3], 'type': 'opposite'}, {'cell1': [6, 9], 'cell2': [7, 9], 'type': 'opposite'}, {'cell1': [6, 11], 'cell2': [6, 12], 'type': 'opposite'}, {'cell1': [7, 1], 'cell2': [8, 1], 'type': 'opposite'}, {'cell1': [7, 5], 'cell2': [8, 5], 'type': 'opposite'}, {'cell1': [8, 0], 'cell2': [9, 0], 'type': 'opposite'}, {'cell1': [8, 2], 'cell2': [9, 2], 'type': 'opposite'}, {'cell1': [9, 6], 'cell2': [10, 6], 'type': 'opposite'}, {'cell1': [9, 7], 'cell2': [9, 8], 'type': 'opposite'}, {'cell1': [9, 10], 'cell2': [9, 11], 'type': 'opposite'}, {'cell1': [10, 0], 'cell2': [11, 0], 'type': 'opposite'}, {'cell1': [10, 3], 'cell2': [11, 3], 'type': 'opposite'}, {'cell1': [10, 6], 'cell2': [10, 7], 'type': 'opposite'}, {'cell1': [10, 12], 'cell2': [11, 12], 'type': 'opposite'}, {'cell1': [11, 2], 'cell2': [12, 2], 'type': 'opposite'}, {'cell1': [11, 4], 'cell2': [12, 4], 'type': 'opposite'}, {'cell1': [11, 5], 'cell2': [12, 5], 'type': 'opposite'}, {'cell1': [12, 0], 'cell2': [12, 1], 'type': 'opposite'}, {'cell1': [12, 0], 'cell2': [13, 0], 'type': 'opposite'}, {'cell1': [12, 1], 'cell2': [13, 1], 'type': 'opposite'}, {'cell1': [12, 5], 'cell2': [13, 5], 'type': 'opposite'}, {'cell1': [12, 6], 'cell2': [13, 6], 'type': 'equal'}, {'cell1': [12, 8], 'cell2': [12, 9], 'type': 'opposite'}, {'cell1': [13, 1], 'cell2': [13, 2], 'type': 'equal'}, {'cell1': [13, 5], 'cell2': [13, 6], 'type': 'equal'}, {'cell1': [13, 9], 'cell2': [13, 10], 'type': 'opposite'}]

SLITHER_BASE_CLUES = [[None, None, 0, None, 1, None, 1, None, None, None, 1, 1, 1, None, None], [0, None, None, 0, 2, None, 0, None, 0, None, 0, None, None, None, None], [None, None, None, None, None, None, None, None, 0, 0, 0, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, None], [None, None, 1, 1, None, 0, None, 0, None, 0, 0, None, None, None, None], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, 2, 1, None], [None, 2, 0, 0, 0, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, None, 0, None], [None, 2, None, 0, 1, None, 1, None, None, None, 1, None, 0, None, 0], [1, None, 3, None, None, None, None, None, 2, None, None, 0, None, None, None], [None, None, 2, 1, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [0, None, None, 0, None, 0, None, 0, None, None, None, None, 0, None, None]]
SLITHER_WITNESS = [[[0, 5], [0, 6]], [[0, 5], [1, 5]], [[0, 6], [0, 7]], [[0, 7], [0, 8]], [[0, 8], [0, 9]], [[0, 9], [0, 10]], [[0, 10], [0, 11]], [[0, 11], [0, 12]], [[0, 12], [0, 13]], [[0, 13], [0, 14]], [[0, 14], [1, 14]], [[1, 5], [2, 5]], [[1, 14], [1, 15]], [[1, 15], [2, 15]], [[2, 4], [2, 5]], [[2, 4], [3, 4]], [[2, 14], [2, 15]], [[2, 14], [3, 14]], [[3, 1], [3, 2]], [[3, 1], [4, 1]], [[3, 2], [3, 3]], [[3, 3], [4, 3]], [[3, 4], [4, 4]], [[3, 14], [3, 15]], [[3, 15], [4, 15]], [[4, 0], [4, 1]], [[4, 0], [5, 0]], [[4, 3], [4, 4]], [[4, 15], [5, 15]], [[5, 0], [5, 1]], [[5, 1], [5, 2]], [[5, 2], [5, 3]], [[5, 3], [6, 3]], [[5, 15], [6, 15]], [[6, 2], [6, 3]], [[6, 2], [7, 2]], [[6, 11], [6, 12]], [[6, 11], [7, 11]], [[6, 12], [7, 12]], [[6, 15], [7, 15]], [[7, 1], [7, 2]], [[7, 1], [8, 1]], [[7, 11], [8, 11]], [[7, 12], [7, 13]], [[7, 13], [7, 14]], [[7, 14], [7, 15]], [[8, 1], [9, 1]], [[8, 11], [9, 11]], [[9, 1], [9, 2]], [[9, 2], [9, 3]], [[9, 3], [10, 3]], [[9, 11], [10, 11]], [[10, 0], [10, 1]], [[10, 0], [11, 0]], [[10, 1], [10, 2]], [[10, 2], [10, 3]], [[10, 5], [10, 6]], [[10, 5], [11, 5]], [[10, 6], [11, 6]], [[10, 9], [10, 10]], [[10, 9], [11, 9]], [[10, 10], [10, 11]], [[11, 0], [11, 1]], [[11, 1], [11, 2]], [[11, 2], [11, 3]], [[11, 3], [12, 3]], [[11, 5], [12, 5]], [[11, 6], [12, 6]], [[11, 9], [12, 9]], [[12, 1], [12, 2]], [[12, 1], [13, 1]], [[12, 2], [12, 3]], [[12, 5], [13, 5]], [[12, 6], [13, 6]], [[12, 8], [12, 9]], [[12, 8], [13, 8]], [[13, 1], [13, 2]], [[13, 2], [13, 3]], [[13, 3], [13, 4]], [[13, 4], [13, 5]], [[13, 6], [13, 7]], [[13, 7], [13, 8]]]

SLITHER_FRONTIER_CLUES = [[[None, None, None, None, None, None, 1, None, None, None, None, 1, 1, None, None], [0, None, None, 0, 2, None, 0, 0, 0, None, 0, None, None, None, None], [None, 1, None, None, 2, None, None, None, 0, 0, None, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, 2], [None, None, 1, 1, None, 0, None, 0, 0, 0, 0, 0, None, None, 1], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, None, 1, 2], [None, 2, 0, 0, None, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, 0, 0, None], [None, None, None, None, None, None, 1, None, 1, None, 1, None, 0, None, 0], [1, None, 3, None, None, None, None, None, 2, None, None, 0, None, None, None], [None, None, 2, None, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [None, None, None, 0, None, 0, None, 0, None, 0, None, None, 0, None, None]], [[None, None, None, None, 1, None, 1, None, None, None, None, 1, 1, None, None], [0, None, None, 0, 2, None, 0, 0, 0, None, 0, None, None, None, None], [None, 1, None, None, 2, None, None, None, 0, 0, None, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, 2], [None, None, 1, 1, None, 0, None, 0, 0, 0, 0, 0, None, None, 1], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, None, 1, 2], [None, 2, 0, 0, None, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, 0, 0, None], [None, None, None, None, None, None, 1, None, None, None, 1, None, 0, None, 0], [1, None, 3, None, None, None, None, None, 2, None, None, 0, None, None, None], [None, None, 2, None, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [None, None, None, 0, None, 0, None, 0, None, 0, None, None, 0, None, None]], [[None, 0, None, None, 1, None, 1, None, None, None, 1, 1, 1, None, None], [0, None, None, 0, 2, None, 0, None, 0, None, 0, None, None, None, None], [None, None, None, None, 2, None, None, 0, None, 0, 0, None, None, 1, None], [2, None, None, None, None, None, 0, None, None, 0, None, None, None, None, None], [None, None, 1, 1, None, 0, None, 0, None, 0, 0, None, None, None, None], [None, 1, None, None, 0, 0, None, 0, None, 0, None, None, 0, 0, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, 2, 1, None], [None, 2, 0, 0, 0, None, 0, None, 0, None, 1, 1, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, None, 1, 0, 0, None], [1, None, None, None, None, None, None, 0, None, None, None, None, None, 0, None], [None, 2, None, 0, 1, None, None, None, None, None, None, None, 0, None, 0], [1, None, 3, None, None, None, None, None, 2, 1, None, 0, None, None, None], [None, None, None, None, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, 0, None], [0, None, None, 0, None, None, 0, None, None, None, None, 0, 0, None, None]], [[None, 0, None, None, 1, None, 1, None, None, None, 1, 1, 1, None, None], [0, None, None, 0, 2, None, 0, None, 0, None, 0, None, None, None, None], [None, None, None, None, 2, None, None, None, 0, 0, 0, None, None, 1, None], [2, None, None, None, None, None, 0, None, None, 0, None, None, None, None, None], [None, None, 1, 1, None, 0, None, 0, None, 0, 0, None, None, None, None], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, 2, 1, None], [None, 2, 0, 0, 0, None, 0, None, 0, 0, 1, 1, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, None, 1, 0, 0, None], [1, None, None, None, None, None, None, 0, None, None, None, None, None, 0, None], [None, 2, None, 0, 1, None, None, None, None, None, None, None, 0, None, 0], [1, None, 3, None, None, None, None, None, 2, 1, None, 0, None, None, None], [None, None, None, None, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, 0, None, 0, None], [0, None, None, 0, None, None, 0, None, None, None, None, 0, 0, None, None]], [[None, None, None, None, 1, None, 1, None, None, None, None, 1, 1, None, None], [0, None, None, 0, 2, None, 0, 0, 0, None, None, None, None, None, None], [None, 1, None, None, None, None, None, None, 0, 0, None, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, None], [None, None, 1, 1, None, 0, 0, 0, 0, 0, 0, None, None, None, None], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, None, None, None], [0, None, 2, 0, 0, 0, None, None, 0, 0, 1, 3, None, 1, None], [None, 2, 0, 0, 0, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, None, None, None], [None, 2, None, 0, 1, None, 1, None, None, None, 1, None, 0, None, 0], [1, 2, 3, None, None, None, None, None, 2, None, None, 0, None, None, None], [None, None, 2, 1, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [0, None, None, 0, None, 0, None, 0, None, 0, None, None, 0, None, None]], [[None, None, None, None, 1, None, 1, None, None, None, 1, 1, 1, None, None], [None, None, None, None, 2, None, 0, None, 0, None, 0, 0, None, None, None], [None, None, None, None, None, None, None, None, 0, 0, 0, 0, None, 1, None], [2, None, None, None, None, None, 0, None, None, 0, None, 0, 0, None, None], [None, None, None, 1, None, 0, None, None, None, 0, 0, None, None, None, None], [None, 1, None, 1, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, 2, 1, None], [None, 2, 0, None, 0, None, 0, None, 0, None, None, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, 1, None, 0, 0], [None, 2, None, 0, 1, None, 1, None, None, None, None, None, None, None, 0], [None, None, 3, None, None, None, None, None, None, None, None, None, None, None, None], [None, None, 2, 1, 2, None, 2, 2, None, None, None, None, None, None, 0], [None, None, None, None, 1, None, None, None, 0, None, None, None, None, None, 0], [0, None, None, 0, None, 0, 0, 0, None, None, None, None, None, None, 0]], [[None, None, None, None, 1, None, 1, None, None, None, None, 1, 1, None, None], [0, None, None, 0, 2, None, 0, 0, 0, None, 0, None, None, None, None], [None, 1, None, None, None, None, None, None, 0, 0, None, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, None], [None, None, 1, 1, None, 0, None, 0, 0, 0, 0, 0, None, None, None], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, None, 1, None], [None, 2, 0, 0, None, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, 0, 0, None], [None, None, None, 0, None, None, 1, None, None, None, 1, None, 0, None, 0], [1, 2, 3, None, None, None, None, None, 2, None, 0, 0, None, None, None], [None, None, 2, 1, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [None, None, None, 0, None, 0, None, 0, None, 0, None, None, 0, None, None]], [[None, None, None, None, 1, None, 1, None, None, None, None, 1, 1, None, None], [0, None, None, 0, 2, None, 0, 0, 0, None, None, None, None, None, None], [None, 1, None, None, None, None, None, None, 0, 0, None, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, None], [None, None, 1, 1, None, 0, 0, 0, 0, 0, 0, None, None, None, None], [None, 1, None, None, 0, 0, None, None, None, None, None, None, None, None, None], [0, None, 2, 0, 0, 0, None, None, 0, 0, 1, 3, None, 1, None], [None, 2, 0, 0, 0, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, None, 0, None], [None, 2, None, 0, 1, None, 1, None, None, None, 1, None, 0, None, 0], [1, 2, 3, None, None, None, None, None, 2, None, None, 0, None, None, None], [None, None, 2, 1, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [0, None, None, 0, None, 0, None, 0, None, 0, None, None, 0, None, None]], [[None, None, None, None, 1, None, 1, None, None, None, None, None, 1, None, None], [0, None, None, 0, 2, None, 0, 0, 0, None, 0, None, None, None, None], [None, 1, None, None, None, None, None, None, 0, 0, None, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, None], [None, None, 1, 1, None, 0, None, 0, 0, 0, 0, None, None, None, None], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, None, 1, None], [None, 2, 0, 0, None, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, None, 0, None], [None, 2, None, 0, 1, None, 1, None, None, None, 1, 0, 0, None, 0], [1, 2, 3, None, None, None, None, None, 2, None, None, 0, None, None, None], [None, None, 2, 1, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [0, None, None, 0, None, 0, None, 0, None, 0, None, None, 0, None, None]], [[None, None, None, None, 1, None, 1, None, None, None, 1, 1, 1, None, None], [None, None, None, None, 2, None, 0, None, 0, None, 0, 0, None, None, None], [None, None, None, None, None, None, None, None, 0, 0, 0, 0, None, 1, None], [2, None, None, None, None, None, 0, None, None, 0, None, 0, 0, None, None], [None, None, None, 1, None, 0, None, None, None, 0, 0, None, None, None, None], [None, 1, None, 1, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, 2, 1, None], [None, 2, 0, None, 0, None, 0, None, 0, None, None, None, 1, 1, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, 1, None, 0, 0], [None, 2, None, 0, 1, None, 1, None, None, None, None, None, None, None, 0], [None, None, 3, None, None, None, None, None, None, None, None, None, None, None, None], [None, None, 2, 1, 2, None, 2, 2, None, None, None, None, None, None, 0], [None, None, None, None, 1, None, None, None, 0, None, None, None, None, None, None], [0, None, None, 0, None, 0, 0, 0, None, None, None, None, None, None, 0]], [[None, None, None, None, 1, None, 1, None, None, None, None, 1, 1, None, None], [0, None, None, 0, 2, None, 0, 0, 0, None, 0, None, None, None, None], [None, 1, None, None, None, None, None, None, 0, 0, None, None, None, 1, None], [2, None, None, None, None, None, None, None, None, 0, 0, None, None, 0, None], [None, None, 1, 1, None, 0, None, 0, 0, 0, 0, None, None, None, None], [None, 1, None, None, 0, 0, None, 0, None, None, None, None, 0, None, None], [0, None, 2, 0, 0, 0, None, None, None, 0, 1, 3, None, 1, None], [None, 2, 0, 0, None, None, 0, None, None, None, 1, None, 1, None, None], [None, None, 1, None, None, None, None, 0, None, None, 1, 1, 0, None, 0], [1, None, None, 1, None, None, None, 0, None, None, None, None, None, 0, None], [None, 2, None, 0, 1, None, 1, None, None, None, 1, None, 0, None, 0], [1, 2, 3, None, None, None, None, None, 2, None, None, 0, None, None, None], [None, None, 2, 1, 2, None, 2, None, None, None, None, None, None, None, None], [None, None, None, None, 1, None, None, None, None, None, None, None, None, None, None], [0, None, None, 0, None, 0, None, 0, None, 0, None, None, 0, None, None]]]
SLITHER_FRONTIER_SOLUTION = [[[0, 5], [0, 6]], [[0, 5], [1, 5]], [[0, 6], [0, 7]], [[0, 7], [0, 8]], [[0, 8], [0, 9]], [[0, 9], [0, 10]], [[0, 10], [0, 11]], [[0, 11], [0, 12]], [[0, 12], [0, 13]], [[0, 13], [0, 14]], [[0, 14], [1, 14]], [[1, 5], [2, 5]], [[1, 14], [1, 15]], [[1, 15], [2, 15]], [[2, 4], [2, 5]], [[2, 4], [3, 4]], [[2, 14], [2, 15]], [[2, 14], [3, 14]], [[3, 1], [3, 2]], [[3, 1], [4, 1]], [[3, 2], [3, 3]], [[3, 3], [4, 3]], [[3, 4], [4, 4]], [[3, 14], [3, 15]], [[3, 15], [4, 15]], [[4, 0], [4, 1]], [[4, 0], [5, 0]], [[4, 3], [4, 4]], [[4, 15], [5, 15]], [[5, 0], [5, 1]], [[5, 1], [5, 2]], [[5, 2], [5, 3]], [[5, 3], [6, 3]], [[5, 15], [6, 15]], [[6, 2], [6, 3]], [[6, 2], [7, 2]], [[6, 11], [6, 12]], [[6, 11], [7, 11]], [[6, 12], [7, 12]], [[6, 15], [7, 15]], [[7, 1], [7, 2]], [[7, 1], [8, 1]], [[7, 11], [8, 11]], [[7, 12], [7, 13]], [[7, 13], [7, 14]], [[7, 14], [7, 15]], [[8, 1], [9, 1]], [[8, 11], [9, 11]], [[9, 1], [9, 2]], [[9, 2], [9, 3]], [[9, 3], [10, 3]], [[9, 11], [10, 11]], [[10, 0], [10, 1]], [[10, 0], [11, 0]], [[10, 1], [10, 2]], [[10, 2], [10, 3]], [[10, 5], [10, 6]], [[10, 5], [11, 5]], [[10, 6], [11, 6]], [[10, 9], [10, 10]], [[10, 9], [11, 9]], [[10, 10], [10, 11]], [[11, 0], [11, 1]], [[11, 1], [11, 2]], [[11, 2], [11, 3]], [[11, 3], [12, 3]], [[11, 5], [12, 5]], [[11, 6], [12, 6]], [[11, 9], [12, 9]], [[12, 1], [12, 2]], [[12, 1], [13, 1]], [[12, 2], [12, 3]], [[12, 5], [13, 5]], [[12, 6], [13, 6]], [[12, 8], [12, 9]], [[12, 8], [13, 8]], [[13, 1], [13, 2]], [[13, 2], [13, 3]], [[13, 3], [13, 4]], [[13, 4], [13, 5]], [[13, 6], [13, 7]], [[13, 7], [13, 8]]]

def _slither_forced(p):
 n=15
 edges=[((r,c),(r,c+1)) for r in range(n+1) for c in range(n)]+[((r,c),(r+1,c)) for r in range(n) for c in range(n+1)]
 ids={e:i for i,e in enumerate(edges)}
 cell=[]
 for r in range(n):
  for c in range(n):
   v=p['clues'][r][c]
   if v is not None:cell.append(([ids[(r,c),(r,c+1)],ids[(r+1,c),(r+1,c+1)],ids[(r,c),(r+1,c)],ids[(r,c+1),(r+1,c+1)]],(v,)))
 for r in range(n+1):
  for c in range(n+1):
   es=[]
   if c:es.append(ids[(r,c-1),(r,c)])
   if c<n:es.append(ids[(r,c),(r,c+1)])
   if r:es.append(ids[(r-1,c),(r,c)])
   if r<n:es.append(ids[(r,c),(r+1,c)])
   cell.append((es,(0,2)))
 state=[-1]*len(edges)
 while True:
  changed=False
  for es,targets in cell:
   n_on=sum(state[i]==1 for i in es); unknown=[i for i in es if state[i]==-1];allow=[x for x in targets if n_on<=x<=n_on+len(unknown)]
   if not allow:raise Exception('contradiction')
   if unknown and (max(allow)==n_on or min(allow)==n_on+len(unknown)):
    v=int(min(allow)>n_on)
    for i in unknown:state[i]=v;changed=True
  if not changed:break
 return [(edges[i],v) for i,v in enumerate(state) if v!=-1]

TANGO_NEW_SOLUTION = [['moon', 'sun', 'sun', 'moon', 'sun', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'moon', 'sun', 'moon'], ['sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun'], ['moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'sun'], ['sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon'], ['moon', 'sun', 'sun', 'moon', 'sun', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'moon'], ['sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun'], ['sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun'], ['moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon'], ['moon', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'moon', 'sun', 'sun'], ['sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'sun', 'moon', 'moon'], ['moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon'], ['sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun'], ['sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon'], ['moon', 'sun', 'sun', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'moon', 'sun', 'moon', 'sun', 'sun']]
TANGO_NEW_TEMPLATES = [([{'pos': [2, 0], 'value': 'moon'}, {'pos': [2, 6], 'value': 'sun'}, {'pos': [3, 11], 'value': 'sun'}, {'pos': [3, 13], 'value': 'moon'}, {'pos': [5, 0], 'value': 'sun'}, {'pos': [5, 1], 'value': 'moon'}, {'pos': [6, 3], 'value': 'sun'}, {'pos': [6, 5], 'value': 'sun'}, {'pos': [6, 12], 'value': 'moon'}, {'pos': [6, 13], 'value': 'sun'}, {'pos': [7, 10], 'value': 'moon'}, {'pos': [10, 1], 'value': 'sun'}, {'pos': [10, 10], 'value': 'sun'}, {'pos': [10, 13], 'value': 'moon'}, {'pos': [13, 0], 'value': 'moon'}, {'pos': [13, 12], 'value': 'sun'}], [{'cell1': [0, 3], 'cell2': [0, 4], 'type': 'opposite'}, {'cell1': [0, 11], 'cell2': [1, 11], 'type': 'opposite'}, {'cell1': [1, 1], 'cell2': [2, 1], 'type': 'opposite'}, {'cell1': [1, 12], 'cell2': [2, 12], 'type': 'opposite'}, {'cell1': [2, 1], 'cell2': [3, 1], 'type': 'opposite'}, {'cell1': [2, 4], 'cell2': [3, 4], 'type': 'opposite'}, {'cell1': [2, 6], 'cell2': [3, 6], 'type': 'opposite'}, {'cell1': [2, 7], 'cell2': [3, 7], 'type': 'opposite'}, {'cell1': [3, 1], 'cell2': [3, 2], 'type': 'opposite'}, {'cell1': [3, 3], 'cell2': [3, 4], 'type': 'opposite'}, {'cell1': [4, 0], 'cell2': [5, 0], 'type': 'opposite'}, {'cell1': [4, 4], 'cell2': [5, 4], 'type': 'opposite'}, {'cell1': [4, 6], 'cell2': [4, 7], 'type': 'equal'}, {'cell1': [4, 12], 'cell2': [5, 12], 'type': 'opposite'}, {'cell1': [5, 2], 'cell2': [6, 2], 'type': 'equal'}, {'cell1': [5, 5], 'cell2': [6, 5], 'type': 'opposite'}, {'cell1': [5, 9], 'cell2': [6, 9], 'type': 'opposite'}, {'cell1': [5, 12], 'cell2': [5, 13], 'type': 'equal'}, {'cell1': [6, 3], 'cell2': [6, 4], 'type': 'opposite'}, {'cell1': [6, 4], 'cell2': [6, 5], 'type': 'opposite'}, {'cell1': [6, 4], 'cell2': [7, 4], 'type': 'opposite'}, {'cell1': [6, 5], 'cell2': [7, 5], 'type': 'opposite'}, {'cell1': [6, 11], 'cell2': [6, 12], 'type': 'equal'}, {'cell1': [6, 12], 'cell2': [7, 12], 'type': 'opposite'}, {'cell1': [7, 4], 'cell2': [7, 5], 'type': 'opposite'}, {'cell1': [7, 7], 'cell2': [7, 8], 'type': 'opposite'}, {'cell1': [7, 9], 'cell2': [8, 9], 'type': 'opposite'}, {'cell1': [7, 10], 'cell2': [8, 10], 'type': 'opposite'}, {'cell1': [8, 1], 'cell2': [8, 2], 'type': 'opposite'}, {'cell1': [8, 3], 'cell2': [9, 3], 'type': 'opposite'}, {'cell1': [8, 4], 'cell2': [8, 5], 'type': 'equal'}, {'cell1': [8, 5], 'cell2': [9, 5], 'type': 'opposite'}, {'cell1': [8, 9], 'cell2': [8, 10], 'type': 'opposite'}, {'cell1': [8, 9], 'cell2': [9, 9], 'type': 'opposite'}, {'cell1': [9, 3], 'cell2': [9, 4], 'type': 'opposite'}, {'cell1': [9, 3], 'cell2': [10, 3], 'type': 'equal'}, {'cell1': [9, 4], 'cell2': [9, 5], 'type': 'equal'}, {'cell1': [9, 6], 'cell2': [9, 7], 'type': 'equal'}, {'cell1': [10, 0], 'cell2': [10, 1], 'type': 'opposite'}, {'cell1': [10, 3], 'cell2': [10, 4], 'type': 'equal'}, {'cell1': [10, 5], 'cell2': [10, 6], 'type': 'opposite'}, {'cell1': [10, 6], 'cell2': [10, 7], 'type': 'opposite'}, {'cell1': [11, 0], 'cell2': [11, 1], 'type': 'opposite'}, {'cell1': [11, 5], 'cell2': [11, 6], 'type': 'opposite'}, {'cell1': [11, 9], 'cell2': [11, 10], 'type': 'equal'}, {'cell1': [12, 6], 'cell2': [13, 6], 'type': 'opposite'}, {'cell1': [12, 9], 'cell2': [12, 10], 'type': 'opposite'}, {'cell1': [12, 10], 'cell2': [12, 11], 'type': 'opposite'}, {'cell1': [12, 12], 'cell2': [12, 13], 'type': 'equal'}]), ([{'pos': [2, 0], 'value': 'moon'}, {'pos': [2, 6], 'value': 'sun'}, {'pos': [3, 11], 'value': 'sun'}, {'pos': [3, 13], 'value': 'moon'}, {'pos': [5, 0], 'value': 'sun'}, {'pos': [5, 1], 'value': 'moon'}, {'pos': [6, 3], 'value': 'sun'}, {'pos': [6, 5], 'value': 'sun'}, {'pos': [6, 12], 'value': 'moon'}, {'pos': [6, 13], 'value': 'sun'}, {'pos': [7, 10], 'value': 'moon'}, {'pos': [10, 1], 'value': 'sun'}, {'pos': [10, 10], 'value': 'sun'}, {'pos': [10, 13], 'value': 'moon'}, {'pos': [13, 0], 'value': 'moon'}, {'pos': [13, 12], 'value': 'sun'}], [{'cell1': [0, 3], 'cell2': [0, 4], 'type': 'opposite'}, {'cell1': [0, 11], 'cell2': [1, 11], 'type': 'opposite'}, {'cell1': [0, 12], 'cell2': [0, 13], 'type': 'opposite'}, {'cell1': [1, 1], 'cell2': [2, 1], 'type': 'opposite'}, {'cell1': [1, 12], 'cell2': [2, 12], 'type': 'opposite'}, {'cell1': [2, 1], 'cell2': [3, 1], 'type': 'opposite'}, {'cell1': [2, 4], 'cell2': [3, 4], 'type': 'opposite'}, {'cell1': [2, 6], 'cell2': [3, 6], 'type': 'opposite'}, {'cell1': [2, 7], 'cell2': [3, 7], 'type': 'opposite'}, {'cell1': [3, 1], 'cell2': [3, 2], 'type': 'opposite'}, {'cell1': [3, 3], 'cell2': [3, 4], 'type': 'opposite'}, {'cell1': [4, 0], 'cell2': [5, 0], 'type': 'opposite'}, {'cell1': [4, 4], 'cell2': [5, 4], 'type': 'opposite'}, {'cell1': [4, 6], 'cell2': [4, 7], 'type': 'equal'}, {'cell1': [4, 12], 'cell2': [5, 12], 'type': 'opposite'}, {'cell1': [5, 2], 'cell2': [6, 2], 'type': 'equal'}, {'cell1': [5, 5], 'cell2': [6, 5], 'type': 'opposite'}, {'cell1': [5, 9], 'cell2': [6, 9], 'type': 'opposite'}, {'cell1': [5, 12], 'cell2': [5, 13], 'type': 'equal'}, {'cell1': [6, 3], 'cell2': [6, 4], 'type': 'opposite'}, {'cell1': [6, 4], 'cell2': [6, 5], 'type': 'opposite'}, {'cell1': [6, 4], 'cell2': [7, 4], 'type': 'opposite'}, {'cell1': [6, 5], 'cell2': [7, 5], 'type': 'opposite'}, {'cell1': [6, 11], 'cell2': [6, 12], 'type': 'equal'}, {'cell1': [6, 12], 'cell2': [7, 12], 'type': 'opposite'}, {'cell1': [7, 4], 'cell2': [7, 5], 'type': 'opposite'}, {'cell1': [7, 7], 'cell2': [7, 8], 'type': 'opposite'}, {'cell1': [7, 9], 'cell2': [8, 9], 'type': 'opposite'}, {'cell1': [7, 10], 'cell2': [8, 10], 'type': 'opposite'}, {'cell1': [8, 1], 'cell2': [8, 2], 'type': 'opposite'}, {'cell1': [8, 3], 'cell2': [9, 3], 'type': 'opposite'}, {'cell1': [8, 4], 'cell2': [8, 5], 'type': 'equal'}, {'cell1': [8, 5], 'cell2': [9, 5], 'type': 'opposite'}, {'cell1': [8, 9], 'cell2': [8, 10], 'type': 'opposite'}, {'cell1': [8, 9], 'cell2': [9, 9], 'type': 'opposite'}, {'cell1': [9, 3], 'cell2': [9, 4], 'type': 'opposite'}, {'cell1': [9, 3], 'cell2': [10, 3], 'type': 'equal'}, {'cell1': [9, 4], 'cell2': [9, 5], 'type': 'equal'}, {'cell1': [9, 6], 'cell2': [9, 7], 'type': 'equal'}, {'cell1': [10, 0], 'cell2': [10, 1], 'type': 'opposite'}, {'cell1': [10, 3], 'cell2': [10, 4], 'type': 'equal'}, {'cell1': [10, 6], 'cell2': [10, 7], 'type': 'opposite'}, {'cell1': [11, 0], 'cell2': [11, 1], 'type': 'opposite'}, {'cell1': [11, 5], 'cell2': [11, 6], 'type': 'opposite'}, {'cell1': [11, 9], 'cell2': [11, 10], 'type': 'equal'}, {'cell1': [12, 6], 'cell2': [13, 6], 'type': 'opposite'}, {'cell1': [12, 9], 'cell2': [12, 10], 'type': 'opposite'}, {'cell1': [12, 10], 'cell2': [12, 11], 'type': 'opposite'}, {'cell1': [12, 12], 'cell2': [12, 13], 'type': 'equal'}]), ([{'pos': [2, 0], 'value': 'moon'}, {'pos': [2, 6], 'value': 'sun'}, {'pos': [3, 11], 'value': 'sun'}, {'pos': [3, 13], 'value': 'moon'}, {'pos': [5, 0], 'value': 'sun'}, {'pos': [5, 1], 'value': 'moon'}, {'pos': [6, 3], 'value': 'sun'}, {'pos': [6, 5], 'value': 'sun'}, {'pos': [6, 12], 'value': 'moon'}, {'pos': [6, 13], 'value': 'sun'}, {'pos': [7, 10], 'value': 'moon'}, {'pos': [10, 1], 'value': 'sun'}, {'pos': [10, 10], 'value': 'sun'}, {'pos': [10, 13], 'value': 'moon'}, {'pos': [13, 0], 'value': 'moon'}, {'pos': [13, 12], 'value': 'sun'}], [{'cell1': [0, 3], 'cell2': [0, 4], 'type': 'opposite'}, {'cell1': [0, 11], 'cell2': [1, 11], 'type': 'opposite'}, {'cell1': [0, 12], 'cell2': [0, 13], 'type': 'opposite'}, {'cell1': [1, 1], 'cell2': [2, 1], 'type': 'opposite'}, {'cell1': [1, 12], 'cell2': [2, 12], 'type': 'opposite'}, {'cell1': [2, 1], 'cell2': [3, 1], 'type': 'opposite'}, {'cell1': [2, 4], 'cell2': [3, 4], 'type': 'opposite'}, {'cell1': [2, 6], 'cell2': [3, 6], 'type': 'opposite'}, {'cell1': [2, 7], 'cell2': [3, 7], 'type': 'opposite'}, {'cell1': [3, 1], 'cell2': [3, 2], 'type': 'opposite'}, {'cell1': [3, 3], 'cell2': [3, 4], 'type': 'opposite'}, {'cell1': [4, 0], 'cell2': [5, 0], 'type': 'opposite'}, {'cell1': [4, 4], 'cell2': [5, 4], 'type': 'opposite'}, {'cell1': [4, 6], 'cell2': [4, 7], 'type': 'equal'}, {'cell1': [4, 12], 'cell2': [5, 12], 'type': 'opposite'}, {'cell1': [5, 2], 'cell2': [6, 2], 'type': 'equal'}, {'cell1': [5, 5], 'cell2': [6, 5], 'type': 'opposite'}, {'cell1': [5, 12], 'cell2': [5, 13], 'type': 'equal'}, {'cell1': [6, 3], 'cell2': [6, 4], 'type': 'opposite'}, {'cell1': [6, 4], 'cell2': [6, 5], 'type': 'opposite'}, {'cell1': [6, 4], 'cell2': [7, 4], 'type': 'opposite'}, {'cell1': [6, 5], 'cell2': [7, 5], 'type': 'opposite'}, {'cell1': [6, 11], 'cell2': [6, 12], 'type': 'equal'}, {'cell1': [6, 12], 'cell2': [7, 12], 'type': 'opposite'}, {'cell1': [7, 4], 'cell2': [7, 5], 'type': 'opposite'}, {'cell1': [7, 7], 'cell2': [7, 8], 'type': 'opposite'}, {'cell1': [7, 9], 'cell2': [8, 9], 'type': 'opposite'}, {'cell1': [7, 10], 'cell2': [8, 10], 'type': 'opposite'}, {'cell1': [8, 1], 'cell2': [8, 2], 'type': 'opposite'}, {'cell1': [8, 3], 'cell2': [9, 3], 'type': 'opposite'}, {'cell1': [8, 4], 'cell2': [8, 5], 'type': 'equal'}, {'cell1': [8, 5], 'cell2': [9, 5], 'type': 'opposite'}, {'cell1': [8, 9], 'cell2': [8, 10], 'type': 'opposite'}, {'cell1': [8, 9], 'cell2': [9, 9], 'type': 'opposite'}, {'cell1': [9, 3], 'cell2': [9, 4], 'type': 'opposite'}, {'cell1': [9, 3], 'cell2': [10, 3], 'type': 'equal'}, {'cell1': [9, 4], 'cell2': [9, 5], 'type': 'equal'}, {'cell1': [9, 6], 'cell2': [9, 7], 'type': 'equal'}, {'cell1': [10, 0], 'cell2': [10, 1], 'type': 'opposite'}, {'cell1': [10, 3], 'cell2': [10, 4], 'type': 'equal'}, {'cell1': [10, 6], 'cell2': [10, 7], 'type': 'opposite'}, {'cell1': [11, 0], 'cell2': [11, 1], 'type': 'opposite'}, {'cell1': [11, 5], 'cell2': [11, 6], 'type': 'opposite'}, {'cell1': [11, 9], 'cell2': [11, 10], 'type': 'equal'}, {'cell1': [12, 6], 'cell2': [13, 6], 'type': 'opposite'}, {'cell1': [12, 9], 'cell2': [12, 10], 'type': 'opposite'}, {'cell1': [12, 10], 'cell2': [12, 11], 'type': 'opposite'}, {'cell1': [12, 12], 'cell2': [12, 13], 'type': 'equal'}])]


class MyGenerator(BaseGeneratorAgent):
    name = 'takim_adi_generator'

    def generate(self, game, difficulty, seed=None):
        if game == 'slitherlink':
            rng = random.Random(seed)
            if rng.randrange(4):
                clues = [row[:] for row in rng.choice(SLITHER_FRONTIER_CLUES)]
                puzzle = {'game':'slitherlink', 'size':[15,15], 'clues':clues}
                edge, value = rng.choice(_slither_forced(puzzle))
                puzzle['required_edges' if value else 'forbidden_edges'] = [[list(p) for p in edge]]
                return puzzle, [[a[:], b[:]] for a,b in SLITHER_FRONTIER_SOLUTION]
            return self._generate_slitherlink(seed)
        if game == 'tango':
            return self._generate_tango(difficulty, seed)
        if game != 'queens':
            raise ValueError('Unsupported game: ' + str(game))
        rng = random.Random(seed)
        witness = QUEENS_WITNESS
        def scan(grid):
            nodes = [0]
            def search(row, cols, regs, previous):
                if row == 16: return True
                for col in range(16):
                    region = grid[row][col]
                    if cols & (1 << col) or regs & (1 << region) or abs(col-previous) <= 1:
                        continue
                    nodes[0] += 1
                    if nodes[0] >= 3000: return True
                    if search(row+1, cols | (1<<col), regs | (1<<region), col): return True
                return False
            search(0,0,0,-5)
            return nodes[0]
        best = None
        for trial in range(8):
            regions = [row[:] for row in QUEENS_REGIONS]
            r = rng.randrange(16)
            c = rng.randrange(15)
            if c >= witness[r]: c += 1
            regions[r][c] = (regions[r][c] + rng.randrange(1,16)) % 16
            symmetry = rng.randrange(8)
            result = [[0]*16 for _ in range(16)]
            solution = []
            for x in range(16):
                for y in range(16):
                    a,b = (y,x) if symmetry & 1 else (x,y)
                    if symmetry & 2: a = 15-a
                    if symmetry & 4: b = 15-b
                    result[a][b] = regions[x][y]
                    if y == witness[x]: solution.append([a,b])
            score = min(scan(result), scan(result[::-1]), scan([list(row) for row in zip(*result)]))
            if best is None or score > best[0]: best = score,result,solution
        return {'game':'queens','size':[16,16],'regions':best[1]}, best[2]

    def _generate_hard_slitherlink(self, seed):
        rng = random.Random(seed)
        clues = [row[:] for row in SLITHER_BASE_CLUES]
        present = [(r,c) for r in range(15) for c in range(15) if clues[r][c] is not None]
        absent = [(r,c) for r in range(15) for c in range(15) if clues[r][c] is None]
        r,c = rng.choice(present)
        clues[r][c] = None
        r,c = rng.choice(absent)
        edges = {tuple(sorted((tuple(a),tuple(b)))) for a,b in SLITHER_WITNESS}
        around = (((r,c),(r,c+1)), ((r+1,c),(r+1,c+1)),
                  ((r,c),(r+1,c)), ((r,c+1),(r+1,c+1)))
        clues[r][c] = sum(tuple(sorted(e)) in edges for e in around)
        return {'game':'slitherlink','size':[15,15],'clues':clues}, [[a[:],b[:]] for a,b in SLITHER_WITNESS]

    def _generate_slitherlink(self, seed):
        rng = random.Random(seed)
        n = 15
        # Grow a region only when its boundary remains one simple loop.
        region = {(rng.randrange(n), rng.randrange(n))}
        def boundary(cells):
            edges = set()
            for r, c in cells:
                for a, b in (((r,c),(r,c+1)), ((r+1,c),(r+1,c+1)),
                             ((r,c),(r+1,c)), ((r,c+1),(r+1,c+1))):
                    e = (a, b)
                    if e in edges:
                        edges.remove(e)
                    else:
                        edges.add(e)
            return edges
        for _ in range(700):
            r, c = rng.choice(sorted(region))
            dr, dc = rng.choice(((0,1),(0,-1),(1,0),(-1,0)))
            cell = (r+dr, c+dc)
            if not (0 <= cell[0] < n and 0 <= cell[1] < n) or cell in region:
                continue
            # A single connected arc of neighbours preserves the simple boundary.
            ring = [(cell[0]+dr, cell[1]+dc) in region for dr, dc in
                    ((-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1))]
            if sum(ring[i] != ring[(i+1)%8] for i in range(8)) != 2:
                continue
            region.add(cell)
        edges = boundary(region)
        cells = [(r, c) for r in range(n) for c in range(n)]
        rng.shuffle(cells)
        clues = [[None] * n for _ in range(n)]
        for r, c in cells[:79]:
            around = (((r,c),(r,c+1)), ((r+1,c),(r+1,c+1)),
                      ((r,c),(r+1,c)), ((r,c+1),(r+1,c+1)))
            clues[r][c] = sum(e in edges for e in around)
        return ({'game': 'slitherlink', 'size': [n,n], 'clues': clues},
                [[list(a), list(b)] for a, b in sorted(edges)])

    def _generate_tango(self, difficulty, seed):
        rng = random.Random(seed)
        solution = [row[:] for row in TANGO_NEW_SOLUTION]
        clues, template = rng.choice(TANGO_NEW_TEMPLATES)
        prefilled = [{'pos':x['pos'][:], 'value':x['value']} for x in clues]
        pairs = {(tuple(e['cell1']), tuple(e['cell2'])) for e in template}
        all_edges = [((r,c),(r+dr,c+dc)) for r in range(14) for c in range(14)
                     for dr,dc in ((0,1),(1,0)) if r+dr<14 and c+dc<14]
        for edge in rng.sample(all_edges, 2):
            if edge in pairs: pairs.remove(edge)
            else: pairs.add(edge)
        constraints = [{'cell1':list(a), 'cell2':list(b), 'type':
                        'equal' if solution[a[0]][a[1]] == solution[b[0]][b[1]] else 'opposite'}
                       for a,b in sorted(pairs)]
        return {'game':'tango','size':[14,14],'blocked_cells':[],
                'prefilled':prefilled,'constraints':constraints}, solution
