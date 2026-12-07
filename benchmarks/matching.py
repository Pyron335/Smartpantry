"""Assign receipt lines globally using only extraction evidence."""

from dataclasses import dataclass

from rapidfuzz import fuzz


@dataclass(frozen=True)
class Edge:
    column: int
    exact: bool
    similarity: int
    agreement: int


def name_similarity(names: set[str], observed: str, threshold: float) -> tuple[bool, int] | None:
    """Accept aliases exactly and reject fuzzy matches between conflicting numeric variants."""
    if observed in names:
        return True, 10000
    numbers = tuple(word for word in observed.split() if word[0].isdecimal())
    comparable = []
    for name in names:
        expected = tuple(word for word in name.split() if word[0].isdecimal())
        if not (numbers and expected and numbers != expected):
            comparable.append(max(fuzz.ratio(name, observed), fuzz.token_sort_ratio(name, observed)))
    similarity = max(comparable, default=0.0)
    return (False, round(similarity * 100)) if similarity >= threshold and comparable else None


def minimum_assignment(cost: list[list[int]]) -> tuple[list[int], list[int], list[int]]:
    """Rectangular Hungarian assignment with dual potentials for detecting ties."""
    rows, columns = len(cost), len(cost[0])
    row_potential, col_potential = [0] * (rows + 1), [0] * (columns + 1)
    owners, previous = [0] * (columns + 1), [0] * (columns + 1)
    infinity = 1 + (rows + 1) * (1 + max(abs(value) for row in cost for value in row))
    for row in range(1, rows + 1):
        owners[0] = row
        current = 0
        distances, visited = [infinity] * (columns + 1), [False] * (columns + 1)
        while True:
            visited[current] = True
            active_row = owners[current]
            delta, next_column = infinity, 0
            for col in range(1, columns + 1):
                if visited[col]:
                    continue
                reduced = cost[active_row - 1][col - 1] - row_potential[active_row] - col_potential[col]
                if reduced < distances[col]:
                    distances[col], previous[col] = reduced, current
                if distances[col] < delta:
                    delta, next_column = distances[col], col
            for col in range(columns + 1):
                if visited[col]:
                    row_potential[owners[col]] += delta
                    col_potential[col] -= delta
                else:
                    distances[col] -= delta
            current = next_column
            if owners[current] == 0:
                break
        while current:
            parent = previous[current]
            owners[current] = owners[parent]
            current = parent
    assigned = [0] * rows
    for col, row in enumerate(owners[1:]):
        if row:
            assigned[row - 1] = col
    return assigned, row_potential[1:], col_potential[1:]


def reachable_from(starts: set[int], reverse: list[list[int]]) -> set[int]:
    reached, pending = set(starts), list(starts)
    while pending:
        for column in reverse[pending.pop()]:
            if column not in reached:
                reached.add(column)
                pending.append(column)
    return reached


def optimal_matches(edges: list[list[Edge]], columns: int) -> tuple[list[int], list[set[int | None]]]:
    """Maximize coverage, then exact names, similarity and verified field agreement."""
    rows = len(edges)
    if not rows:
        return [], []
    similarity_weight = 1 + rows * max((e.agreement for row in edges for e in row), default=0)
    exact_weight = (1 + rows * 10000) * similarity_weight
    coverage_weight = (1 + rows) * exact_weight
    costs = [[1] * columns + [0] * rows for _ in edges]
    for i, row in enumerate(edges):
        for edge in row:
            costs[i][edge.column] = -(
                coverage_weight + edge.exact * exact_weight + edge.similarity * similarity_weight + edge.agreement
            )
    chosen, row_dual, col_dual = minimum_assignment(costs)

    # Tight edges form alternating cycles or paths to free columns in equally good assignments.
    tight = [
        [j for j, cost in enumerate(row) if cost <= 0 and cost == row_dual[i] + col_dual[j]]
        for i, row in enumerate(costs)
    ]
    reverse = [[] for _ in col_dual]
    for current, alternatives in zip(chosen, tight):
        for alternative in alternatives:
            if current != alternative:
                reverse[alternative].append(current)
    free = set(range(len(col_dual))) - set(chosen)
    can_reach_free = reachable_from(free, reverse)
    possible = []
    for current, alternatives in zip(chosen, tight):
        valid = reachable_from({current}, reverse)
        if col_dual[current] == 0:
            valid |= can_reach_free
        possible.append({j if j < columns else None for j in alternatives if j in valid})
    return chosen, possible
