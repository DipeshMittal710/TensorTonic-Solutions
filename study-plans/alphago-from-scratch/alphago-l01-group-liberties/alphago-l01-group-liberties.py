
def go_group_liberties(board: list, row: int, col: int) -> tuple:
    rows = len(board)
    cols = len(board[0])

    color = board[row][col]

    if color == 0:
        return ([], [])

    visited = set()
    group = set()
    liberties = set()

    def dfs(r, c):
        if (r, c) in visited:
            return

        visited.add((r, c))
        group.add((r, c))

        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

        for dr, dc in directions:
            nr, nc = r + dr, c + dc

            if 0 <= nr < rows and 0 <= nc < cols:
                if board[nr][nc] == color:
                    dfs(nr, nc)
                elif board[nr][nc] == 0:
                    liberties.add((nr, nc))

    dfs(row, col)

    return (
        sorted(group),
        sorted(liberties)
    )
