import math


PIECE_VALUES = {
    1: 1,
    2: 3,
    3: 3,
    4: 5,
    5: 9,
    6: 0,
}


class ComputerAgent:
    def __init__(self, depth=2):
        self.depth = max(1, int(depth))

    def evaluate(self, board):
        if board.is_checkmate():
            return -10000 if board.turn else 10000
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0

        score = 0
        for piece in board.piece_map().values():
            value = PIECE_VALUES[piece.piece_type]
            score += value if piece.color else -value

        # Small mobility bonus to avoid passive play.
        mobility = board.legal_moves.count()
        score += 0.03 * mobility if board.turn else -0.03 * mobility
        return score

    @staticmethod
    def _ordered_moves(board, legal_moves):
        # Prioritize tactical moves to improve alpha-beta pruning efficiency.
        def move_score(m):
            score = 0
            if board.is_capture(m):
                captured = board.piece_at(m.to_square)
                attacker = board.piece_at(m.from_square)
                cap_v = PIECE_VALUES[captured.piece_type] if captured else 0
                att_v = PIECE_VALUES[attacker.piece_type] if attacker else 0
                score += 10 + cap_v - 0.1 * att_v
            if m.promotion is not None:
                score += 9
            if board.gives_check(m):
                score += 3
            return score

        return sorted(legal_moves, key=move_score, reverse=True)

    def minimax(self, board, depth, alpha, beta, maximizing_white):
        if depth == 0 or board.is_game_over(claim_draw=True):
            return self.evaluate(board)

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return self.evaluate(board)

        legal_moves = self._ordered_moves(board, legal_moves)

        if maximizing_white:
            best = -math.inf
            for move in legal_moves:
                board.push(move)
                value = self.minimax(board, depth - 1, alpha, beta, False)
                board.pop()
                best = max(best, value)
                alpha = max(alpha, best)
                if beta <= alpha:
                    break
            return best

        best = math.inf
        for move in legal_moves:
            board.push(move)
            value = self.minimax(board, depth - 1, alpha, beta, True)
            board.pop()
            best = min(best, value)
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best

    def select_move(self, board, legal_moves):
        if not legal_moves:
            return None

        maximizing_white = board.turn
        best_score = -math.inf if maximizing_white else math.inf
        best_move = legal_moves[0]

        for move in self._ordered_moves(board, legal_moves):
            board.push(move)
            score = self.minimax(board, self.depth - 1, -math.inf, math.inf, not maximizing_white)
            board.pop()

            if maximizing_white and score > best_score:
                best_score = score
                best_move = move
            if (not maximizing_white) and score < best_score:
                best_score = score
                best_move = move

        return best_move
