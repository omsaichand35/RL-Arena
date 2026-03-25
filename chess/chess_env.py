import chess


class ChessEnv:
    def __init__(self):
        self.board = chess.Board()

    def reset(self):
        self.board.reset()
        return self.board

    def get_legal_moves(self):
        return self.board.legal_moves

    def is_game_over(self):
        # claim_draw=True makes claimable draws (including threefold repetition)
        # terminate the game loop as draws.
        return self.board.is_game_over(claim_draw=True)

    def step(self, move):
        self.board.push(move)
        done = self.is_game_over()
        return self.board.result(claim_draw=True), done

    def render(self):
        print(self.board)