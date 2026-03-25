import random


class RandomAgent:
    def select_move(self, board, legal_moves):
        del board
        return random.choice(legal_moves)