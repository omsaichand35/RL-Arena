import numpy as np
import chess


ACTION_SPACE_SIZE = 4096


def board_to_tensor(board):
    tensor = np.zeros((8, 8, 12), dtype=np.float32)

    piece_map = board.piece_map()

    for square, piece in piece_map.items():
        row = 7 - (square // 8)
        col = square % 8

        piece_type = piece.piece_type - 1  # 0 to 5

        if piece.color == chess.WHITE:
            channel = piece_type
        else:
            channel = piece_type + 6

        tensor[row][col][channel] = 1

    return tensor


def move_to_index(move):
    return move.from_square * 64 + move.to_square


def index_to_move(index):
    from_square = index // 64
    to_square = index % 64
    return chess.Move(from_square, to_square)