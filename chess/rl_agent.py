import torch
import numpy as np
from collections import deque
from board_utils import board_to_tensor, move_to_index


class RLAgent:
    def __init__(self, model, device=None, epsilon=0.0):
        self.model = model
        self.device = device or torch.device("cpu")
        self.epsilon = epsilon
        self.last_move = None
        self.last_piece_type = None
        self.piece_streak = 0
        self.position_counts = {}
        self.recent_moves = deque(maxlen=8)
        self.model.to(self.device)
        self.model.eval()

    def reset_memory(self):
        self.last_move = None
        self.last_piece_type = None
        self.piece_streak = 0
        self.position_counts.clear()
        self.recent_moves.clear()

    @staticmethod
    def _position_key(board):
        # Keep only board + side to move for lightweight repetition tracking.
        return f"{board.board_fen()} {'w' if board.turn else 'b'}"

    def select_move(self, board, legal_moves, explore=False):
        if not legal_moves:
            return None

        current_key = self._position_key(board)
        self.position_counts[current_key] = self.position_counts.get(current_key, 0) + 1

        if explore and np.random.rand() < self.epsilon:
            move = legal_moves[np.random.randint(0, len(legal_moves))]
            self.last_move = move
            self.recent_moves.append(move)
            return move

        tensor = board_to_tensor(board)

        tensor = torch.tensor(tensor, dtype=torch.float32, device=self.device)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            policy_logits, _ = self.model(tensor)

        policy = policy_logits.squeeze(0).cpu().numpy()

        scored_moves = []
        for move in legal_moves:
            move_index = move_to_index(move)

            # Penalize moves that transition to already seen positions.
            next_board = board.copy(stack=False)
            next_board.push(move)
            next_key = self._position_key(next_board)
            repetition_penalty = 0.35 * self.position_counts.get(next_key, 0)

            moving_piece = board.piece_at(move.from_square)
            piece_type = moving_piece.piece_type if moving_piece is not None else None

            # Strongly discourage immediate undo move loops.
            reverse_penalty = 0.0
            if self.last_move is not None and (
                move.from_square == self.last_move.to_square
                and move.to_square == self.last_move.from_square
            ):
                reverse_penalty = 1.2

            # Discourage ABAB patterns (same back-and-forth every two own moves).
            abab_penalty = 0.0
            if len(self.recent_moves) >= 2:
                prev2 = self.recent_moves[-2]
                if move.from_square == prev2.to_square and move.to_square == prev2.from_square:
                    abab_penalty = 0.8

            same_piece_penalty = 0.0
            if (
                self.last_piece_type is not None
                and piece_type is not None
                and piece_type == self.last_piece_type
                and self.piece_streak >= 3
            ):
                same_piece_penalty = 0.9

            # Encourage tactical/progressive moves slightly.
            progress_bonus = 0.0
            if board.is_capture(move):
                progress_bonus += 0.25
            if next_board.is_check():
                progress_bonus += 0.15
            if move.promotion is not None:
                progress_bonus += 0.30

            score = (
                float(policy[move_index])
                - repetition_penalty
                - reverse_penalty
                - abab_penalty
                - same_piece_penalty
                + progress_bonus
            )
            is_reverse = (
                self.last_move is not None
                and move.from_square == self.last_move.to_square
                and move.to_square == self.last_move.from_square
            )
            is_repetition = self.position_counts.get(next_key, 0) > 0
            scored_moves.append((score, move, is_reverse, is_repetition))

        # Hard anti-loop rule: avoid immediate reverse and repeated positions
        # whenever at least one alternative legal move exists.
        candidate_moves = scored_moves
        non_reverse = [m for m in candidate_moves if not m[2]]
        if non_reverse:
            candidate_moves = non_reverse

        non_repetition = [m for m in candidate_moves if not m[3]]
        if non_repetition:
            candidate_moves = non_repetition

        candidate_moves.sort(key=lambda x: x[0], reverse=True)

        chosen_move = candidate_moves[0][1]
        if self.last_move is not None:
            # Prevent trivial oscillation: avoid immediately undoing our previous move
            # when another legal move is available.
            reverse_of_last = (
                chosen_move.from_square == self.last_move.to_square
                and chosen_move.to_square == self.last_move.from_square
            )

            if reverse_of_last and len(candidate_moves) > 1:
                for _, candidate, _, _ in candidate_moves[1:]:
                    if not (
                        candidate.from_square == self.last_move.to_square
                        and candidate.to_square == self.last_move.from_square
                    ):
                        chosen_move = candidate
                        break

        self.last_move = chosen_move
        moved_piece = board.piece_at(chosen_move.from_square)
        moved_piece_type = moved_piece.piece_type if moved_piece is not None else None
        if moved_piece_type is not None and moved_piece_type == self.last_piece_type:
            self.piece_streak += 1
        else:
            self.piece_streak = 1
            self.last_piece_type = moved_piece_type
        self.recent_moves.append(chosen_move)
        return chosen_move