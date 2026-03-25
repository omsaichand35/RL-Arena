import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from board_utils import board_to_tensor, move_to_index
from chess_env import ChessEnv


@dataclass
class EpisodeStats:
    reward: float
    moves: int
    result: str


class Trainer:
    def __init__(self, model, optimizer, device=None, value_weight=0.5, gamma=0.99, entropy_weight=0.01):
        self.model = model
        self.optimizer = optimizer
        self.device = device or torch.device("cpu")
        self.value_weight = value_weight
        self.gamma = gamma
        self.entropy_weight = entropy_weight
        self.last_move = None
        self.position_counts = {}
        self.model.to(self.device)

    @staticmethod
    def _position_key(board):
        return f"{board.board_fen()} {'w' if board.turn else 'b'}"

    def _reset_episode_memory(self):
        self.last_move = None
        self.position_counts.clear()

    def _sample_action(self, board):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None, None, None, None

        current_key = self._position_key(board)
        self.position_counts[current_key] = self.position_counts.get(current_key, 0) + 1

        state = board_to_tensor(board)
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device)
        state_tensor = state_tensor.permute(2, 0, 1).unsqueeze(0)

        logits, value = self.model(state_tensor)
        logits = logits.squeeze(0)

        move_candidates = []
        for move in legal_moves:
            next_board = board.copy(stack=False)
            next_board.push(move)
            next_key = self._position_key(next_board)
            is_reverse = (
                self.last_move is not None
                and move.from_square == self.last_move.to_square
                and move.to_square == self.last_move.from_square
            )
            is_repetition = self.position_counts.get(next_key, 0) > 0
            move_candidates.append((move, is_reverse, is_repetition))

        # Use strict anti-loop filtering in training so policy learns to avoid
        # immediate undo and repeated-position moves when alternatives exist.
        filtered_candidates = move_candidates
        non_reverse = [c for c in filtered_candidates if not c[1]]
        if non_reverse:
            filtered_candidates = non_reverse

        non_repetition = [c for c in filtered_candidates if not c[2]]
        if non_repetition:
            filtered_candidates = non_repetition

        filtered_moves = [c[0] for c in filtered_candidates]
        legal_indices = torch.tensor([move_to_index(m) for m in filtered_moves], device=self.device)
        legal_logits = logits[legal_indices]

        probs = F.softmax(legal_logits, dim=0)
        dist = torch.distributions.Categorical(probs)
        sampled_idx = dist.sample()

        chosen_move = filtered_moves[int(sampled_idx.item())]
        chosen_action_index = legal_indices[sampled_idx]
        chosen_log_prob = torch.log_softmax(logits, dim=0)[chosen_action_index]

        self.last_move = chosen_move

        return chosen_move, chosen_log_prob, value.squeeze(0), dist.entropy()

    @staticmethod
    def result_to_reward(result_str, rl_color_white=True):
        # Result is from white perspective according to python-chess.
        if result_str == "1-0":
            base_reward = 1.0
        elif result_str == "0-1":
            base_reward = -1.0
        else:
            # Slightly discourage draw loops to reduce repetitive play.
            base_reward = -0.10

        if rl_color_white:
            return base_reward
        return -base_reward

    def play_episode(self, opponent, rl_color_white=True, max_moves=300):
        env = ChessEnv()
        env.reset()
        self._reset_episode_memory()

        log_probs = []
        values = []
        entropies = []
        rewards = []
        moves = 0

        while not env.is_game_over() and moves < max_moves:
            legal_moves = list(env.get_legal_moves())

            if env.board.turn == rl_color_white:
                move, log_prob, value, entropy = self._sample_action(env.board)
                if move is None:
                    break
                log_probs.append(log_prob)
                values.append(value)
                entropies.append(entropy)
                rewards.append(0.0)
            else:
                move = opponent.select_move(env.board, legal_moves)

            env.step(move)
            moves += 1

        result_str = env.board.result(claim_draw=True)
        reward = self.result_to_reward(result_str, rl_color_white)

        if log_probs and rewards:
            # Sparse game reward is assigned to the final RL action and propagated
            # through discounted returns.
            rewards[-1] += reward

            discounted_returns = []
            running_return = 0.0
            for r in reversed(rewards):
                running_return = r + self.gamma * running_return
                discounted_returns.append(running_return)
            discounted_returns.reverse()

            returns_t = torch.tensor(discounted_returns, dtype=torch.float32, device=self.device)
            values_t = torch.stack(values).squeeze(-1)
            log_probs_t = torch.stack(log_probs)
            entropies_t = torch.stack(entropies)

            advantages = returns_t - values_t.detach()

            policy_loss = -(log_probs_t * advantages).mean()
            value_loss = F.mse_loss(values_t, returns_t)
            entropy_bonus = entropies_t.mean()

            loss = policy_loss + self.value_weight * value_loss - self.entropy_weight * entropy_bonus

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return EpisodeStats(reward=reward, moves=moves, result=result_str)

    def train_against_opponent(self, opponent, episodes=200, max_moves=300):
        history = []
        for ep in range(1, episodes + 1):
            self.model.train()
            rl_white = random.choice([True, False])
            stats = self.play_episode(opponent, rl_color_white=rl_white, max_moves=max_moves)
            history.append(stats)

            if ep % 10 == 0:
                avg_reward = sum(s.reward for s in history[-10:]) / 10.0
                recent = history[-10:]
                wins = sum(1 for s in recent if s.reward > 0)
                draws = sum(1 for s in recent if s.reward == 0)
                losses = sum(1 for s in recent if s.reward < 0)
                print(
                    f"Episode {ep}/{episodes} | last10_avg_reward={avg_reward:.3f} "
                    f"| W/D/L={wins}/{draws}/{losses}"
                )

        return history
