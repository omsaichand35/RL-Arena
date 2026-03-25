import tkinter as tk
from pathlib import Path

import torch

from computer_agent import ComputerAgent
from rl_agent import RLAgent


UNICODE_PIECES = {
    "P": "♙",
    "N": "♘",
    "B": "♗",
    "R": "♖",
    "Q": "♕",
    "K": "♔",
    "p": "♟",
    "n": "♞",
    "b": "♝",
    "r": "♜",
    "q": "♛",
    "k": "♚",
}


class ChessGUI:
    def __init__(self, root, env, model, checkpoint_path, computer_depth=1, rl_plays_white=True):
        self.root = root
        self.env = env
        self.model = model
        self.checkpoint_path = Path(checkpoint_path)
        self.computer_depth = computer_depth
        self.rl_plays_white = rl_plays_white

        self.square_size = 72
        board_size = self.square_size * 8

        self.canvas = tk.Canvas(root, width=board_size, height=board_size)
        self.canvas.pack(padx=12, pady=12)

        controls = tk.Frame(root)
        controls.pack(fill=tk.X, padx=12)

        self.status_var = tk.StringVar(value="Idle")
        self.status_label = tk.Label(controls, textvariable=self.status_var, anchor="w")
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.start_btn = tk.Button(controls, text="Start", command=self.start_game)
        self.start_btn.pack(side=tk.LEFT, padx=4)

        self.pause_btn = tk.Button(controls, text="Pause", command=self.pause_game)
        self.pause_btn.pack(side=tk.LEFT, padx=4)

        self.reset_btn = tk.Button(controls, text="Reset", command=self.reset_game)
        self.reset_btn.pack(side=tk.LEFT, padx=4)

        self.running = False
        self.rl_agent = RLAgent(self.model)
        self.computer_agent = ComputerAgent(depth=self.computer_depth)

        self.load_checkpoint_if_exists()
        self.draw_board()

    def load_checkpoint_if_exists(self):
        if self.checkpoint_path.exists():
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            self.status_var.set(f"Loaded checkpoint: {self.checkpoint_path.name}")
        else:
            self.status_var.set("No checkpoint found, using fresh model")

    def start_game(self):
        if self.env.is_game_over():
            self.env.reset()
        self.rl_agent.reset_memory()
        self.running = True
        rl_side = "White" if self.rl_plays_white else "Black"
        computer_side = "Black" if self.rl_plays_white else "White"
        self.status_var.set(f"Running: RL({rl_side}) vs Computer({computer_side})")
        self.loop_step()

    def pause_game(self):
        self.running = False
        self.status_var.set("Paused")

    def reset_game(self):
        self.running = False
        self.env.reset()
        self.rl_agent.reset_memory()
        self.draw_board()
        self.status_var.set("Board reset")

    def draw_board(self):
        self.canvas.delete("all")

        for row in range(8):
            for col in range(8):
                x1 = col * self.square_size
                y1 = row * self.square_size
                x2 = x1 + self.square_size
                y2 = y1 + self.square_size

                color = "#f0d9b5" if (row + col) % 2 == 0 else "#b58863"
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")

                square = (7 - row) * 8 + col
                piece = self.env.board.piece_at(square)
                if piece is not None:
                    self.canvas.create_text(
                        x1 + self.square_size // 2,
                        y1 + self.square_size // 2,
                        text=UNICODE_PIECES[piece.symbol()],
                        font=("Segoe UI Symbol", 34),
                    )

    def loop_step(self):
        if not self.running:
            return

        if self.env.is_game_over():
            self.running = False
            self.status_var.set(f"Game over: {self.env.board.result(claim_draw=True)}")
            self.draw_board()
            return

        legal_moves = list(self.env.get_legal_moves())
        if not legal_moves:
            self.running = False
            self.status_var.set("Game over: no legal moves")
            return

        rl_turn = self.env.board.turn == self.rl_plays_white
        if rl_turn:
            move = self.rl_agent.select_move(self.env.board, legal_moves)
        else:
            move = self.computer_agent.select_move(self.env.board, legal_moves)

        if move is None:
            self.running = False
            self.status_var.set("Game over: move selection failed")
            return

        self.env.step(move)
        self.draw_board()

        self.root.after(350, self.loop_step)
