import argparse
from pathlib import Path

import torch
import torch.optim as optim

from chess_env import ChessEnv
from computer_agent import ComputerAgent
from gui_app import ChessGUI
from model import ChessNet
from rl_agent import RLAgent
from self_play import Trainer


def save_checkpoint(model, optimizer, path, episode):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "episode": episode,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(model, optimizer, path):
    file_path = Path(path)
    if not file_path.exists():
        return 0

    checkpoint = torch.load(file_path, map_location="cpu")
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return int(checkpoint.get("episode", 0))

    model.load_state_dict(checkpoint)
    return 0


def run_terminal_match(model, computer_depth=1, rl_plays_white=True):
    env = ChessEnv()
    rl_agent = RLAgent(model)
    computer_agent = ComputerAgent(depth=computer_depth)

    env.reset()
    while not env.is_game_over():
        env.render()
        legal_moves = list(env.get_legal_moves())

        if env.board.turn == rl_plays_white:
            move = rl_agent.select_move(env.board, legal_moves)
            side = "RL"
        else:
            move = computer_agent.select_move(env.board, legal_moves)
            side = "Computer"

        env.step(move)
        print(f"{side} plays: {move}")

    print("\nGame Over!")
    print("Result:", env.board.result(claim_draw=True))


def run_training(model, checkpoint_path, episodes=200, computer_depth=1, lr=1e-3):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    start_episode = load_checkpoint(model, optimizer, checkpoint_path)
    computer_agent = ComputerAgent(depth=computer_depth)

    trainer = Trainer(model=model, optimizer=optimizer)
    print(f"Starting training from episode {start_episode + 1}")

    history = trainer.train_against_opponent(computer_agent, episodes=episodes)
    save_checkpoint(model, optimizer, checkpoint_path, start_episode + episodes)

    avg_reward = sum(x.reward for x in history) / max(len(history), 1)
    print(f"Training complete. Average reward: {avg_reward:.3f}")
    print(f"Saved checkpoint to: {checkpoint_path}")


def run_gui(model, checkpoint_path, computer_depth=1, rl_plays_white=True):
    import tkinter as tk

    env = ChessEnv()
    root = tk.Tk()
    root.title("RL Chess: RL vs Computer")

    ChessGUI(
        root=root,
        env=env,
        model=model,
        checkpoint_path=checkpoint_path,
        computer_depth=computer_depth,
        rl_plays_white=rl_plays_white,
    )
    root.mainloop()


def parse_args():
    parser = argparse.ArgumentParser(description="RL Chess App")
    parser.add_argument("--mode", choices=["train", "play", "gui"], default="gui")
    parser.add_argument("--checkpoint", default="leed/chess/checkpoints/rl_chess.pt")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--computer-depth", type=int, default=2)
    parser.add_argument("--rl-color", choices=["white", "black"], default="white")
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main():
    args = parse_args()
    model = ChessNet()

    rl_plays_white = args.rl_color == "white"

    if args.mode == "train":
        run_training(
            model=model,
            checkpoint_path=args.checkpoint,
            episodes=args.episodes,
            computer_depth=args.computer_depth,
            lr=args.lr,
        )
        return

    # For play and gui modes, load existing checkpoint if available.
    load_checkpoint(model, optimizer=None, path=args.checkpoint)

    if args.mode == "play":
        run_terminal_match(model, computer_depth=args.computer_depth, rl_plays_white=rl_plays_white)
        return

    run_gui(
        model=model,
        checkpoint_path=args.checkpoint,
        computer_depth=args.computer_depth,
        rl_plays_white=rl_plays_white,
    )


if __name__ == "__main__":
    main()