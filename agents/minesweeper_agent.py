#!/usr/bin/python3
"""
Minesweeper Agent
Final optimized version for evaluation: JSON-First, Dense Board, Strict Logic
"""
import json
import re
from pathlib import Path
from typing import Dict, Any, Optional, List

# Ensure MinesweeperAgent is correctly imported - it will handle loading your merged model
from .minesweeper_model import MinesweeperAgent


class MinesweeperPlayer:
    """Agent responsible for playing Minesweeper with optimal logic."""

    def __init__(self, **kwargs):
        self.agent = MinesweeperAgent(**kwargs)

    def _format_board_dense(self, board: List[List[str]]) -> str:
        """
        Creates a dense, readable grid with R/C headers.
        No spaces between cells to save tokens for large boards.
        Adds coordinate anchors for better LLM spatial awareness.
        """
        rows = len(board)
        cols = len(board[0])
        
        # Column headers (tens and units) - Anchors every 5 columns for readability
        header_tens = "   " + "".join([str(c // 10) if c % 5 == 0 else " " for c in range(cols)])
        header_units = "   " + "".join([str(c % 10) if c % 5 == 0 else "." for c in range(cols)])
        
        lines = [header_tens, header_units, "  " + "—" * (cols + 2)] # Separator line
        
        for r in range(rows):
            # Row header - Anchors every row
            row_content = "".join(board[r]) # No spaces between cells to save tokens
            lines.append(f"{r:02d}|{row_content}") # Format: R00|1.F..
            
        return "\n".join(lines)

    def build_prompt(self, game_state: Dict[str, Any]) -> tuple[str, str]:
        # The system prompt sets the tone and role
        sys_prompt = "You are a highly efficient Minesweeper AI. Your SOLE purpose is to output a valid JSON action first, then explain very briefly."

        visible_grid = self._format_board_dense(game_state["board"])
        
        # We don't explicitly list "forbidden" in the prompt string anymore to save tokens.
        # The model's training and internal logic should handle avoiding these.

        prompt = f"""### Current Minesweeper Board
{visible_grid}

### Game Information
- Dimensions: {game_state['rows']}x{game_state['cols']}
- Total Mines: {game_state['mines']}
- Legend: '.'=Hidden, 'F'=Flagged, '0-8'=Revealed Cell Value.

### INSTRUCTIONS
1. **PRIORITY 1**: Apply Minesweeper logic (V - F == 0 implies SAFE, V - F == N implies MINE).
2. **PRIORITY 2**: NEVER reveal an already revealed cell (number or '*').
3. **PRIORITY 3**: NEVER flag an already flagged cell ('F').
4. **PRIORITY 4**: If no logical move, pick a '.' cell that is farthest from current revealed numbers.

### YOUR RESPONSE
assistantfinal
{{"type": "reveal", "row": 0, "col": 0}}
Reasoning: [EXTREMELY SHORT REASONING HERE, under 10 words]
"""
        # The example output uses (0,0) as a placeholder. The model should replace it.
        return prompt, sys_prompt

    def play_action(
        self, game_state: Dict[str, Any], **gen_kwargs
    ) -> tuple[Optional[Dict], Optional[int], Optional[float]]:
        """Generates an action using the reasoning prompt with strict settings."""
        prompt, sys_prompt = self.build_prompt(game_state)
        
        # Override generation parameters for deterministic, concise output (CRITICAL for 128-token limit)
        gen_kwargs['temperature'] = 0.05  # Very low temperature for highly deterministic output
        gen_kwargs['do_sample'] = False   # Force greedy decoding (no randomness)
        gen_kwargs['max_new_tokens'] = 128 # Ensure this is always respected
        
        response, tl, gt = self.agent.generate_response(prompt, sys_prompt, **gen_kwargs)

        # Parse the action from response
        action = self.parse_action(response)

        return action, tl, gt

    def parse_action(self, response: str) -> Optional[Dict]:
        """
        Extracts the FIRST valid JSON object from the response.
        This is robust to verbose models if the JSON is printed first.
        """
        try:
            # More general regex to find the first JSON-like object starting with '{'
            # and containing "type", "row", "col" keywords, up to the first '}'.
            # This is resilient to leading text or if the model puts a markdown block around it.
            match = re.search(r'\{[^}]*(?:\"type\"|\"row\"|\"col\")[^}]*\}', response, re.DOTALL)
            if match:
                obj = json.loads(match.group())
                
                # Basic validation for required keys and types
                if (isinstance(obj, dict) and 
                    "type" in obj and 
                    "row" in obj and 
                    "col" in obj):
                    
                    # Ensure types are correct for the game engine
                    obj["row"] = int(obj["row"])
                    obj["col"] = int(obj["col"])
                    obj["type"] = str(obj["type"]) # Ensure type is string
                    
                    return obj
        except Exception as e:
            # print(f"Parsing error: {e}") # Suppress during eval for speed/clean output
            pass # Keep it silent to avoid unnecessary output to the controller
        return None

    @staticmethod
    def save_action(action: Dict, file_path: str | Path) -> None:
        """Saves action to JSON file."""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(action, f, indent=2)


if __name__ == "__main__":
    import argparse
    import yaml

    argparser = argparse.ArgumentParser(description="Play Minesweeper using reasoning LLM.")
    argparser.add_argument("--game_state_file", type=str, required=True)
    argparser.add_argument("--output_file", type=str, default="outputs/action.json")
    argparser.add_argument("--verbose", action="store_true")
    args = argparser.parse_args()

    # Load game state
    with open(args.game_state_file, "r") as f:
        game_state = json.load(f)

    player = MinesweeperPlayer()
    gen_kwargs = {"tgps_show": args.verbose}
    
    config_file = Path("minesweeper_config.yaml")
    if config_file.exists():
        with open(config_file, "r") as f:
            gen_kwargs.update(yaml.safe_load(f))

    action, tl, gt = player.play_action(game_state, **gen_kwargs)

    if action:
        player.save_action(action, args.output_file)
        if args.verbose:
            print(f"Action: {action}")
    else:
        player.save_action({"error": "parse_failed"}, args.output_file)