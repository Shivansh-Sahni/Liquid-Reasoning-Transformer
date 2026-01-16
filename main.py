import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from Transformer import ThinkingTransformer


class SudokuDataset(Dataset):
    """Dataset for Sudoku puzzles and solutions."""
    
    def __init__(self, csv_path, max_samples=None):
        """
        Args:
            csv_path: Path to the sudoku.csv file
            max_samples: Optional limit on number of samples to load
        """
        self.data = pd.read_csv(csv_path, nrows=max_samples)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        puzzle_str = self.data.iloc[idx]['puzzle']
        solution_str = self.data.iloc[idx]['solution']
        
        # Convert strings to integer arrays (0-9)
        puzzle = torch.tensor([int(c) for c in puzzle_str], dtype=torch.long)
        solution = torch.tensor([int(c) for c in solution_str], dtype=torch.long)
        
        return puzzle, solution


class SudokuSolver(nn.Module):
    """Complete Sudoku solver using ThinkingTransformer."""
    
    def __init__(
        self,
        d_model=256,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        initial_thinking_tokens=5,
        max_thinking_steps=50,
        max_total_thinking_steps=150,
        dropout=0.1,
        num_digits=10  # 0-9
    ):
        super().__init__()
        
        self.d_model = d_model
        self.num_digits = num_digits
        
        # Input encoder: flattens the entire puzzle and mixes it into a single vector
        self.input_encoder = nn.Sequential(
            nn.Linear(81 * num_digits, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.LayerNorm(d_model)
        )
        
        # ThinkingTransformer
        self.transformer = ThinkingTransformer(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            initial_thinking_tokens=initial_thinking_tokens,
            max_thinking_steps=max_thinking_steps,
            max_total_thinking_steps=max_total_thinking_steps,
            dropout=dropout
        )
        
        # Answer network: converts final thinking token to 81 * 10 logits
        # (81 positions, 10 possible digits each)
        self.answer_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, 81 * num_digits)
        )
        
    def answer_network(self, token):
        """
        Convert thinking token to answer logits.
        
        Args:
            token: (batch_size, d_model)
            
        Returns:
            logits: (batch_size, 81, 10) - logits for each position and digit
        """
        batch_size = token.shape[0]
        logits = self.answer_head(token)
        # Reshape to (batch_size, 81, 10)
        logits = logits.view(batch_size, 81, self.num_digits)
        return logits
    
    def forward(self, puzzle, discard_threshold=0.5, answer_threshold=0.9):
        """
        Solve a sudoku puzzle.
        
        Args:
            puzzle: (batch_size, 81) - integer tensor with puzzle digits
            discard_threshold: Threshold below which thinking tokens are discarded
            answer_threshold: Threshold for determining answer token (default 0.9 to encourage more thinking)
            
        Returns:
            logits: (batch_size, 81, 10) - logits for each position
            thinking_history: List of kept thinking tokens
            num_steps: Number of thinking steps taken
        """
        batch_size = puzzle.shape[0]
        
        # One-hot encode the entire puzzle and mix it into a single vector
        puzzle_one_hot = torch.nn.functional.one_hot(puzzle, num_classes=self.num_digits).float()
        flat_puzzle = puzzle_one_hot.view(batch_size, -1)
        initial_vector = self.input_encoder(flat_puzzle)
        
        # Run through thinking transformer
        logits, thinking_history, num_steps, thinking_metrics = self.transformer(
            initial_state=initial_vector,
            answer_network=self.answer_network,
            discard_threshold=discard_threshold,
            answer_threshold=answer_threshold
        )
        
        return logits, thinking_history, num_steps, thinking_metrics


def train_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    max_grad_norm=1.0,
    discard_threshold=0.5,
    answer_threshold=0.9,
    thinking_penalty_min_steps=0,
    thinking_penalty_target_steps=30,
    thinking_penalty_max_loss=1.0,
    thinking_total_steps_max=150,
    thinking_total_steps_start=90,
    thinking_total_penalty_max_loss=1.0,
    stop_gate_loss_weight=0.1,
    answer_gate_loss_weight=0.1
):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_task_loss = 0.0
    total_thinking_loss = 0.0
    total_stop_gate_loss = 0.0
    total_answer_gate_loss = 0.0
    num_batches = 0
    total_thinking_steps = 0
    total_tokens_discarded = 0
    total_discard_events = 0
    total_samples = 0
    total_thinking_epochs = 0
    total_epoch_step_sum = 0
    
    for batch_idx, (puzzles, solutions) in enumerate(dataloader):
        puzzles = puzzles.to(device)
        solutions = solutions.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        logits, thinking_history, num_steps, thinking_stats = model(
            puzzles,
            discard_threshold=discard_threshold,
            answer_threshold=answer_threshold
        )
        
        # Primary task loss (cross-entropy for sudoku solving)
        # logits: (batch_size, 81, 10)
        # solutions: (batch_size, 81)
        task_loss = criterion(logits.reshape(-1, model.num_digits), solutions.reshape(-1))
        
        stop_gate_loss = torch.tensor(0.0, device=device)
        answer_gate_loss = torch.tensor(0.0, device=device)

        discard_logits = thinking_stats.get('discard_logits')
        discard_targets = thinking_stats.get('discard_targets')
        if discard_logits is not None and discard_targets is not None and discard_logits.numel() > 0:
            stop_gate_loss = F.binary_cross_entropy_with_logits(
                discard_logits.view(-1),
                discard_targets.view(-1)
            )

        answer_logits = thinking_stats.get('answer_logits')
        answer_targets = thinking_stats.get('answer_targets')
        if answer_logits is not None and answer_targets is not None and answer_logits.numel() > 0:
            answer_gate_loss = F.binary_cross_entropy_with_logits(
                answer_logits.view(-1),
                answer_targets.view(-1)
            )

        epoch_steps_list = thinking_stats.get('epoch_steps', [])
        epoch_penalties = []
        penalty_range = max(thinking_penalty_target_steps - thinking_penalty_min_steps, 1)
        for steps_in_epoch in epoch_steps_list:
            step_offset_epoch = max(0, steps_in_epoch - thinking_penalty_min_steps)
            clamped_epoch_steps = min(step_offset_epoch, penalty_range)
            epoch_penalties.append(clamped_epoch_steps / penalty_range)
        per_epoch_loss_value = 0.0
        if epoch_penalties:
            per_epoch_loss_value = thinking_penalty_max_loss * (sum(epoch_penalties) / len(epoch_penalties))
        
        total_steps = thinking_stats.get('total_steps', num_steps)
        total_steps_loss_value = 0.0
        if thinking_total_steps_max > thinking_total_steps_start:
            if total_steps > thinking_total_steps_start:
                progress = min(
                    (total_steps - thinking_total_steps_start) / (thinking_total_steps_max - thinking_total_steps_start),
                    1.0
                )
                total_steps_loss_value = thinking_total_penalty_max_loss * (1 - math.cos(math.pi * progress)) / 2
        else:
            if total_steps >= thinking_total_steps_max:
                total_steps_loss_value = thinking_total_penalty_max_loss
        
        thinking_loss_value = per_epoch_loss_value + total_steps_loss_value
        thinking_loss = torch.tensor(thinking_loss_value, device=device)
        
        # Combined loss
        loss = (
            task_loss
            + thinking_loss
            + stop_gate_loss_weight * stop_gate_loss
            + answer_gate_loss_weight * answer_gate_loss
        )
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        
        optimizer.step()
        
        total_loss += loss.item()
        total_task_loss += task_loss.item()
        total_thinking_loss += thinking_loss.item()
        total_stop_gate_loss += stop_gate_loss.item()
        total_answer_gate_loss += answer_gate_loss.item()
        total_thinking_steps += num_steps
        total_tokens_discarded += thinking_stats.get('tokens_discarded', 0)
        total_discard_events += thinking_stats.get('discard_events', 0)
        total_samples += puzzles.shape[0]
        total_thinking_epochs += len(epoch_steps_list)
        total_epoch_step_sum += sum(epoch_steps_list)
        num_batches += 1
        
        if batch_idx % 10 == 0:
            print(
                f"Batch {batch_idx}/{len(dataloader)}, "
                f"Loss: {loss.item():.4f} "
                f"(Task: {task_loss.item():.4f}, Think: {thinking_loss.item():.4f}, "
                f"StopGate: {stop_gate_loss.item():.4f}, AnswerGate: {answer_gate_loss.item():.4f}), "
                f"Steps: {num_steps}"
            )
    
    avg_steps = total_thinking_steps / total_samples if total_samples > 0 else 0.0
    avg_epochs = total_thinking_epochs / total_samples if total_samples > 0 else 0.0
    avg_steps_per_epoch = total_epoch_step_sum / total_thinking_epochs if total_thinking_epochs > 0 else 0.0
    print(f"Average thinking steps per puzzle: {avg_steps:.2f}")
    print(f"Average thinking epochs per puzzle: {avg_epochs:.2f}")
    if total_thinking_epochs > 0:
        print(f"Average steps per thinking epoch: {avg_steps_per_epoch:.2f}")
    if total_samples > 0:
        avg_discarded_tokens = total_tokens_discarded / total_samples
    else:
        avg_discarded_tokens = 0.0
    avg_discard_events = total_discard_events / num_batches if num_batches > 0 else 0.0
    print(f"Average discarded tokens per puzzle: {avg_discarded_tokens:.2f}")
    print(f"Average discard events per batch: {avg_discard_events:.2f}")
    if num_batches > 0:
        avg_stop_gate_loss = total_stop_gate_loss / num_batches
        avg_answer_gate_loss = total_answer_gate_loss / num_batches
        print(f"Average stop gate loss: {avg_stop_gate_loss:.4f}")
        print(f"Average answer gate loss: {avg_answer_gate_loss:.4f}")
    
    return total_loss / num_batches


def evaluate(model, dataloader, criterion, device, discard_threshold=0.5, answer_threshold=0.9):
    """Evaluate the model."""
    model.eval()
    total_loss = 0.0
    correct_digits = 0
    total_digits = 0
    perfect_puzzles = 0
    total_puzzles = 0
    total_thinking_steps = 0
    num_batches = 0
    total_tokens_discarded = 0
    total_discard_events = 0
    total_thinking_epochs = 0
    total_epoch_step_sum = 0
    
    with torch.no_grad():
        for puzzles, solutions in dataloader:
            puzzles = puzzles.to(device)
            solutions = solutions.to(device)
            
            # Forward pass
            logits, thinking_history, num_steps, thinking_stats = model(
                puzzles,
                discard_threshold=discard_threshold,
                answer_threshold=answer_threshold
            )
            
            # Compute loss
            loss = criterion(logits.reshape(-1, model.num_digits), solutions.reshape(-1))
            total_loss += loss.item()
            
            # Get predictions by rounding (argmax)
            predictions = torch.argmax(logits, dim=-1)
            
            # Compute accuracy
            correct = (predictions == solutions).sum().item()
            correct_digits += correct
            total_digits += solutions.numel()
            
            # Count perfect puzzles
            perfect = (predictions == solutions).all(dim=1).sum().item()
            perfect_puzzles += perfect
            total_puzzles += solutions.shape[0]
            
            # Track thinking steps
            total_thinking_steps += num_steps
            total_tokens_discarded += thinking_stats.get('tokens_discarded', 0)
            total_discard_events += thinking_stats.get('discard_events', 0)
            epoch_steps_list = thinking_stats.get('epoch_steps', [])
            total_thinking_epochs += len(epoch_steps_list)
            total_epoch_step_sum += sum(epoch_steps_list)
            num_batches += 1
    
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    digit_accuracy = correct_digits / total_digits
    puzzle_accuracy = perfect_puzzles / total_puzzles
    avg_thinking_steps = total_thinking_steps / total_puzzles if total_puzzles > 0 else 0.0
    total_samples = total_puzzles if total_puzzles > 0 else 1
    avg_discarded_tokens = total_tokens_discarded / total_samples
    avg_discard_events = total_discard_events / num_batches if num_batches > 0 else 0.0
    avg_thinking_epochs = total_thinking_epochs / total_puzzles if total_puzzles > 0 else 0.0
    avg_steps_per_epoch = total_epoch_step_sum / total_thinking_epochs if total_thinking_epochs > 0 else 0.0
    
    return (
        avg_loss,
        digit_accuracy,
        puzzle_accuracy,
        avg_thinking_steps,
        avg_discarded_tokens,
        avg_discard_events,
        avg_thinking_epochs,
        avg_steps_per_epoch
    )


def main():
    # Hyperparameters
    batch_size = 16
    learning_rate = 3e-4  # Increased initial learning rate
    num_epochs = 100  # Extended training duration
    max_train_samples = 10000  # Limit dataset size for faster training
    max_val_samples = 1000
    max_grad_norm = 1.0  # Gradient clipping threshold
    discard_threshold = 0.5
    answer_threshold = 0.9
    thinking_penalty_min_steps = 0
    thinking_penalty_max_loss = 1.0
    thinking_total_steps_start = 90
    thinking_total_penalty_max_loss = 1.0
    stop_gate_loss_weight = 0.1
    answer_gate_loss_weight = 0.1
    
    # Scheduler parameters
    use_warmup = True
    warmup_epochs = 2
    scheduler_patience = 3  # Epochs to wait before reducing LR
    scheduler_factor = 0.5  # Multiply LR by this when reducing
    min_lr = 1e-6  # Minimum learning rate
    
    # Model parameters
    d_model = 256
    nhead = 8
    num_layers = 4
    dim_feedforward = 1024
    initial_thinking_tokens = 0
    max_thinking_steps = 30
    max_total_thinking_steps = 150
    thinking_penalty_target_steps = max_thinking_steps
    dropout = 0.1
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = SudokuDataset('sudoku.csv', max_samples=max_train_samples)
    val_dataset = SudokuDataset('sudoku.csv', max_samples=max_val_samples)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create model
    print("Creating model...")
    model = SudokuSolver(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        initial_thinking_tokens=initial_thinking_tokens,
        max_thinking_steps=max_thinking_steps,
        dropout=dropout
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=scheduler_factor,
        patience=scheduler_patience,
        min_lr=min_lr
    )
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Initial learning rate: {learning_rate}")
    print(f"Scheduler: ReduceLROnPlateau (patience={scheduler_patience}, factor={scheduler_factor})")
    if use_warmup:
        print(f"Warmup: {warmup_epochs} epochs")
    print(f"\nStarting training for {num_epochs} epochs...\n")
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # Apply warmup: gradually increase LR for first few epochs
        if use_warmup and epoch < warmup_epochs:
            warmup_factor = (epoch + 1) / warmup_epochs
            warmup_lr = learning_rate * warmup_factor
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
            print(f"Warmup LR: {warmup_lr:.6f}")
        
        # Train
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            max_grad_norm=max_grad_norm,
            discard_threshold=discard_threshold,
            answer_threshold=answer_threshold,
            thinking_penalty_min_steps=thinking_penalty_min_steps,
            thinking_penalty_target_steps=thinking_penalty_target_steps,
            thinking_penalty_max_loss=thinking_penalty_max_loss,
            thinking_total_steps_max=max_total_thinking_steps,
            thinking_total_steps_start=thinking_total_steps_start,
            thinking_total_penalty_max_loss=thinking_total_penalty_max_loss,
            stop_gate_loss_weight=stop_gate_loss_weight,
            answer_gate_loss_weight=answer_gate_loss_weight
        )
        print(f"Train Loss: {train_loss:.4f}")
        
        # Evaluate
        val_loss, digit_acc, puzzle_acc, avg_thinking, avg_discarded_tokens, avg_discard_events, avg_thinking_epochs, avg_steps_per_epoch = evaluate(
            model,
            val_loader,
            criterion,
            device,
            discard_threshold=discard_threshold,
            answer_threshold=answer_threshold
        )
        print(f"Val Loss: {val_loss:.4f}, Digit Accuracy: {digit_acc:.4f}, "
              f"Puzzle Accuracy: {puzzle_acc:.4f}, Avg Thinking Steps: {avg_thinking:.2f}, "
              f"Avg Discarded Tokens: {avg_discarded_tokens:.2f}, Avg Discard Events: {avg_discard_events:.2f}, "
              f"Avg Thinking Epochs: {avg_thinking_epochs:.2f}, Avg Steps/Epoch: {avg_steps_per_epoch:.2f}")
        
        # Step the scheduler (after warmup period)
        if not use_warmup or epoch >= warmup_epochs:
            scheduler.step(val_loss)
        
        # Print current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Current LR: {current_lr:.6f}\n")
        
        # Track best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'digit_accuracy': digit_acc,
                'puzzle_accuracy': puzzle_acc,
            }, 'sudoku_model_best.pt')
            print(f"✓ New best model saved! Val Loss: {val_loss:.4f}\n")
        
        # Save checkpoint
        if (epoch + 1) % 5 == 0:
            checkpoint_path = f'sudoku_model_epoch_{epoch+1}.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}\n")
    
    print("=" * 70)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("=" * 70)
    
    # Load best model for testing
    print("\nLoading best model for final testing...")
    checkpoint = torch.load('sudoku_model_best.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint['epoch']+1} with val loss {checkpoint['val_loss']:.4f}")
    
    # Test on a single example
    print("\n" + "=" * 50)
    print("Testing on a single puzzle:")
    print("=" * 50)
    
    model.eval()
    with torch.no_grad():
        puzzle, solution = train_dataset[0]
        puzzle = puzzle.unsqueeze(0).to(device)
        solution = solution.unsqueeze(0).to(device)
        
        logits, thinking_history, num_steps, thinking_stats = model(
            puzzle,
            discard_threshold=discard_threshold,
            answer_threshold=answer_threshold
        )
        prediction = torch.argmax(logits, dim=-1)
        
        print(f"\nPuzzle:")
        print_sudoku(puzzle[0].cpu().numpy())
        
        print(f"\nPrediction (after {num_steps} thinking steps):")
        print_sudoku(prediction[0].cpu().numpy())
        
        print(f"\nSolution:")
        print_sudoku(solution[0].cpu().numpy())
        
        # Calculate accuracy for this puzzle
        correct = (prediction == solution).sum().item()
        accuracy = correct / 81 * 100
        print(f"\nAccuracy: {accuracy:.1f}% ({correct}/81 digits correct)")
        discarded_tokens = thinking_stats.get('tokens_discarded', 0)
        discard_events = thinking_stats.get('discard_events', 0)
        total_steps = thinking_stats.get('total_steps', num_steps)
        total_epochs = thinking_stats.get('num_epochs', len(thinking_stats.get('epoch_steps', [])))
        max_total_flag = thinking_stats.get('max_total_steps_reached', False)
        print(f"Discarded tokens: {discarded_tokens}, Discard events: {discard_events}")
        print(f"Total thinking steps: {total_steps}, Thinking epochs: {total_epochs}, "
              f"Max total reached: {max_total_flag}")


def print_sudoku(grid):
    """Pretty print a sudoku grid."""
    grid = grid.reshape(9, 9)
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("-" * 21)
        row = ""
        for j in range(9):
            if j % 3 == 0 and j != 0:
                row += "| "
            row += str(grid[i, j]) + " "
        print(row)


if __name__ == "__main__":
    main()
