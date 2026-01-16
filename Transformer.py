import torch
import torch.nn as nn
from typing import Callable


class ThinkingTransformer(nn.Module):
    """
    A custom transformer that appends learned 'thinking' tokens iteratively,
    deciding at each step whether to keep the token and whether it's the final answer.
    
    No positional embeddings are used.
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        initial_thinking_tokens: int,
        max_thinking_steps: int = 100,
        max_total_thinking_steps: int = 150,
        dropout: float = 0.1
    ):
        """
        Args:
            d_model: Dimension of the model embeddings
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Dimension of feedforward network in transformer
            initial_thinking_tokens: Number of thinking tokens to append initially
            max_thinking_steps: Maximum number of thinking steps per thinking epoch
            max_total_thinking_steps: Maximum total number of thinking steps across all epochs
            dropout: Dropout rate
        """
        super().__init__()
        
        self.d_model = d_model
        self.initial_thinking_tokens = initial_thinking_tokens
        self.max_thinking_steps = max_thinking_steps
        self.max_total_thinking_steps = max_total_thinking_steps
        
        # Learned thinking token (same token used everywhere)
        self.thinking_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Transformer layers (without positional encoding)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Decision network: Should we discard this thinking token?
        self.discard_token_network = nn.Sequential(
            nn.Linear(d_model, dim_feedforward // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, 1)
        )
        
        # Decision network: Is this the answer token?
        self.is_answer_network = nn.Sequential(
            nn.Linear(d_model, dim_feedforward // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, 1)
        )
        
        # Initialize the final layer of is_answer_network with negative bias
        # This makes the network initially biased toward NOT outputting an answer
        # encouraging more thinking steps during early training
        with torch.no_grad():
            self.is_answer_network[-1].bias.fill_(-3.0)  # Sigmoid(-3) ≈ 0.047
            self.discard_token_network[-1].bias.fill_(3.0)  # Sigmoid(3) ≈ 0.953
        
    def forward(
        self,
        initial_state: torch.Tensor,
        answer_network: Callable[[torch.Tensor], torch.Tensor],
        discard_threshold: float = 0.5,
        answer_threshold: float = 0.5
    ):
        """
        Forward pass of the thinking transformer.
        
        Args:
            initial_state: Initial representation, shape (batch_size, d_model) or
                (batch_size, seq_len, d_model)
            answer_network: External function that takes a token and generates an answer
            discard_threshold: Threshold for discarding a thinking token (default: 0.5)
            answer_threshold: Threshold for determining if token is answer (default: 0.5)
            
        Returns:
            answer: The final answer from the answer_network
            thinking_history: List of thinking tokens that were kept
            num_steps: Total number of thinking steps taken across epochs
            thinking_metrics: Dictionary with information about discards and epoch usage
        """
        batch_size = initial_state.shape[0]
        
        # Normalize input to (batch_size, seq_len, d_model)
        if initial_state.dim() == 2:
            base_sequence = initial_state.unsqueeze(1)
        elif initial_state.dim() == 3:
            base_sequence = initial_state
        else:
            raise ValueError("initial_state must have shape (batch, d_model) or (batch, seq_len, d_model)")
        
        base_length = base_sequence.shape[1]
        
        def build_sequence():
            seq = base_sequence
            if self.initial_thinking_tokens > 0:
                thinking_tokens_to_add = self.thinking_token.expand(batch_size, self.initial_thinking_tokens, -1)
                seq = torch.cat([seq, thinking_tokens_to_add], dim=1)
            return seq
        
        sequence = build_sequence()
        steps_in_epoch = 0
        epoch_steps = []
        epoch_count = 0
        thinking_history = []
        answer_logits_history = []
        answer_targets_history = []
        discard_logits_history = []
        discard_targets_history = []
        
        thinking_metrics = {
            'tokens_discarded': 0,
            'discard_events': 0,
            'discard_votes': 0,
            'epoch_steps': epoch_steps,
            'total_steps': 0,
            'num_epochs': 0,
            'truncated_epochs': 0,
            'max_total_steps_reached': False,
        }
        
        total_steps = 0

        def finalize_metrics():
            if answer_logits_history:
                thinking_metrics['answer_logits'] = torch.stack(answer_logits_history, dim=0)
                thinking_metrics['answer_targets'] = torch.stack(answer_targets_history, dim=0)
            else:
                empty = initial_state.new_empty((0, batch_size, 1))
                thinking_metrics['answer_logits'] = empty
                thinking_metrics['answer_targets'] = empty

            if discard_logits_history:
                thinking_metrics['discard_logits'] = torch.stack(discard_logits_history, dim=0)
                thinking_metrics['discard_targets'] = torch.stack(discard_targets_history, dim=0)
            else:
                empty = initial_state.new_empty((0, batch_size, 1))
                thinking_metrics['discard_logits'] = empty
                thinking_metrics['discard_targets'] = empty
        
        for global_step in range(self.max_total_thinking_steps):
            transformed = self.transformer(sequence)
            last_token = transformed[:, -1:, :]  # (batch_size, 1, d_model)
            
            steps_in_epoch += 1
            total_steps = global_step + 1
            
            discard_logit = self.discard_token_network(last_token.squeeze(1))  # (batch_size, 1)
            discard_prob = torch.sigmoid(discard_logit)
            discard_prob_values = discard_prob.squeeze(1)
            discard_votes = (discard_prob_values < discard_threshold).float()
            discard_vote_count = int(discard_votes.sum().item())
            discard_decision = discard_votes.mean().item() > 0.5
            discard_logits_history.append(discard_logit)
            discard_targets_history.append(discard_votes.unsqueeze(1))
            
            if discard_decision:
                removed_tokens = max(sequence.shape[1] - base_length, 0)
                if removed_tokens > 0:
                    thinking_metrics['tokens_discarded'] += removed_tokens * batch_size
                thinking_metrics['discard_events'] += 1
                thinking_metrics['discard_votes'] += discard_vote_count
                
                if steps_in_epoch > 0:
                    epoch_steps.append(steps_in_epoch)
                    epoch_count += 1
                
                steps_in_epoch = 0
                sequence = build_sequence()
                if sequence.shape[1] == base_length:
                    sequence = torch.cat([sequence, self.thinking_token.expand(batch_size, 1, -1)], dim=1)
                continue
            
            answer_logit = self.is_answer_network(last_token.squeeze(1))  # (batch_size, 1)
            answer_prob = torch.sigmoid(answer_logit)
            is_answer = (answer_prob > answer_threshold).float()
            answer_logits_history.append(answer_logit)
            answer_targets_history.append(is_answer)
            
            thinking_history.append(last_token.detach())
            
            if is_answer.sum().item() >= batch_size:
                if steps_in_epoch > 0:
                    epoch_steps.append(steps_in_epoch)
                    epoch_count += 1
                thinking_metrics['total_steps'] = total_steps
                thinking_metrics['num_epochs'] = epoch_count
                finalize_metrics()
                answer = answer_network(last_token.squeeze(1))
                return answer, thinking_history, total_steps, thinking_metrics
            
            sequence = torch.cat([sequence, self.thinking_token.expand(batch_size, 1, -1)], dim=1)
            
            if steps_in_epoch >= self.max_thinking_steps:
                if steps_in_epoch > 0:
                    epoch_steps.append(steps_in_epoch)
                    epoch_count += 1
                thinking_metrics['truncated_epochs'] += 1
                thinking_metrics['total_steps'] = total_steps
                thinking_metrics['num_epochs'] = epoch_count
                finalize_metrics()
                answer = answer_network(last_token.squeeze(1))
                return answer, thinking_history, total_steps, thinking_metrics
        
        # Max total steps reached without satisfying answer condition
        thinking_metrics['max_total_steps_reached'] = True
        if steps_in_epoch > 0:
            epoch_steps.append(steps_in_epoch)
            epoch_count += 1
        thinking_metrics['total_steps'] = total_steps
        thinking_metrics['num_epochs'] = epoch_count
        
        transformed = self.transformer(sequence)
        last_token = transformed[:, -1, :]
        finalize_metrics()
        answer = answer_network(last_token)
        
        return answer, thinking_history, total_steps, thinking_metrics
    
    def forward_with_logging(
        self,
        initial_state: torch.Tensor,
        answer_network: Callable[[torch.Tensor], torch.Tensor],
        discard_threshold: float = 0.5,
        answer_threshold: float = 0.5
    ):
        """
        Forward pass with detailed logging of decisions at each step.
        
        Returns:
            answer: The final answer
            log: Dictionary with detailed information about each step
        """
        batch_size = initial_state.shape[0]
        
        if initial_state.dim() == 2:
            base_sequence = initial_state.unsqueeze(1)
        elif initial_state.dim() == 3:
            base_sequence = initial_state
        else:
            raise ValueError("initial_state must have shape (batch, d_model) or (batch, seq_len, d_model)")
        base_length = base_sequence.shape[1]
        
        def build_sequence():
            seq = base_sequence
            if self.initial_thinking_tokens > 0:
                thinking_tokens_to_add = self.thinking_token.expand(batch_size, self.initial_thinking_tokens, -1)
                seq = torch.cat([seq, thinking_tokens_to_add], dim=1)
            return seq
        
        sequence = build_sequence()
        steps_in_epoch = 0
        epoch_steps = []
        total_steps = 0
        
        log = {
            'thinking_history': [],
            'discard_probs': [],
            'answer_probs': [],
            'discard_decisions': [],
            'answer_decisions': [],
            'num_steps': 0,
            'tokens_discarded': 0,
            'discard_events': 0,
            'discard_votes': 0,
            'epoch_steps': epoch_steps,
            'truncated_epochs': 0,
            'max_total_steps_reached': False,
            'num_epochs': 0,
        }
        
        for global_step in range(self.max_total_thinking_steps):
            transformed = self.transformer(sequence)
            last_token = transformed[:, -1:, :]
            
            steps_in_epoch += 1
            total_steps = global_step + 1
            
            discard_logit = self.discard_token_network(last_token.squeeze(1))
            discard_prob = torch.sigmoid(discard_logit)
            discard_prob_values = discard_prob.squeeze(1)
            discard_votes = (discard_prob_values < discard_threshold).float()
            discard_vote_count = int(discard_votes.sum().item())
            
            log['discard_probs'].append(discard_prob.detach().cpu())
            
            discard_decision_bool = discard_votes.mean().item() > 0.5
            log['discard_decisions'].append(discard_decision_bool)
            
            if discard_decision_bool:
                removed_tokens = max(sequence.shape[1] - base_length, 0)
                if removed_tokens > 0:
                    log['tokens_discarded'] += removed_tokens * batch_size
                log['discard_events'] += 1
                log['discard_votes'] += discard_vote_count
                if steps_in_epoch > 0:
                    epoch_steps.append(steps_in_epoch)
                    log['num_epochs'] = len(epoch_steps)
                steps_in_epoch = 0
                sequence = build_sequence()
                if sequence.shape[1] == base_length:
                    sequence = torch.cat([sequence, self.thinking_token.expand(batch_size, 1, -1)], dim=1)
                continue
            
            answer_logit = self.is_answer_network(last_token.squeeze(1))
            answer_prob = torch.sigmoid(answer_logit)
            is_answer = (answer_prob > answer_threshold).float()
            
            log['answer_probs'].append(answer_prob.detach().cpu())
            log['thinking_history'].append(last_token.detach().cpu())
            
            is_answer_bool = is_answer.sum() >= batch_size
            log['answer_decisions'].append(is_answer_bool)
            
            if is_answer_bool:
                if steps_in_epoch > 0:
                    epoch_steps.append(steps_in_epoch)
                    log['num_epochs'] = len(epoch_steps)
                answer = answer_network(last_token.squeeze(1))
                log['num_steps'] = total_steps
                return answer, log
            
            new_thinking = self.thinking_token.expand(batch_size, 1, -1)
            sequence = torch.cat([sequence, new_thinking], dim=1)
            
            if steps_in_epoch >= self.max_thinking_steps:
                if steps_in_epoch > 0:
                    epoch_steps.append(steps_in_epoch)
                    log['num_epochs'] = len(epoch_steps)
                log['truncated_epochs'] += 1
                log['num_steps'] = total_steps
                answer = answer_network(last_token.squeeze(1))
                return answer, log
        
        transformed = self.transformer(sequence)
        last_token = transformed[:, -1, :]
        answer = answer_network(last_token)
        log['max_total_steps_reached'] = True
        if steps_in_epoch > 0:
            epoch_steps.append(steps_in_epoch)
            log['num_epochs'] = len(epoch_steps)
        log['num_steps'] = total_steps
        
        return answer, log

