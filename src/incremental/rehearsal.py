"""
Incremental Learning and Exemplar Memory Rehearsal Module.
Allows adding new sign classes to an existing model without retraining from scratch
while measuring and mitigating catastrophic forgetting of previously learned signs.
"""
import os
import copy
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from src.models.cnn_lstm import SignLanguageCNNLSTM


class ExemplarMemoryBuffer:
    """
    Stores a balanced memory budget of exemplar landmark sequences for each known class.
    """
    def __init__(self, max_exemplars_per_class: int = 10):
        self.max_exemplars_per_class = max_exemplars_per_class
        # Mapping: class_idx -> list of (30, 126) numpy arrays
        self.buffer: Dict[int, List[np.ndarray]] = {}

    def add_exemplars(self, class_idx: int, sequences: List[np.ndarray]):
        """Add up to max_exemplars_per_class for the specified class."""
        if class_idx not in self.buffer:
            self.buffer[class_idx] = []
        for seq in sequences:
            if len(self.buffer[class_idx]) < self.max_exemplars_per_class:
                self.buffer[class_idx].append(np.asarray(seq, dtype=np.float32))

    def sample_all_exemplars(self) -> Tuple[List[np.ndarray], List[int]]:
        """Return all stored exemplars and their integer labels."""
        all_x = []
        all_y = []
        for class_idx, seqs in self.buffer.items():
            for s in seqs:
                all_x.append(s)
                all_y.append(class_idx)
        return all_x, all_y


class MemoryDataset(Dataset):
    def __init__(self, sequences: List[np.ndarray], labels: List[int]):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.sequences[idx]).float()
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def extend_model_classifier(
    old_model: SignLanguageCNNLSTM,
    num_new_classes: int
) -> SignLanguageCNNLSTM:
    """
    Expand the output layer of SignLanguageCNNLSTM to accommodate new classes.
    Preserves trained weights for the old classes and initializes new class weights.
    """
    new_model = copy.deepcopy(old_model)
    old_classes = old_model.num_classes
    total_classes = old_classes + num_new_classes

    # Identify the last Linear layer in classifier
    # Classifier structure: Linear(lstm_out, 128) -> LayerNorm -> ReLU -> Dropout -> Linear(128, num_classes)
    old_final_linear = new_model.classifier[-1]
    in_features = old_final_linear.in_features

    new_final_linear = nn.Linear(in_features, total_classes)

    # Copy old weights and biases
    with torch.no_grad():
        new_final_linear.weight[:old_classes] = old_final_linear.weight.clone()
        new_final_linear.bias[:old_classes] = old_final_linear.bias.clone()
        # Initialize new weights with small normal distribution
        nn.init.kaiming_normal_(new_final_linear.weight[old_classes:])
        nn.init.constant_(new_final_linear.bias[old_classes:], 0.0)

    new_model.classifier[-1] = new_final_linear
    new_model.num_classes = total_classes
    return new_model


def run_continual_training_step(
    model: SignLanguageCNNLSTM,
    new_x: List[np.ndarray],
    new_y: List[int],
    exemplar_buffer: Optional[ExemplarMemoryBuffer] = None,
    epochs: int = 15,
    lr: float = 0.0005,
    use_rehearsal: bool = True
) -> SignLanguageCNNLSTM:
    """
    Train extended model on new class data with or without exemplar rehearsal.
    """
    model.train()
    train_x = list(new_x)
    train_y = list(new_y)

    if use_rehearsal and exemplar_buffer is not None:
        mem_x, mem_y = exemplar_buffer.sample_all_exemplars()
        train_x.extend(mem_x)
        train_y.extend(mem_y)

    dataset = MemoryDataset(train_x, train_y)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


class IncrementalSignLearner:
    """
    Continual learning manager for expanding model vocabulary with exemplar memory rehearsal.
    """
    def __init__(
        self,
        model: SignLanguageCNNLSTM,
        memory_buffer: Optional[ExemplarMemoryBuffer] = None
    ):
        self.model = model
        self.memory_buffer = memory_buffer if memory_buffer is not None else ExemplarMemoryBuffer()

    def learn_new_classes(
        self,
        new_class_data: Dict[int, List[np.ndarray]],
        use_rehearsal: bool = True,
        epochs: int = 10,
        lr: float = 0.0005
    ) -> SignLanguageCNNLSTM:
        num_new = len(new_class_data)
        self.model = extend_model_classifier(self.model, num_new)
        all_x = []
        all_y = []
        for c_idx, samples in new_class_data.items():
            for s in samples:
                all_x.append(s)
                all_y.append(c_idx)

        self.model = run_continual_training_step(
            self.model,
            all_x,
            all_y,
            exemplar_buffer=self.memory_buffer,
            epochs=epochs,
            lr=lr,
            use_rehearsal=use_rehearsal
        )
        return self.model

