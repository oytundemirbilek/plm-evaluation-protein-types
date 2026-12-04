"""Module for training script."""

from __future__ import annotations

import json
import os
from functools import partial

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import Tensor
from torch.nn import Module
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import EsmForSequenceClassification, EsmTokenizer

from modelname.dataset import DeepLocDataset, batch_collate_tokenize
from modelname.utils import EarlyStopping

# We used 35813 (part of the Fibonacci Sequence) as the seed when we conducted experiments
np.random.seed(35813)
torch.manual_seed(35813)

# These two options should be seed to ensure reproducible (If you are using cudnn backend)
# https://pytorch.org/docs/stable/notes/randomness.html
if torch.cuda.is_available():
    from torch.backends import cudnn

    cudnn.deterministic = True
    cudnn.benchmark = False

FILE_PATH = os.path.dirname(__file__)

DATASETS = {"deeploc": DeepLocDataset}


class BaseTrainer:
    """Wrapper around training function to save all the training parameters."""

    def __init__(  # noqa: PLR0913
        self,
        # Data related:
        dataset: str,
        # Training related:
        n_epochs: int,
        learning_rate: float,
        weight_decay: float = 0.001,
        batch_size: int = 1,
        validation_period: int = 5,
        patience: int | None = None,
        # Model related:
        token_length: int = 512,
        pretrained_model: str = "facebook/esm2_t30_150M_UR50D",
        model_name: str = "default_model_name",
        random_seed: int = 0,
        device: str | None = None,
    ) -> None:
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        self.device = device
        if device is None:
            self.device = "cuda:2" if torch.cuda.is_available() else "cpu"
        self.random_seed = random_seed
        self.dataset = dataset
        self.n_epochs = n_epochs
        self.token_length = token_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        self.validation_period = validation_period
        self.pretrained_model = pretrained_model
        self.model_name = model_name
        self.model_save_path = os.path.join(FILE_PATH, "..", "models", model_name)
        if not os.path.exists(self.model_save_path):
            os.makedirs(self.model_save_path)

        self.model_params_save_path = os.path.join(
            FILE_PATH, "..", "models", model_name + "_params.json"
        )
        with open(self.model_params_save_path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=4)

        self.val_loss_per_epoch: list[float] = []

    def __repr__(self) -> str:
        """Return string representation of the Trainer as training parameters."""
        return str(self.__dict__)

    @torch.no_grad()
    def validate(self, model: Module, val_dataloader: DataLoader) -> float:
        """Run validation loop."""
        model.eval()
        val_losses: list = []
        preds_list: list = []
        labels_list: list = []
        for batch in tqdm(val_dataloader):
            input_ids, attention_mask, labels, _ = [
                b.to(self.device) if isinstance(b, Tensor) else b for b in batch
            ]

            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
            val_loss = outputs.loss
            val_losses.append(val_loss.detach())

            # Get predictions
            preds = torch.argmax(outputs.logits, dim=1)
            preds_list.extend(preds.cpu().detach().tolist())
            labels_list.extend(labels.cpu().detach().tolist())

        all_preds = np.array(preds_list)
        all_labels = np.array(labels_list)
        val_accuracy = accuracy_score(all_labels, all_preds)
        val_f1_w = f1_score(all_labels, all_preds, average="weighted")
        val_f1_mac = f1_score(all_labels, all_preds, average="macro")
        val_f1_mic = f1_score(all_labels, all_preds, average="micro")
        print(
            f"Validation Accuracy: {val_accuracy:.4f}, F1 Score (weighted): {val_f1_w:.4f}, "
            + f"F1 Score (macro): {val_f1_mac:.4f}, Validation Loss: {torch.stack(val_losses).mean().item():.4f}"
            + f"F1 Score (micro): {val_f1_mic:.4f}"
        )

        model.train()
        return torch.stack(val_losses).mean().item()

    def train(self, current_fold: int = 0) -> Module:
        """Train model."""
        tr_dataset = DATASETS[self.dataset](
            path_to_data="./datasets/Swissprot_Membrane_Types_Train_Validation_dataset.csv",
            mode="train",
            test_fold=current_fold + 1,
            current_fold=current_fold,
            random_seed=self.random_seed,
            device=self.device,
            in_memory=True,  # Load all data into memory for faster training
        )
        val_dataset = DATASETS[self.dataset](
            path_to_data="./datasets/Swissprot_Membrane_Types_Train_Validation_dataset.csv",
            mode="validation",
            test_fold=current_fold + 1,
            current_fold=current_fold,
            random_seed=self.random_seed,
            device=self.device,
            in_memory=True,  # Load all data into memory for faster training
        )

        # Load pre-trained ESM2 model and tokenizer
        tokenizer = EsmTokenizer.from_pretrained(self.pretrained_model)
        model = EsmForSequenceClassification.from_pretrained(
            self.pretrained_model, num_labels=2
        )
        model.to(self.device)  # type: ignore[arg-type]
        optimizer = AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        early_stopping = EarlyStopping(self.patience)

        # Tokenize input sequences for training and validation
        # train_inputs = tokenizer(
        #     tr_dataset.loaded_samples.tolist(),
        #     return_tensors="pt",
        #     padding=True,
        #     truncation=True,
        #     max_length=self.token_length,
        # )
        # val_inputs = tokenizer(
        #     val_dataset.loaded_samples.tolist(),
        #     return_tensors="pt",
        #     padding=True,
        #     truncation=True,
        #     max_length=self.token_length,
        # )

        # TODO: is there any way to avoid the duplicated dataset definition? (they are already defined above.)
        # Create DataLoader for batching
        # train_data = TensorDataset(
        #     train_inputs["input_ids"],
        #     train_inputs["attention_mask"],
        #     train_labels,
        #     tr_samples_ids,
        # )
        # val_data = TensorDataset(
        #     val_inputs["input_ids"],
        #     val_inputs["attention_mask"],
        #     val_labels,
        #     val_samples_ids,
        # )

        tr_dataloader = DataLoader(
            tr_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=partial(
                batch_collate_tokenize,
                tokenizer=tokenizer,
                max_length=self.token_length,
            ),
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=partial(
                batch_collate_tokenize,
                tokenizer=tokenizer,
                max_length=self.token_length,
            ),
        )

        best_loss = 99999999999999999999999.0
        for epoch in range(self.n_epochs):
            tr_losses = []
            val_losses = []
            for batch in tqdm(tr_dataloader):
                input_ids, attention_mask, labels, _ = [
                    b.to(self.device) if isinstance(b, Tensor) else b for b in batch
                ]
                optimizer.zero_grad()

                outputs = model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=labels
                )
                tr_loss = outputs.loss

                tr_loss.backward()
                optimizer.step()

                tr_losses.append(tr_loss.detach())
                tqdm.write(
                    f"Epoch: {epoch + 1}/{self.n_epochs} | Batch Tr. Loss: {tr_loss.item()}"
                )
            avg_tr_loss = torch.stack(tr_losses).mean().item()
            print(
                f"Epoch: {epoch + 1}/{self.n_epochs} | Avg. Tr. Loss: {avg_tr_loss:.4f}"
            )

            if (epoch + 1) % self.validation_period == 0:
                val_loss = self.validate(model, val_dataloader)

                self.val_loss_per_epoch.append(val_loss)
                val_losses.append(val_loss)
                early_stopping.step(val_loss)
                if early_stopping.check_patience():
                    break

                if val_loss < best_loss:
                    print(
                        f"Validation loss improved from {best_loss:.4f} to {val_loss:.4f}. Saving model..."
                    )
                    model.save_pretrained(
                        os.path.join(self.model_save_path, f"fold{current_fold}_model")
                    )
                    tokenizer.save_pretrained(
                        os.path.join(
                            self.model_save_path, f"fold{current_fold}_tokenizer"
                        )
                    )
                    best_loss = val_loss

        return model


if __name__ == "__main__":
    trainer = BaseTrainer(
        dataset="deeploc",
        n_epochs=10,
        learning_rate=5e-5,
        batch_size=32,
        model_name="esm2_t30_150M_UR50D",
        validation_period=1,
        device="cuda:2" if torch.cuda.is_available() else "cpu",
    )
    trainer.train()
