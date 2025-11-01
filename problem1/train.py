"""
Training script for sequence-to-sequence addition model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import json
import argparse
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
from model import Seq2SeqTransformer
from dataset import create_dataloaders, get_vocab_size
from attention import create_causal_mask
import matplotlib
matplotlib.use('TkAgg')

def compute_accuracy(outputs, targets, pad_token=0):
    """
    Compute sequence-level accuracy.

    Args:
        outputs: Model predictions [batch, seq_len, vocab_size]
        targets: Ground truth [batch, seq_len]
        pad_token: Padding token to ignore

    Returns:
        Accuracy (fraction of completely correct sequences)
    """
    preds = outputs.argmax(dim=-1)  # [B, T]
    mask = (targets != pad_token)   # [B, T]
    per_token_correct = (preds == targets) | (~mask)
    per_seq_correct = per_token_correct.all(dim=1).float()  # [B]
    return per_seq_correct.mean().item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    Train for one epoch.
    """
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    progress = tqdm(dataloader, desc="Training")
    for batch in progress:
        # Move to device
        inputs = batch['input'].to(device)   # [B, S]
        targets = batch['target'].to(device) # [B, T]

        # Teacher forcing
        dec_in = targets[:, :-1]   # [B, T-1]
        dec_out = targets[:, 1:]   # [B, T-1]

        # Causal mask for decoder
        tgt_mask = create_causal_mask(dec_in.size(1), device=device)

        # Forward
        logits = model(inputs, dec_in, tgt_mask=tgt_mask)  # [B, T-1, V]

        # Loss
        B, L, V = logits.shape
        loss = criterion(logits.reshape(B * L, V), dec_out.reshape(B * L))

        # Optim
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Accuracy
        with torch.no_grad():
            preds = logits.argmax(dim=-1)  # [B, 4]
            acc = (preds == dec_out).all(dim=1).float().mean().item()

        # Update progress bar
        progress.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{acc:.2%}'})

        total_loss += loss.item()
        total_acc += acc
        num_batches += 1

    return total_loss / num_batches, total_acc / num_batches


def evaluate(model, dataloader, criterion, device):
    """
    Evaluate model on validation/test set.
    """
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            inputs = batch['input'].to(device)   # [B, S]
            targets = batch['target'].to(device) # [B, T]

            dec_in = targets[:, :-1]   # [B, T-1]
            dec_out = targets[:, 1:]   # [B, T-1]

            # Causal mask
            tgt_mask = create_causal_mask(dec_in.size(1), device=device)

            # Forward
            logits = model(inputs, dec_in, tgt_mask=tgt_mask)  # [B, T-1, V]

            # Loss & Acc
            B, L, V = logits.shape
            loss = criterion(logits.reshape(B * L, V), dec_out.reshape(B * L))
            preds = logits.argmax(dim=-1)
            acc = (preds == dec_out).all(dim=1).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

    return total_loss / num_batches, total_acc / num_batches

def test_generate(model, dataloader, device, bos_id=0, out_len=4):
    model.eval()
    total_acc, total_samples = 0.0, 0
    with torch.no_grad():
        for batch in dataloader:
            src = batch['input'].to(device)
            tgt = batch['target'].to(device)

            gen = model.generate(src, max_len=out_len, start_token=bos_id)
            gen_out = gen[:, 1:]
            tgt_out = tgt[:, 1:]

            seq_ok = (gen_out == tgt_out).all(dim=1)
            total_acc += seq_ok.float().sum().item()
            total_samples += seq_ok.size(0)

    return total_acc / total_samples
def main():
    parser = argparse.ArgumentParser(description='Train addition transformer')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')  # ← 改为80
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--d-model', type=int, default=128, help='Model dimension')
    parser.add_argument('--num-heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of encoder/decoder layers')
    parser.add_argument('--d-ff', type=int, default=512, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Data
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, args.batch_size
    )

    # Model
    vocab_size = get_vocab_size()
    model = Seq2SeqTransformer(
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout
    ).to(args.device)

    # Optimizer / Scheduler / Loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1
    training_history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'test_acc': []
    }

    print(f"Starting training for {args.epochs} epochs...")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        # --- Train ---
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, args.device)

        # --- Validation ---
        val_loss, val_acc = evaluate(model, val_loader, criterion, args.device)
        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}")

        training_history['train_loss'].append(val_loss)
        training_history['train_acc'].append(val_acc)
        training_history['val_loss'].append(train_loss)
        training_history['val_acc'].append(train_acc)
        epochs = range(1, len(training_history['train_loss']) + 1)

        # -------- Loss 曲线 --------
        plt.figure(figsize=(6, 5))
        plt.plot(epochs, training_history['train_loss'], label='Train Loss')
        plt.plot(epochs, training_history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('./results/loss_curve.png', dpi=300)
        plt.close()

        # -------- Accuracy 曲线 --------
        plt.figure(figsize=(6, 5))
        plt.plot(epochs, training_history['train_acc'], label='Train Acc')
        plt.plot(epochs, training_history['val_acc'], label='Val Acc')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('./results/accuracy_curve.png', dpi=300)
        plt.close()

        plt.tight_layout()
        # --- Save best model ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"Saved best model with validation accuracy: {val_acc:.2%}")

        # --- Every 10 epochs: test with generate() ---
        if (epoch + 1) % 10 == 0:
            print("\n[Testing after epoch %d]" % (epoch + 1))
            model.load_state_dict(torch.load(output_dir / 'best_model.pth', map_location=args.device))
            test_acc = test_generate(model, test_loader, args.device)
            training_history['test_acc'].append(test_acc)
            print(f"Test Acc after epoch {epoch + 1}: {test_acc:.2%}")

    # --- Final Test ---
    model.load_state_dict(torch.load(output_dir / 'best_model.pth', map_location=args.device))
    final_test_acc = test_generate(model, test_loader, args.device)
    print(f"\nFinal Test Acc: {final_test_acc:.2%}")

    training_history['final_test_acc'] = final_test_acc
    with open(output_dir / 'training_log.json', 'w') as f:
        json.dump(training_history, f, indent=2)

    print(f"\nTraining complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()

